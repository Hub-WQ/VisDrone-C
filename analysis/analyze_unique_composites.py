#!/usr/bin/env python3
"""Collapse nominal composites into unique component/severity units."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
)

C_COMPONENTS = {
    "C1": ("low_light", "fog"),
    "C2": ("low_light", "rain"),
    "C3": ("motion_blur", "gaussian_noise"),
    "C4": ("fog", "resolution_drop"),
    "C5": ("low_light", "gaussian_noise"),
    "C6": ("rain", "motion_blur"),
    "C7": ("jpeg_compression", "gaussian_noise"),
    "C8": ("low_light", "fog", "gaussian_noise", "resolution_drop"),
}

F2_COMPONENTS = {
    "F2_fog_rain": ("fog", "rain"),
    "F2_fog_motion_blur": ("fog", "motion_blur"),
    "F2_fog_low_light": ("fog", "low_light"),
    "F2_rain_motion_blur": ("rain", "motion_blur"),
    "F2_rain_low_light": ("rain", "low_light"),
    "F2_motion_blur_low_light": ("motion_blur", "low_light"),
}


def rd(clean: float, value: float) -> float:
    return (clean - value) / clean if clean > 0 else math.nan


def parse_rows(
    path: Path,
    models: tuple[str, ...],
) -> dict[tuple[str, str], dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    result = {
        (str(row["model"]), str(row["condition"])): row
        for row in rows
    }
    for model in models:
        if (model, "clean") not in result:
            raise KeyError(f"Missing clean row for {model}")
    return result


def build_units(conditions: set[str]) -> list[dict]:
    units = []
    for case, components in C_COMPONENTS.items():
        levels = (0, 1, 2) if case == "C8" else (1, 2, 3)
        for level in levels:
            condition = f"{case}_L{level}"
            if condition in conditions:
                units.append(
                    {
                        "unit_id": f"{case}_{level}",
                        "components": components,
                        "level": level,
                        "canonical": condition,
                        "realizations": [condition],
                        "exploratory_c8": case == "C8",
                    }
                )

    canonical_units = {
        (tuple(sorted(components)), unit["level"]): unit
        for unit in units
        for components in [unit["components"]]
        if len(components) == 2
    }
    for prefix, components in F2_COMPONENTS.items():
        key = tuple(sorted(components))
        for level in (1, 2, 3):
            condition = f"{prefix}_L{level}"
            if condition not in conditions:
                continue
            canonical = canonical_units.get((key, level))
            if canonical is not None:
                canonical["realizations"].append(condition)
            else:
                units.append(
                    {
                        "unit_id": f"{prefix}_{level}",
                        "components": components,
                        "level": level,
                        "canonical": condition,
                        "realizations": [condition],
                        "exploratory_c8": False,
                    }
                )
    return units


def unit_delta(
    rows: dict[tuple[str, str], dict],
    model: str,
    unit: dict,
    realization: str,
    metric: str,
) -> float:
    clean = float(rows[(model, "clean")][metric])
    composite = float(rows[(model, realization)][metric])
    single_rds = []
    for component in unit["components"]:
        single = f"{component}_L{unit['level']}"
        single_rds.append(
            rd(clean, float(rows[(model, single)][metric]))
        )
    return rd(clean, composite) - max(single_rds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument("--models", default=",".join(MODELS))
    args = parser.parse_args()

    models = tuple(
        item.strip()
        for item in args.models.split(",")
        if item.strip()
    )
    if not models:
        raise SystemExit("--models cannot be empty")
    rows = parse_rows(args.metrics, models)
    conditions = {condition for _, condition in rows}
    units = build_units(conditions)
    if len(units) != 33:
        raise RuntimeError(f"Expected 33 unique units, found {len(units)}")

    condition_rows = []
    for model in models:
        for unit in units:
            values50 = []
            values95 = []
            for realization in unit["realizations"]:
                values50.append(unit_delta(rows, model, unit, realization, "mAP50"))
                values95.append(
                    unit_delta(rows, model, unit, realization, "mAP50_95")
                )
            canonical50 = unit_delta(
                rows,
                model,
                unit,
                unit["canonical"],
                "mAP50",
            )
            canonical95 = unit_delta(
                rows,
                model,
                unit,
                unit["canonical"],
                "mAP50_95",
            )
            condition_rows.append(
                {
                    "model": model,
                    "unit_id": unit["unit_id"],
                    "components": "+".join(unit["components"]),
                    "level": unit["level"],
                    "canonical_condition": unit["canonical"],
                    "realizations": ";".join(unit["realizations"]),
                    "canonical_delta_max_mAP50": canonical50,
                    "canonical_delta_max_mAP50_95": canonical95,
                    "delta_max_mAP50": canonical50,
                    "delta_max_mAP50_95": canonical95,
                    "realization_delta_min_mAP50": min(values50),
                    "realization_delta_max_mAP50": max(values50),
                    "realization_delta_min_mAP50_95": min(values95),
                    "realization_delta_max_mAP50_95": max(values95),
                    "n_realizations": len(unit["realizations"]),
                    "exploratory_c8": unit["exploratory_c8"],
                }
            )

    repeated_units = [
        unit for unit in units if len(unit["realizations"]) > 1
    ]
    canonical_total = len(condition_rows)
    canonical_positive = sum(
        row["delta_max_mAP50"] > 0 for row in condition_rows
    )
    repeated_rows = [
        row for row in condition_rows if row["n_realizations"] > 1
    ]
    nominal_total = 0
    nominal_positive = 0
    for model in models:
        for unit in units:
            for realization in unit["realizations"]:
                nominal_total += 1
                nominal_positive += int(
                    unit_delta(
                        rows,
                        model,
                        unit,
                        realization,
                        "mAP50",
                    )
                    > 0
                )

    summaries = []
    for model in models:
        model_rows = [row for row in condition_rows if row["model"] == model]
        canonical = [
            row for row in model_rows if not row["exploratory_c8"]
        ]
        all_rows = model_rows
        summaries.append(
            {
                "model": model,
                "n_unique_units": len(all_rows),
                "mean_delta_max_mAP50": sum(
                    row["canonical_delta_max_mAP50"] for row in all_rows
                )
                / len(all_rows),
                "mean_delta_max_mAP50_95": sum(
                    row["canonical_delta_max_mAP50_95"] for row in all_rows
                )
                / len(all_rows),
                "mean_canonical_non_c8_delta_max_mAP50": sum(
                    row["canonical_delta_max_mAP50"] for row in canonical
                )
                / len(canonical),
                "positive_units_mAP50": sum(
                    row["canonical_delta_max_mAP50"] > 0 for row in all_rows
                ),
                "positive_units_mAP50_95": sum(
                    row["canonical_delta_max_mAP50_95"] > 0 for row in all_rows
                ),
            }
        )

    output = {
        "status": "complete",
        "definition": (
            "33 unique unordered component/severity units; the canonical "
            "summary uses one condition per unit, while the nominal summary "
            "retains all F2 order or random-realization conditions"
        ),
        "models": list(models),
        "canonical_summary": {
            "n_unique_units": len(units),
            "n_model_unit_observations": canonical_total,
            "n_positive_mAP50": canonical_positive,
            "positive_fraction_mAP50": (
                canonical_positive / canonical_total
                if canonical_total
                else None
            ),
        },
        "nominal_summary": {
            "n_composite_conditions": sum(
                len(unit["realizations"]) for unit in units
            ),
            "n_model_observations": nominal_total,
            "n_positive_mAP50": nominal_positive,
            "positive_fraction_mAP50": (
                nominal_positive / nominal_total
                if nominal_total
                else None
            ),
        },
        "repeated_realization_summary": {
            "n_repeated_units": len(repeated_units),
            "n_repeated_model_unit_cases": len(repeated_rows),
            "n_canonical_positive_mAP50": sum(
                row["delta_max_mAP50"] > 0 for row in repeated_rows
            ),
            "n_all_realizations_positive_mAP50": sum(
                row["realization_delta_min_mAP50"] > 0
                for row in repeated_rows
            ),
        },
        "rows": condition_rows,
        "model_summary": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(condition_rows[0]))
        writer.writeheader()
        writer.writerows(condition_rows)
    summary_path = args.output.with_name(f"{args.output.stem}_models.csv")
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"WROTE {args.output}")
    print(f"WROTE {csv_path}")
    print(f"WROTE {summary_path}")


if __name__ == "__main__":
    main()
