#!/usr/bin/env python3
"""Summarize controlled degradation grids and renderer-order responses."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    V3_OUTPUT_ROOT,
)
OUT = V3_OUTPUT_ROOT

import render_audit_grids as grids  # noqa: E402
import render_c2_alpha_grid as alpha  # noqa: E402
import render_c2_factor as factor  # noqa: E402
from utils.corruptions import load_config  # noqa: E402

MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
)
GRID_TAGS = ("C1", "C3", "C6")
ALL_TAGS = (*GRID_TAGS, "C2Factor", "C2Alpha")
CANONICAL_GRID_ORDER = {
    "C1": ("low_light", "fog"),
    "C3": ("motion_blur", "gaussian_noise"),
    "C6": ("rain", "motion_blur"),
}


def signed(value: float) -> int:
    return 1 if value > 0 else -1 if value < 0 else 0


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(values):
        order = np.argsort(np.asarray(values, dtype=float), kind="mergesort")
        result = np.empty(len(values), dtype=float)
        result[order] = np.arange(1, len(values) + 1, dtype=float)
        return result

    rx = ranks(x)
    ry = ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denominator = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denominator) if denominator else 0.0


def read_metrics(root: Path, tag: str) -> dict[tuple[str, str], dict]:
    path = root / tag / "all_metrics.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        (str(row["model"]), str(row["condition"])): row
        for row in rows
    }


def require(metrics: dict[tuple[str, str], dict], model: str, condition: str):
    key = (model, condition)
    if key not in metrics:
        raise KeyError(f"Missing metric: {key}")
    return metrics[key]


def rd(clean: float, value: float) -> float:
    return (clean - value) / clean if clean > 0 else math.nan


def pair_key(spec: dict) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(zip(spec["components"], spec["levels"])))


def interpolate_crossing(
    xs: list[float],
    ys: list[float],
    target: float,
) -> float | None:
    for left in range(len(xs) - 1):
        y0, y1 = ys[left], ys[left + 1]
        if y0 <= target <= y1 and y1 > y0:
            fraction = (target - y0) / (y1 - y0)
            return float(xs[left] + fraction * (xs[left + 1] - xs[left]))
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-root", type=Path, default=OUT / "audit_grid_metrics")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT / "render_audit_analysis.json",
    )
    args = parser.parse_args()

    config = load_config(str(PROJECT / "configs" / "corruptions.yaml"))
    specs = {
        **{
            grid: grids.condition_specs(grid, config)
            for grid in GRID_TAGS
        },
        "C2Factor": factor.specs(),
        "C2Alpha": alpha.specs(),
    }
    metrics = {
        tag: read_metrics(args.metrics_root, tag)
        for tag in ALL_TAGS
    }
    expected = {
        tag: {
            (model, spec["condition"])
            for model in MODELS
            for spec in specs[tag]
        }
        for tag in ALL_TAGS
    }
    for tag in ALL_TAGS:
        missing = sorted(expected[tag] - set(metrics[tag]))
        if missing:
            raise RuntimeError(f"{tag}: missing metrics: {missing[:10]}")

    long_rows = []
    summaries = {
        "status": "complete",
        "models": MODELS,
        "grid_order_effects": {},
        "factor_effects": {},
        "alpha_response": {},
        "condition_rows": None,
    }

    clean = {
        tag: {
            model: float(require(metrics[tag], model, "clean")["mAP50"])
            for model in MODELS
        }
        for tag in ALL_TAGS
    }

    for tag in ALL_TAGS:
        for spec in specs[tag]:
            condition = spec["condition"]
            for model in MODELS:
                row = require(metrics[tag], model, condition)
                map50 = float(row["mAP50"])
                long_rows.append(
                    {
                        "grid": tag,
                        "condition": condition,
                        "role": spec.get("role", spec.get("kind")),
                        "model": model,
                        "mAP50": map50,
                        "mAP50_95": float(row["mAP50_95"]),
                        "relative_degradation": rd(clean[tag][model], map50),
                    }
                )

    for tag in GRID_TAGS:
        grouped = defaultdict(list)
        for spec in specs[tag]:
            if spec["role"] == "pair":
                grouped[pair_key(spec)].append(spec)
        if any(len(group) != 2 for group in grouped.values()):
            raise RuntimeError(f"{tag}: incomplete order pairs")
        tag_summary = {model: [] for model in MODELS}
        for model in MODELS:
            base = clean[tag][model]
            for key, group in sorted(grouped.items()):
                canonical_components = CANONICAL_GRID_ORDER[tag]
                forward = next(
                    spec for spec in group
                    if tuple(spec["components"]) == canonical_components
                )
                reverse = next(spec for spec in group if spec is not forward)
                map_forward = float(
                    require(metrics[tag], model, forward["condition"])["mAP50"]
                )
                map_reverse = float(
                    require(metrics[tag], model, reverse["condition"])["mAP50"]
                )
                map_forward95 = float(
                    require(metrics[tag], model, forward["condition"])[
                        "mAP50_95"
                    ]
                )
                map_reverse95 = float(
                    require(metrics[tag], model, reverse["condition"])[
                        "mAP50_95"
                    ]
                )
                component_rds = {}
                component_rds95 = {}
                level_dict = dict(zip(forward["components"], forward["levels"]))
                for component, level in level_dict.items():
                    single = f"G_{component}_L{level}"
                    single_row = require(metrics[tag], model, single)
                    value = float(single_row["mAP50"])
                    value95 = float(single_row["mAP50_95"])
                    component_rds[component] = rd(base, value)
                    component_rds95[component] = rd(
                        float(
                            require(metrics[tag], model, "clean")[
                                "mAP50_95"
                            ]
                        ),
                        value95,
                    )
                row = {
                    "grid": tag,
                    "model": model,
                    "components": list(forward["components"]),
                    "levels": list(forward["levels"]),
                    "forward": forward["condition"],
                    "reverse": reverse["condition"],
                    "forward_mAP50": map_forward,
                    "reverse_mAP50": map_reverse,
                    "order_effect_reverse_minus_forward": map_reverse - map_forward,
                    "forward_mAP50_95": map_forward95,
                    "reverse_mAP50_95": map_reverse95,
                    "order_effect_95_reverse_minus_forward": (
                        map_reverse95 - map_forward95
                    ),
                    "forward_delta_max": (
                        rd(base, map_forward) - max(component_rds.values())
                    ),
                    "reverse_delta_max": (
                        rd(base, map_reverse) - max(component_rds.values())
                    ),
                    "forward_delta_max_95": (
                        rd(
                            float(
                                require(metrics[tag], model, "clean")[
                                    "mAP50_95"
                                ]
                            ),
                            map_forward95,
                        )
                        - max(component_rds95.values())
                    ),
                    "reverse_delta_max_95": (
                        rd(
                            float(
                                require(metrics[tag], model, "clean")[
                                    "mAP50_95"
                                ]
                            ),
                            map_reverse95,
                        )
                        - max(component_rds95.values())
                    ),
                    "component_RD": component_rds,
                    "component_RD_95": component_rds95,
                }
                tag_summary[model].append(row)
        summaries["grid_order_effects"][tag] = tag_summary

    for model in MODELS:
        base = clean["C2Factor"][model]
        base95 = float(
            require(metrics["C2Factor"], model, "clean")["mAP50_95"]
        )
        model_rows = []
        for renderer in ("painted", "additive", "near"):
            for level in (1, 2, 3):
                if renderer == "near":
                    forward_order, reverse_order = "LL_NEAR", "NEAR_LL"
                    forward_name = f"CF_near_L{level}_LLN"
                    reverse_name = f"CF_near_L{level}_NLL"
                else:
                    forward_order, reverse_order = "LL_RAIN", "RAIN_LL"
                    forward_name = f"CF_{renderer}_L{level}_LLR"
                    reverse_name = f"CF_{renderer}_L{level}_RLL"
                single_name = f"CF_{renderer}_rain_L{level}"
                low_name = f"CF_ll_L{level}"
                map_forward = float(require(metrics["C2Factor"], model, forward_name)["mAP50"])
                map_reverse = float(require(metrics["C2Factor"], model, reverse_name)["mAP50"])
                map_forward95 = float(
                    require(metrics["C2Factor"], model, forward_name)[
                        "mAP50_95"
                    ]
                )
                map_reverse95 = float(
                    require(metrics["C2Factor"], model, reverse_name)[
                        "mAP50_95"
                    ]
                )
                rd_single = rd(
                    base,
                    float(require(metrics["C2Factor"], model, single_name)["mAP50"]),
                )
                rd_low = rd(
                    base,
                    float(require(metrics["C2Factor"], model, low_name)["mAP50"]),
                )
                rd_single95 = rd(
                    base95,
                    float(
                        require(metrics["C2Factor"], model, single_name)[
                            "mAP50_95"
                        ]
                    ),
                )
                rd_low95 = rd(
                    base95,
                    float(
                        require(metrics["C2Factor"], model, low_name)[
                            "mAP50_95"
                        ]
                    ),
                )
                row = {
                    "model": model,
                    "renderer": renderer,
                    "level": level,
                    "forward_order": forward_order,
                    "reverse_order": reverse_order,
                    "forward": forward_name,
                    "reverse": reverse_name,
                    "forward_mAP50": map_forward,
                    "reverse_mAP50": map_reverse,
                    "order_effect_reverse_minus_forward": map_reverse - map_forward,
                    "forward_mAP50_95": map_forward95,
                    "reverse_mAP50_95": map_reverse95,
                    "order_effect_95_reverse_minus_forward": (
                        map_reverse95 - map_forward95
                    ),
                    "forward_delta_max": rd(base, map_forward) - max(rd_single, rd_low),
                    "reverse_delta_max": rd(base, map_reverse) - max(rd_single, rd_low),
                    "forward_delta_max_95": (
                        rd(base95, map_forward95)
                        - max(rd_single95, rd_low95)
                    ),
                    "reverse_delta_max_95": (
                        rd(base95, map_reverse95)
                        - max(rd_single95, rd_low95)
                    ),
                }
                model_rows.append(row)
        summaries["factor_effects"][model] = model_rows

    for model in MODELS:
        base = clean["C2Alpha"][model]
        values = {}
        for spec in specs["C2Alpha"]:
            values[spec["condition"]] = {
                **spec,
                "mAP50": float(
                    require(metrics["C2Alpha"], model, spec["condition"])["mAP50"]
                ),
                "mAP50_95": float(
                    require(metrics["C2Alpha"], model, spec["condition"])[
                        "mAP50_95"
                    ]
                ),
            }
            values[spec["condition"]]["relative_degradation"] = rd(
                base,
                values[spec["condition"]]["mAP50"],
            )
            values[spec["condition"]][
                "relative_degradation_95"
            ] = rd(
                float(
                    require(metrics["C2Alpha"], model, "clean")[
                        "mAP50_95"
                    ]
                ),
                values[spec["condition"]]["mAP50_95"],
            )

        alpha_points = sorted(
            [
                row for row in values.values()
                if row.get("axis") == "alpha_axis"
            ],
            key=lambda row: row["alpha"],
        )
        streak_points = sorted(
            [
                row for row in values.values()
                if row.get("axis") == "streak_axis"
            ],
            key=lambda row: row["streak"],
        )
        grid_points = sorted(
            [
                row for row in values.values()
                if row.get("axis") == "grid"
            ],
            key=lambda row: (row["alpha"], row["streak"]),
        )
        alpha_x = [float(row["alpha"]) for row in alpha_points]
        alpha_rd = [float(row["relative_degradation"]) for row in alpha_points]
        alpha_rd95 = [
            float(row["relative_degradation_95"])
            for row in alpha_points
        ]
        streak_x = [float(row["streak"]) for row in streak_points]
        streak_rd = [float(row["relative_degradation"]) for row in streak_points]
        streak_rd95 = [
            float(row["relative_degradation_95"])
            for row in streak_points
        ]
        maximum_rd = alpha_rd[-1] if alpha_rd else math.nan
        maximum_rd95 = alpha_rd95[-1] if alpha_rd95 else math.nan
        alpha_50 = interpolate_crossing(alpha_x, alpha_rd, 0.5 * maximum_rd)
        alpha_90 = interpolate_crossing(alpha_x, alpha_rd, 0.9 * maximum_rd)
        alpha_50_95 = interpolate_crossing(
            alpha_x,
            alpha_rd95,
            0.5 * maximum_rd95,
        )
        alpha_90_95 = interpolate_crossing(
            alpha_x,
            alpha_rd95,
            0.9 * maximum_rd95,
        )
        steps = np.diff(alpha_rd) if len(alpha_rd) > 1 else np.zeros(0)
        summaries["alpha_response"][model] = {
            "alpha_points": alpha_points,
            "streak_points": streak_points,
            "grid_points": grid_points,
            "alpha_spearman": spearman(alpha_x, alpha_rd),
            "alpha_spearman_95": spearman(alpha_x, alpha_rd95),
            "streak_spearman": spearman(streak_x, streak_rd),
            "streak_spearman_95": spearman(streak_x, streak_rd95),
            "alpha_max_step_drop": (
                float(np.min(steps)) if steps.size else None
            ),
            "alpha_monotonic_violations": (
                int(np.sum(steps < -1e-12)) if steps.size else 0
            ),
            "alpha_rd_at_1": maximum_rd,
            "alpha_rd_at_1_95": alpha_rd95[-1] if alpha_rd95 else None,
            "interpolated_alpha_50pct_range": alpha_50,
            "interpolated_alpha_90pct_range": alpha_90,
            "interpolated_alpha_50pct_range_95": alpha_50_95,
            "interpolated_alpha_90pct_range_95": alpha_90_95,
        }

    summaries["condition_rows"] = long_rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    conditions_csv = args.output.with_name(
        f"{args.output.stem}_conditions.csv"
    )
    with conditions_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(long_rows[0]))
        writer.writeheader()
        writer.writerows(long_rows)
    orders_csv = args.output.with_name(
        f"{args.output.stem}_orders.csv"
    )
    order_rows = [
        row
        for tag in GRID_TAGS
        for model in MODELS
        for row in summaries["grid_order_effects"][tag][model]
    ]
    for row in order_rows:
        row["component_RD"] = json.dumps(
            row["component_RD"],
            sort_keys=True,
        )
        row["component_RD_95"] = json.dumps(
            row["component_RD_95"],
            sort_keys=True,
        )
    with orders_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "grid",
                "model",
                "components",
                "levels",
                "forward",
                "reverse",
                "forward_mAP50",
                "reverse_mAP50",
                "order_effect_reverse_minus_forward",
                "forward_mAP50_95",
                "reverse_mAP50_95",
                "order_effect_95_reverse_minus_forward",
                "forward_delta_max",
                "reverse_delta_max",
                "forward_delta_max_95",
                "reverse_delta_max_95",
                "component_RD",
                "component_RD_95",
            ],
        )
        writer.writeheader()
        writer.writerows(order_rows)
    print(f"WROTE {args.output}")
    print(f"WROTE {conditions_csv}")
    print(f"WROTE {orders_csv}")


if __name__ == "__main__":
    main()
