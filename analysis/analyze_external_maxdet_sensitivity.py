#!/usr/bin/env python3
"""Compare external family ranks under evaluator maxDets 100 versus 300."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

from analyze_external_transfer import (
    MODELS,
    SINGLE_FAMILIES as FAMILIES,
    reference_map,
    rd,
    spearman,
    top3_hits,
)


def external_value(row: dict, max_det: str, metric: str) -> float:
    return float(row[max_det][metric])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference_rows = json.loads(args.reference.read_text(encoding="utf-8"))
    reference = {
        (row["model"], row["condition"]): row for row in reference_rows
    }
    rows = []
    for dataset in ("UAVDT", "DroneVehicle"):
        external_rows = json.loads(
            (args.metrics / dataset / "all_metrics.json").read_text(
                encoding="utf-8"
            )
        )
        external = {
            (row["model"], row["condition"]): row for row in external_rows
        }
        for model in MODELS:
            reference_clean = reference_map(
                reference[(model, "clean")], dataset, "mAP50"
            )
            external_clean = {
                max_det: external_value(
                    external[(model, "clean")], max_det, "mAP50"
                )
                for max_det in ("max_det_100", "max_det_300")
            }
            for level in (2, 4):
                internal_curve = []
                curves = {"max_det_100": [], "max_det_300": []}
                for family in FAMILIES:
                    condition = f"{family}_L{level}"
                    internal_curve.append(
                        rd(
                            reference_clean,
                            reference_map(
                                reference[(model, condition)],
                                dataset,
                                "mAP50",
                            ),
                        )
                    )
                    for max_det in curves:
                        curves[max_det].append(
                            rd(
                                external_clean[max_det],
                                external_value(
                                    external[(model, condition)],
                                    max_det,
                                    "mAP50",
                                ),
                            )
                        )
                row = {
                    "dataset": dataset,
                    "model": model,
                    "level": level,
                    "families": list(FAMILIES),
                }
                for max_det, curve in curves.items():
                    row[f"spearman_{max_det}"] = spearman(
                        internal_curve, curve
                    )
                    row[f"top3_{max_det}"] = top3_hits(
                        internal_curve, curve
                    )
                    row[f"curve_{max_det}"] = curve
                row["delta_spearman_100_minus_300"] = (
                    row["spearman_max_det_100"]
                    - row["spearman_max_det_300"]
                )
                rows.append(row)
    result = {
        "status": "complete",
        "note": (
            "Detector-side NMS remains fixed; this isolates evaluator "
            "maxDets only."
        ),
        "max_abs_delta_spearman": max(
            abs(row["delta_spearman_100_minus_300"]) for row in rows
        ),
        "top3_changes": sum(
            row["top3_max_det_100"] != row["top3_max_det_300"]
            for row in rows
        ),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, args.output)
    csv_path = args.output.with_suffix(".csv")
    fields = [
        "dataset",
        "model",
        "level",
        "spearman_max_det_100",
        "spearman_max_det_300",
        "delta_spearman_100_minus_300",
        "top3_max_det_100",
        "top3_max_det_300",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"EXTERNAL_MAXDET_SENSITIVITY max_abs_delta="
        f"{result['max_abs_delta_spearman']:.6g} "
        f"top3_changes={result['top3_changes']}"
    )


if __name__ == "__main__":
    main()
