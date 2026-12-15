#!/usr/bin/env python3
"""Summarize additional component-shared realizations for C2/C3/C6."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
)
CASES = ("C2", "C3", "C6")
VARIANTS = (1, 2)
LEVEL_BY_CASE = {"C2": 2, "C3": 2, "C6": 1}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--main-metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    metric_rows = json.loads(args.metrics.read_text(encoding="utf-8"))
    metrics = {
        (str(row["model"]), str(row["condition"])): row
        for row in metric_rows
    }
    main_rows = json.loads(args.main_metrics.read_text(encoding="utf-8"))
    main = {
        (str(row["model"]), str(row["condition"])): row
        for row in main_rows
    }

    detail = []
    for case in CASES:
        level = LEVEL_BY_CASE[case]
        for variant in VARIANTS:
            for model in MODELS:
                forward = f"{case}S{variant}_L{level}"
                reverse = f"{case}S{variant}R_L{level}"
                effect50 = float(metrics[(model, reverse)]["mAP50"]) - float(
                    metrics[(model, forward)]["mAP50"]
                )
                effect95 = float(
                    metrics[(model, reverse)]["mAP50_95"]
                ) - float(metrics[(model, forward)]["mAP50_95"])
                main_effect50 = float(
                    main[(model, f"{case}R_L{level}")]["mAP50"]
                ) - float(main[(model, f"{case}_L{level}")]["mAP50"])
                detail.append(
                    {
                        "case": case,
                        "variant": variant,
                        "level": level,
                        "model": model,
                        "forward": forward,
                        "reverse": reverse,
                        "reverse_minus_forward_mAP50": effect50,
                        "reverse_minus_forward_mAP50_95": effect95,
                        "main_reverse_minus_forward_mAP50": main_effect50,
                        "same_sign_mAP50": (
                            (effect50 > 0 and main_effect50 > 0)
                            or (effect50 < 0 and main_effect50 < 0)
                            or (effect50 == 0 and main_effect50 == 0)
                        ),
                    }
                )

    summary = []
    for case in CASES:
        for variant in VARIANTS:
            rows = [
                row
                for row in detail
                if row["case"] == case and row["variant"] == variant
            ]
            summary.append(
                {
                    "case": case,
                    "level": LEVEL_BY_CASE[case],
                    "variant": variant,
                    "pooled_reverse_minus_forward_mAP50": sum(
                        row["reverse_minus_forward_mAP50"] for row in rows
                    )
                    / len(rows),
                    "pooled_reverse_minus_forward_mAP50_95": sum(
                        row["reverse_minus_forward_mAP50_95"] for row in rows
                    )
                    / len(rows),
                    "positive_models": sum(
                        row["reverse_minus_forward_mAP50"] > 0 for row in rows
                    ),
                    "negative_models": sum(
                        row["reverse_minus_forward_mAP50"] < 0 for row in rows
                    ),
                    "main_sign_matches": sum(
                        row["same_sign_mAP50"] for row in rows
                    ),
                    "compared_models": len(rows),
                }
            )

    result = {
        "status": "complete",
        "analysis_status": "post_hoc_sensitivity",
        "confirmatory_role": "none",
        "models": list(MODELS),
        "case_variant_summary": summary,
        "model_detail": detail,
        "interpretation": (
            "Additional component-shared realizations test whether the "
            "direction of the frozen main realization is stable across "
            "renderer seeds. This is not a new benchmark condition family."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, args.output)

    csv_path = args.output.with_suffix(".csv")
    temporary_csv = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_csv, csv_path)
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
