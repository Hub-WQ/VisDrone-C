#!/usr/bin/env python3
"""Report macro and GT-weighted external class AP/RD."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import (
    V3_OUTPUT_ROOT,
)

DATASETS = ("UAVDT", "DroneVehicle")
MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
)
ANCHORS = {
    "low_light_L1",
    "fog_L1",
    "gaussian_noise_L1",
    "resolution_drop_L1",
}


def weighted(values: list[tuple[float | None, int]]) -> float | None:
    if any(value is None and count > 0 for value, count in values):
        return None
    valid = [
        (float(value), count)
        for value, count in values
        if value is not None and count > 0
    ]
    if not valid:
        return None
    denominator = sum(count for _, count in valid)
    return sum(value * count for value, count in valid) / denominator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "external_metrics_v2"
        ),
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=V3_OUTPUT_ROOT / "external",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "external_class_metrics.json"
        ),
    )
    args = parser.parse_args()

    per_condition = []
    summary = []
    for dataset in DATASETS:
        gt = json.loads(
            (args.data / dataset / "gt_coco.json").read_text(encoding="utf-8")
        )
        category_names = {
            int(category["id"]): str(category["name"])
            for category in gt["categories"]
        }
        gt_counts = {category_id: 0 for category_id in category_names}
        for annotation in gt["annotations"]:
            if int(annotation.get("iscrowd", 0)) == 0:
                gt_counts[int(annotation["category_id"])] += 1

        rows = json.loads(
            (args.metrics / dataset / "all_metrics.json").read_text(
                encoding="utf-8"
            )
        )
        indexed = {
            (str(row["model"]), str(row["condition"])): row for row in rows
        }
        for model in MODELS:
            clean = indexed[(model, "clean")]
            clean_classes = clean["max_det_300"]["per_class_AP50"]
            for condition in sorted(
                {condition for row_model, condition in indexed if row_model == model}
            ):
                row = indexed[(model, condition)]
                values = []
                class_rows = []
                for category_id, name in sorted(category_names.items()):
                    class_id = str(category_id)
                    ap50 = row["max_det_300"]["per_class_AP50"][class_id]["AP50"]
                    clean_ap50 = clean_classes[class_id]["AP50"]
                    rd50 = (
                        (float(clean_ap50) - float(ap50)) / float(clean_ap50)
                        if ap50 is not None
                        and clean_ap50 is not None
                        and float(clean_ap50) > 0
                        else None
                    )
                    values.append((ap50, gt_counts[category_id]))
                    class_rows.append(
                        {
                            "category_id": category_id,
                            "name": name,
                            "n_gt": gt_counts[category_id],
                            "AP50": ap50,
                            "RD50_from_clean": rd50,
                        }
                    )
                weighted_ap = weighted(values)
                per_condition.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "condition": condition,
                        "macro_mAP50": row["max_det_300"]["mAP50"],
                        "gt_weighted_mAP50": weighted_ap,
                        "classes": class_rows,
                    }
                )

            clean_row = next(
                row
                for row in per_condition
                if row["dataset"] == dataset
                and row["model"] == model
                and row["condition"] == "clean"
            )
            degraded = [
                row
                for row in per_condition
                if row["dataset"] == dataset
                and row["model"] == model
                and row["condition"] != "clean"
                and row["condition"] not in ANCHORS
            ]
            macro_rd = [
                (clean_row["macro_mAP50"] - row["macro_mAP50"])
                / clean_row["macro_mAP50"]
                for row in degraded
            ]
            weighted_rd = [
                (
                    clean_row["gt_weighted_mAP50"]
                    - row["gt_weighted_mAP50"]
                )
                / clean_row["gt_weighted_mAP50"]
                for row in degraded
                if clean_row["gt_weighted_mAP50"] is not None
                and row["gt_weighted_mAP50"] is not None
            ]
            summary.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "clean_macro_mAP50": clean_row["macro_mAP50"],
                    "clean_gt_weighted_mAP50": clean_row[
                        "gt_weighted_mAP50"
                    ],
                    "mean_macro_RD_over_all_conditions": sum(macro_rd)
                    / len(macro_rd),
                    "mean_gt_weighted_RD_over_all_conditions": (
                        sum(weighted_rd) / len(weighted_rd)
                        if weighted_rd
                        else None
                    ),
                    "n_conditions": len(degraded),
                    "class_filtering": (
                        "mAP excludes classes without GT; weighted AP uses "
                        "non-crowd GT counts and excludes classes without GT"
                    ),
                }
            )

    if not all(
        math.isfinite(float(row["macro_mAP50"]))
        for row in per_condition
    ):
        raise RuntimeError("Non-finite macro mAP")
    result = {
        "status": "complete",
        "datasets": list(DATASETS),
        "models": list(MODELS),
        "summary": summary,
        "condition_rows": per_condition,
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
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_csv, csv_path)
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
