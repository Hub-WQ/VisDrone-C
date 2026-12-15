#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "yolo11s_seed123",
    "yolo11s_seed456",
    "rtdetr_l",
    "rtdetr_l_seed123",
    "rtdetr_l_seed456",
    "faster_rcnn_r50_fpn_seed42",
    "faster_rcnn_r50_fpn_seed123",
    "faster_rcnn_r50_fpn_seed456",
    "yolo11n_seed123",
    "yolo11n_seed456",
)
VEHICLE_SUBSET_MODELS = set(MODELS) - {
    "yolo11n_seed123",
    "yolo11n_seed456",
    "rtdetr_l_seed123",
    "rtdetr_l_seed456",
}
CORE_FIELDS = (
    "mAP50",
    "mAP50_95",
    "mAP75",
)
VEHICLE_SUBSET_FIELDS = (
    "vehicle3_mAP50",
    "vehicle3_mAP50_95",
    "vehicle4_mAP50",
    "vehicle4_mAP50_95",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.metrics.read_text(encoding="utf-8"))
    errors = []
    if len(rows) != 12 * 124:
        errors.append(f"row count={len(rows)} expected=1488")
    keys = [(row.get("model"), row.get("condition")) for row in rows]
    if len(keys) != len(set(keys)):
        errors.append("duplicate model/condition rows")
    models = {key[0] for key in keys}
    if models != set(MODELS):
        errors.append(f"model set differs: {sorted(models)}")
    condition_counts = {}
    for model, condition in keys:
        condition_counts.setdefault(model, set()).add(condition)
    for model in MODELS:
        if len(condition_counts.get(model, set())) != 124:
            errors.append(
                f"{model}: condition count="
                f"{len(condition_counts.get(model, set()))} expected=124"
            )
    condition_sets = list(condition_counts.values())
    if condition_sets and any(values != condition_sets[0] for values in condition_sets[1:]):
        errors.append("condition sets differ across models")
    for row in rows:
        label = f"{row.get('model')}/{row.get('condition')}"
        if row.get("status") != "complete":
            errors.append(f"{label}: status is not complete")
        for field in CORE_FIELDS:
            value = row.get(field)
            if (
                not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                errors.append(f"{label}: invalid {field}")
        for field in VEHICLE_SUBSET_FIELDS:
            value = row.get(field)
            if row.get("model") in VEHICLE_SUBSET_MODELS:
                if (
                    not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or not 0.0 <= float(value) <= 1.0
                ):
                    errors.append(
                        f"{label}: invalid required vehicle-subset {field}"
                    )
            elif value is not None:
                errors.append(
                    f"{label}: unexpected vehicle-subset {field} for "
                    "model where that summary was not requested"
                )
        detection = Path(str(row.get("detection_path", "")))
        if not detection.is_file():
            errors.append(f"{label}: detection file missing")
        if not row.get("detection_sha256"):
            errors.append(f"{label}: detection SHA missing")
        if detection.suffix == ".npz" and not row.get("ground_truth_sha256"):
            errors.append(f"{label}: NPZ GT source SHA missing")
    if errors:
        print("ALL124_12_VALIDATION_FAILED errors=" + str(len(errors)))
        for error in errors[:50]:
            print(error)
        if len(errors) > 50:
            print(f"... {len(errors) - 50} additional errors omitted")
        raise SystemExit(1)
    print(
        "ALL124_12_VALIDATION_OK rows=1488 models=12 "
        "conditions_per_model=124 vehicle_subset_rows=992 "
        "vehicle_subset_not_evaluated_rows=496"
    )


if __name__ == "__main__":
    main()
