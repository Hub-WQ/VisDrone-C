#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

MODELS = {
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
}
FIELDS = (
    "mAP50",
    "mAP50_95",
    "mAP75",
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
    if len(rows) != 1488:
        errors.append(f"rows={len(rows)} expected=1488")
    keys = [(row.get("model"), row.get("condition")) for row in rows]
    if len(set(keys)) != len(keys):
        errors.append("duplicate model/condition keys")
    if {key[0] for key in keys} != MODELS:
        errors.append("model set differs")
    counts: dict[str, set[str]] = {}
    for model, condition in keys:
        counts.setdefault(str(model), set()).add(str(condition))
    for model in MODELS:
        if len(counts.get(model, set())) != 124:
            errors.append(f"{model}: condition count={len(counts.get(model, set()))}")
    all_condition_sets = list(counts.values())
    if all_condition_sets and any(
        conditions != all_condition_sets[0]
        for conditions in all_condition_sets[1:]
    ):
        errors.append("condition sets differ")
    for row in rows:
        label = f"{row.get('model')}/{row.get('condition')}"
        if row.get("status") != "complete":
            errors.append(f"{label}: status not complete")
        for field in FIELDS:
            value = row.get(field)
            if (
                not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                errors.append(f"{label}: invalid {field}")
        path = Path(str(row.get("detection_path", "")))
        if not path.is_file() or path.stat().st_size <= 0:
            errors.append(f"{label}: detection missing")
        if not row.get("detection_sha256"):
            errors.append(f"{label}: detection SHA missing")
    print(
        "ALL124_VEHICLE_VALIDATION",
        "rows",
        len(rows),
        "models",
        len({key[0] for key in keys}),
        "errors",
        len(errors),
    )
    for error in errors[:50]:
        print(error)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
