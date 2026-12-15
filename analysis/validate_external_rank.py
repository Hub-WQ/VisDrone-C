#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--expected-draws", type=int, required=True)
    parser.add_argument(
        "--expected-block-scheme",
        choices=(
            "equal_block",
            "size_weighted_block",
            "image_iid",
            "two_stage_block_image",
        ),
        required=True,
    )
    parser.add_argument("--expected-conditions", type=int, default=29)
    parser.add_argument(
        "--allow-point-outside-ci",
        action="store_true",
        help="Allow a sensitivity bootstrap with known finite-sample bias",
    )
    args = parser.parse_args()
    data = json.loads(args.bootstrap.read_text(encoding="utf-8"))
    errors: list[str] = []
    if data.get("status") != "complete":
        errors.append("status is not complete")
    if data.get("draws") != args.expected_draws:
        errors.append(
            f"draws={data.get('draws')} expected={args.expected_draws}"
        )
    if data.get("block_scheme") != args.expected_block_scheme:
        errors.append(
            f"block_scheme={data.get('block_scheme')} "
            f"expected={args.expected_block_scheme}"
        )
    rows = data.get("rows", [])
    if len(rows) != 8:
        errors.append(f"row count={len(rows)} expected=8")
    keys = [(row.get("dataset"), row.get("model")) for row in rows]
    if len(keys) != len(set(keys)):
        errors.append("duplicate dataset/model rows")
    expected_keys = {
        (dataset, model)
        for dataset in ("UAVDT", "DroneVehicle")
        for model in (
            "faster_rcnn_r50_fpn_seed42",
            "rtdetr_l",
            "yolo11n",
            "yolo11s_seed42",
        )
    }
    if set(keys) != expected_keys:
        errors.append(f"dataset/model keys differ: {sorted(keys)}")

    for row in rows:
        label = f"{row.get('dataset')}/{row.get('model')}"
        if row.get("block_scheme") != args.expected_block_scheme:
            errors.append(f"{label}: row block_scheme mismatch")
        if row.get("draws") != args.expected_draws:
            errors.append(f"{label}: row draws mismatch")
        if not finite(row.get("max_full_sample_ap50_surrogate_diff")):
            errors.append(f"{label}: missing AP surrogate validation")
        elif row["max_full_sample_ap50_surrogate_diff"] > 2e-4:
            errors.append(f"{label}: AP surrogate validation above 2e-4")
        for level in ("L2", "L4"):
            result = row.get("results", {}).get(level, {})
            point = result.get("spearman_point")
            interval = result.get("spearman_ci95")
            q_value = result.get("q_BH_16_permutation")
            if not finite(point):
                errors.append(f"{label}/{level}: invalid point")
            if (
                not isinstance(interval, list)
                or len(interval) != 2
                or not all(finite(value) for value in interval)
            ):
                errors.append(f"{label}/{level}: invalid CI")
            elif (
                not args.allow_point_outside_ci
                and finite(point)
                and not (interval[0] <= point <= interval[1])
            ):
                errors.append(
                    f"{label}/{level}: CI does not contain point "
                    f"{interval} vs {point}"
                )
            if not finite(q_value) or not (0.0 <= float(q_value) <= 1.0):
                errors.append(f"{label}/{level}: invalid BH q-value")
        condition_intervals = row.get("condition_intervals_mAP50", {})
        if len(condition_intervals) != args.expected_conditions:
            errors.append(
                f"{label}: condition interval count="
                f"{len(condition_intervals)} "
                f"expected={args.expected_conditions}"
            )
        for condition, values in condition_intervals.items():
            for field in (
                "mAP50_point",
                "RD_point",
            ):
                if not finite(values.get(field)):
                    errors.append(f"{label}/{condition}: invalid {field}")
            for field in ("mAP50_ci95", "RD_ci95"):
                interval = values.get(field)
                if (
                    not isinstance(interval, list)
                    or len(interval) != 2
                    or not all(finite(value) for value in interval)
                ):
                    errors.append(f"{label}/{condition}: invalid {field}")

    if errors:
        print("VALIDATION_FAILED")
        for error in errors:
            print(error)
        raise SystemExit(1)
    print(
        "EXTERNAL_RANK_VALIDATION_OK "
        f"draws={args.expected_draws} "
        f"scheme={args.expected_block_scheme} rows=8 "
        f"conditions={args.expected_conditions}"
    )


if __name__ == "__main__":
    main()
