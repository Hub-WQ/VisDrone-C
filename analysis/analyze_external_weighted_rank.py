#!/usr/bin/env python3
"""GT-weighted class-mAP sensitivity for external family-rank transfer."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import defaultdict
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import (
    VISDRONE_C_ROOT,
)
VISDRONE_LABELS = VISDRONE_C_ROOT / "clean" / "labels"
FAMILIES = (
    "low_light",
    "overexposure",
    "contrast_drop",
    "motion_blur",
    "gaussian_blur",
    "gaussian_noise",
    "salt_pepper",
    "fog",
    "rain",
    "snow",
    "lens_flare",
    "jpeg_compression",
    "resolution_drop",
    "color_shift",
)
DATASET_CLASSES = {
    "UAVDT": (3, 5, 8),
    "DroneVehicle": (3, 4, 5, 8),
}
CLASS_NAMES = {3: "car", 4: "van", 5: "truck", 8: "bus"}
MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
)


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    output = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + 1 + end) / 2.0
        for position in range(index, end):
            output[order[position]] = rank
        index = end
    return output


def spearman(left: list[float], right: list[float]) -> float:
    rx = ranks(left)
    ry = ranks(right)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    numerator = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    denominator = math.sqrt(
        sum((x - mx) ** 2 for x in rx)
        * sum((y - my) ** 2 for y in ry)
    )
    return numerator / denominator if denominator > 0 else 0.0


def permutation_p(
    left: list[float],
    right: list[float],
    *,
    draws: int = 100_000,
    seed: int = 20261112,
) -> float:
    observed = abs(spearman(left, right))
    rng = random.Random(seed)
    shuffled = list(right)
    extreme = 0
    for _ in range(draws):
        rng.shuffle(shuffled)
        extreme += abs(spearman(left, shuffled)) >= observed - 1e-15
    return (1.0 + extreme) / (1.0 + draws)


def bh_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=p_values.__getitem__)
    adjusted = [1.0] * count
    running = 1.0
    for reverse_index in range(count - 1, -1, -1):
        index = order[reverse_index]
        value = min(1.0, p_values[index] * count / (reverse_index + 1))
        running = min(running, value)
        adjusted[index] = running
    return adjusted


def internal_class_counts() -> dict[int, int]:
    counts = defaultdict(int)
    for path in VISDRONE_LABELS.glob("*.txt"):
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                counts[int(parts[0])] += 1
    return dict(counts)


def weighted_internal(
    row: dict,
    dataset: str,
    counts: dict[int, int],
) -> float:
    prefix = "vehicle3" if dataset == "UAVDT" else "vehicle4"
    per_class = row[f"{prefix}_per_class_AP"]
    total_weight = 0
    numerator = 0.0
    for category_id in DATASET_CLASSES[dataset]:
        weight = counts[category_id]
        ap50 = per_class[str(category_id)]["AP50"]
        if ap50 is None:
            raise RuntimeError(f"Internal AP missing for class {category_id}")
        numerator += float(ap50) * weight
        total_weight += weight
    return numerator / total_weight


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--external-classes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference_rows = json.loads(args.reference.read_text(encoding="utf-8"))
    reference = {
        (row["model"], row["condition"]): row for row in reference_rows
    }
    class_data = json.loads(args.external_classes.read_text(encoding="utf-8"))
    external = {
        (row["dataset"], row["model"], row["condition"]): row
        for row in class_data["condition_rows"]
    }
    counts = internal_class_counts()

    rows = []
    for dataset in ("UAVDT", "DroneVehicle"):
        for model in MODELS:
            internal_clean = weighted_internal(
                reference[(model, "clean")], dataset, counts
            )
            external_clean_row = external[(dataset, model, "clean")]
            external_clean_weights = {
                row["name"]: row["n_gt"] for row in external_clean_row["classes"]
            }
            external_clean = sum(
                float(row["AP50"]) * external_clean_weights[row["name"]]
                for row in external_clean_row["classes"]
                if row["n_gt"] > 0
            ) / sum(
                row["n_gt"]
                for row in external_clean_row["classes"]
                if row["n_gt"] > 0
            )
            for level in (2, 4):
                internal_curve = []
                external_curve = []
                for family in FAMILIES:
                    condition = f"{family}_L{level}"
                    internal_value = weighted_internal(
                        reference[(model, condition)], dataset, counts
                    )
                    internal_curve.append(
                        (internal_clean - internal_value) / internal_clean
                    )
                    ext_row = external[(dataset, model, condition)]
                    ext_value = sum(
                        float(row["AP50"]) * row["n_gt"]
                        for row in ext_row["classes"]
                        if row["n_gt"] > 0
                    ) / sum(
                        row["n_gt"]
                        for row in ext_row["classes"]
                        if row["n_gt"] > 0
                    )
                    external_curve.append(
                        (external_clean - ext_value) / external_clean
                    )
                internal_top = set(
                    sorted(
                        range(len(FAMILIES)),
                        key=internal_curve.__getitem__,
                        reverse=True,
                    )[:3]
                )
                external_top = set(
                    sorted(
                        range(len(FAMILIES)),
                        key=external_curve.__getitem__,
                        reverse=True,
                    )[:3]
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "level": level,
                        "internal_curve": internal_curve,
                        "external_curve": external_curve,
                        "families": list(FAMILIES),
                        "spearman": spearman(internal_curve, external_curve),
                        "permutation_p": permutation_p(
                            internal_curve, external_curve
                        ),
                        "top3_hits": len(internal_top & external_top),
                    }
                )
    q_values = bh_adjust([row["permutation_p"] for row in rows])
    for row, q_value in zip(rows, q_values):
        row["q_BH_16"] = q_value
        row["replicates"] = (
            row["spearman"] > 0 and q_value < 0.05 and row["top3_hits"] >= 2
        )
    result = {
        "status": "complete",
        "analysis_role": "GT-weighted class-mAP sensitivity",
        "internal_class_counts": counts,
        "datasets": DATASET_CLASSES,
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
    temporary_csv = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "dataset",
            "model",
            "level",
            "spearman",
            "permutation_p",
            "q_BH_16",
            "top3_hits",
            "replicates",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_csv, csv_path)
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
