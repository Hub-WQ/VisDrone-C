#!/usr/bin/env python3
"""Merge the original four models and four new models into a 12-instance table."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
from pathlib import Path

OLD_MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
)
EXTRA_MODELS = (
    "yolo11s_seed123",
    "yolo11s_seed456",
    "faster_rcnn_r50_fpn_seed123",
    "faster_rcnn_r50_fpn_seed456",
)
NEW_MODELS = (
    "yolo11n_seed123",
    "yolo11n_seed456",
    "rtdetr_l_seed123",
    "rtdetr_l_seed456",
)
EXPECTED_CONDITIONS = 124
FAMILY_MODELS = {
    "yolo11n": ("yolo11n", "yolo11n_seed123", "yolo11n_seed456"),
    "yolo11s": ("yolo11s_seed42", "yolo11s_seed123", "yolo11s_seed456"),
    "rtdetr_l": ("rtdetr_l", "rtdetr_l_seed123", "rtdetr_l_seed456"),
    "faster_rcnn_r50_fpn": (
        "faster_rcnn_r50_fpn_seed42",
        "faster_rcnn_r50_fpn_seed123",
        "faster_rcnn_r50_fpn_seed456",
    ),
}


def read_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise RuntimeError(f"Expected list in {path}")
    return rows


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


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
    mx = statistics.mean(rx)
    my = statistics.mean(ry)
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
        if abs(spearman(left, shuffled)) >= observed - 1e-15:
            extreme += 1
    return (1.0 + extreme) / (draws + 1.0)


def validate_rows(
    rows: list[dict],
    models: tuple[str, ...],
) -> tuple[set[str], dict[tuple[str, str], dict]]:
    conditions = {str(row["condition"]) for row in rows}
    if len(conditions) != EXPECTED_CONDITIONS:
        raise RuntimeError(
            f"Expected {EXPECTED_CONDITIONS} conditions, found {len(conditions)}"
        )
    indexed = {}
    for row in rows:
        key = (str(row["model"]), str(row["condition"]))
        if key in indexed:
            raise RuntimeError(f"Duplicate row: {key}")
        if row.get("status") != "complete":
            raise RuntimeError(f"Incomplete row: {key}")
        indexed[key] = row
    expected_keys = {
        (model, condition)
        for model in models
        for condition in conditions
    }
    if set(indexed) != expected_keys:
        missing = expected_keys - set(indexed)
        extra = set(indexed) - expected_keys
        raise RuntimeError(
            f"Model/condition mismatch missing={list(missing)[:5]} "
            f"extra={list(extra)[:5]}"
        )
    return conditions, indexed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--old-models", default=",".join(OLD_MODELS))
    parser.add_argument("--extra-models", default=",".join(EXTRA_MODELS))
    parser.add_argument("--new-models", default=",".join(NEW_MODELS))
    args = parser.parse_args()

    old_models = tuple(
        item.strip() for item in args.old_models.split(",") if item.strip()
    )
    extra_models = tuple(
        item.strip() for item in args.extra_models.split(",") if item.strip()
    )
    new_models = tuple(
        item.strip() for item in args.new_models.split(",") if item.strip()
    )
    all_groups = (old_models, extra_models, new_models)
    seen_models = set()
    for group in all_groups:
        if seen_models & set(group):
            raise RuntimeError("Model groups overlap")
        seen_models.update(group)

    old_rows = read_rows(args.old)
    new_rows = read_rows(args.new)
    old_conditions, old_index = validate_rows(old_rows, old_models)
    new_conditions, new_index = validate_rows(new_rows, new_models)
    source_by_model = {
        **{model: old_index for model in old_models},
        **{model: new_index for model in new_models},
    }
    condition_sets = [old_conditions, new_conditions]
    if extra_models:
        if args.extra is None:
            raise RuntimeError("--extra is required when --extra-models is non-empty")
        extra_rows = read_rows(args.extra)
        extra_conditions, extra_index = validate_rows(extra_rows, extra_models)
        condition_sets.append(extra_conditions)
        source_by_model.update({model: extra_index for model in extra_models})
    if any(conditions != old_conditions for conditions in condition_sets):
        raise RuntimeError("Condition sets differ across model groups")

    model_order = old_models + extra_models + new_models
    combined_rows = []
    for model in model_order:
        for condition in sorted(old_conditions):
            combined_rows.append(source_by_model[model][(model, condition)])
    combined_path = args.output_dir / "all124_metrics_12.json"
    atomic_json(combined_path, combined_rows)

    clean = {
        model: source_by_model[model][(model, "clean")]
        for model in model_order
    }
    degraded_conditions = sorted(old_conditions - {"clean"})
    model_summary = []
    for model in model_order:
        source = source_by_model[model]
        model_rows = [source[(model, condition)] for condition in degraded_conditions]
        clean50 = float(clean[model]["mAP50"])
        clean95 = float(clean[model]["mAP50_95"])
        if clean50 <= 0 or clean95 <= 0:
            raise RuntimeError(f"Non-positive clean metric for {model}")
        rd50 = [
            (clean50 - float(row["mAP50"])) / clean50 for row in model_rows
        ]
        rd95 = [
            (clean95 - float(row["mAP50_95"])) / clean95 for row in model_rows
        ]
        if not all(math.isfinite(value) for value in rd50 + rd95):
            raise RuntimeError(f"Non-finite RD for {model}")
        model_summary.append(
            {
                "model": model,
                "clean_mAP50": clean50,
                "clean_mAP50_95": clean95,
                "n_degraded_conditions": len(model_rows),
                "mean_RD_mAP50": statistics.mean(rd50),
                "median_RD_mAP50": statistics.median(rd50),
                "max_RD_mAP50": max(rd50),
                "mean_RD_mAP50_95": statistics.mean(rd95),
                "median_RD_mAP50_95": statistics.median(rd95),
                "max_RD_mAP50_95": max(rd95),
            }
        )

    by_model = {row["model"]: row for row in model_summary}
    family_summary = []
    for family, members in FAMILY_MODELS.items():
        missing = [model for model in members if model not in by_model]
        if missing:
            raise RuntimeError(f"Missing family members for {family}: {missing}")
        rows = [by_model[member] for member in members]
        family_summary.append(
            {
                "family": family,
                "models": ";".join(members),
                "n_seeds": len(members),
                "clean_mAP50_mean": statistics.mean(
                    row["clean_mAP50"] for row in rows
                ),
                "clean_mAP50_sample_sd": statistics.stdev(
                    row["clean_mAP50"] for row in rows
                ),
                "mean_RD_mAP50_mean": statistics.mean(
                    row["mean_RD_mAP50"] for row in rows
                ),
                "mean_RD_mAP50_sample_sd": statistics.stdev(
                    row["mean_RD_mAP50"] for row in rows
                ),
                "mean_RD_mAP50_95_mean": statistics.mean(
                    row["mean_RD_mAP50_95"] for row in rows
                ),
                "mean_RD_mAP50_95_sample_sd": statistics.stdev(
                    row["mean_RD_mAP50_95"] for row in rows
                ),
            }
        )

    clean_values = [row["clean_mAP50"] for row in model_summary]
    robustness_values = [row["mean_RD_mAP50"] for row in model_summary]
    clean_robustness = {
        "models": list(model_order),
        "spearman_clean_mAP50_vs_mean_RD_mAP50": spearman(
            clean_values, robustness_values
        ),
        "permutation_p_two_sided_100k": permutation_p(
            clean_values, robustness_values
        ),
        "leave_one_family_out": {},
        "interpretation_limit": (
            "This is a correlation over 12 fixed trained model instances "
            "from four architecture families, not a population-level "
            "architecture effect."
        ),
    }
    for family, members in FAMILY_MODELS.items():
        kept_indices = [
            index
            for index, model in enumerate(model_order)
            if model not in members
        ]
        clean_robustness["leave_one_family_out"][family] = {
            "n_models": len(kept_indices),
            "spearman": spearman(
                [clean_values[index] for index in kept_indices],
                [robustness_values[index] for index in kept_indices],
            ),
        }

    atomic_csv(args.output_dir / "all124_model_summary_12.csv", model_summary)
    atomic_json(args.output_dir / "all124_family_summary_12.json", family_summary)
    atomic_csv(args.output_dir / "all124_family_summary_12.csv", family_summary)
    atomic_json(
        args.output_dir / "clean_vs_robustness_12.json",
        clean_robustness,
    )
    atomic_json(
        args.output_dir / "all124_combine_audit.json",
        {
            "status": "complete",
            "models": list(model_order),
            "conditions": len(old_conditions),
            "rows": len(combined_rows),
            "clean_rows": len(clean),
            "degraded_conditions_per_model": len(degraded_conditions),
            "combined_metrics": str(combined_path),
            "clean_vs_robustness": str(
                args.output_dir / "clean_vs_robustness_12.json"
            ),
        },
    )
    print(
        f"COMBINE_ALL124_COMPLETE models={len(model_order)} "
        f"conditions={len(old_conditions)} rows={len(combined_rows)}"
    )
    print(f"WROTE {combined_path}")


if __name__ == "__main__":
    main()
