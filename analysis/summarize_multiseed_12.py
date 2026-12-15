#!/usr/bin/env python3
"""Summarize key 12-instance effects by architecture family."""

from __future__ import annotations

import argparse
import math
import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

FAMILIES = {
    "yolo11n": ("yolo11n", "yolo11n_seed123", "yolo11n_seed456"),
    "yolo11s": ("yolo11s_seed42", "yolo11s_seed123", "yolo11s_seed456"),
    "rtdetr_l": ("rtdetr_l", "rtdetr_l_seed123", "rtdetr_l_seed456"),
    "faster_rcnn_r50_fpn": (
        "faster_rcnn_r50_fpn_seed42",
        "faster_rcnn_r50_fpn_seed123",
        "faster_rcnn_r50_fpn_seed456",
    ),
}


def atomic_json(path: Path, value) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def describe(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "positive": sum(value > 0 for value in values),
        "negative": sum(value < 0 for value in values),
        "zero": sum(value == 0 for value in values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--order-bootstrap", type=Path, required=True)
    parser.add_argument("--signal", type=Path, required=True)
    parser.add_argument("--c2", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    order = json.loads(args.order_bootstrap.read_text(encoding="utf-8"))
    signal = json.loads(args.signal.read_text(encoding="utf-8"))
    c2 = json.loads(args.c2.read_text(encoding="utf-8"))

    order_values = defaultdict(list)
    for case, levels in order["cases"].items():
        for level_text, endpoint in levels.items():
            level = int(level_text)
            for model_row in endpoint["models"]:
                order_values[(case, level, model_row["model"])].append(
                    float(model_row["point_pycoco"])
                )
    if any(len(values) != 1 for values in order_values.values()):
        raise RuntimeError("Duplicate order model rows")
    if len(order_values) != 252:
        raise RuntimeError(
            f"Expected 252 order model rows, got {len(order_values)}"
        )

    signal_values = {
        row["model"]: float(row["point_C2n_minus_reverse_mAP50"])
        for row in signal["models"]
    }
    c2_values = {
        row["model"]: float(row["C2_minus_rain_mAP50"])
        for row in c2["rows"]
    }
    model_names = {model for _, _, model in order_values}
    if set(signal_values) != model_names or set(c2_values) != model_names:
        raise RuntimeError("Model sets differ across 12-instance analyses")
    if len(signal_values) != 12 or len(c2_values) != 12:
        raise RuntimeError("12-instance analyses do not contain 12 models")
    if any(not math.isfinite(value) for value in signal_values.values()):
        raise RuntimeError("Non-finite signal effect")
    if any(not math.isfinite(value) for value in c2_values.values()):
        raise RuntimeError("Non-finite C2 effect")

    order_summary = []
    case_levels = sorted({(case, level) for case, level, _ in order_values})
    for family, members in FAMILIES.items():
        for case, level in case_levels:
            values = [
                order_values[(case, level, model)][0] for model in members
            ]
            order_summary.append(
                {
                    "family": family,
                    "case": case,
                    "level": level,
                    **describe(values),
                }
            )

    key_effects = []
    for family, members in FAMILIES.items():
        key_effects.append(
            {
                "family": family,
                "signal_noise_C2n_minus_reverse": describe(
                    [signal_values[model] for model in members]
                ),
                "C2_minus_rain": describe(
                    [c2_values[model] for model in members]
                ),
            }
        )

    result = {
        "status": "complete",
        "analysis_scope": (
            "Within-architecture training-seed descriptive mean and sample SD; "
            "not a hierarchical population model."
        ),
        "families": FAMILIES,
        "order_family_summary": order_summary,
        "key_effect_family_summary": key_effects,
        "signal_pooled": {
            "mean": float(signal["pooled_C2n_minus_reverse_mAP50"])
            if "pooled_C2n_minus_reverse_mAP50" in signal
            else float(signal["pooled_model_mean_effect_mAP50"]),
            "ci95": signal["pooled_ci95"],
        },
        "c2_pooled": {
            "mean": float(c2["pooled_C2_minus_rain_mAP50"]),
            "ci95": c2["pooled_C2_minus_rain_mAP50_ci95"],
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output_dir / "multiseed_12_summary.json", result)
    atomic_csv(
        args.output_dir / "multiseed_12_order_family_summary.csv",
        order_summary,
    )
    print(
        f"MULTISEED_12_SUMMARY_COMPLETE families={len(FAMILIES)} "
        f"order_endpoints={len(case_levels)}"
    )


if __name__ == "__main__":
    main()
