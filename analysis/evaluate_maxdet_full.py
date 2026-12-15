#!/usr/bin/env python3
"""Evaluate max_det=100/300 on all 548 VisDrone-C images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    DETECTIONS_ROOT,
    V3_OUTPUT_ROOT,
)

from reconcile_pycoco import evaluate_pycoco  # noqa: E402
from utils.detection_store import load_detections  # noqa: E402

MODEL_FILES = {
    "yolo11n": "yolo11n",
    "yolo11s_seed42": "yolo11s_seed42",
    "rtdetr_l": "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42": "faster_rcnn_r50_fpn_seed42",
}
CONDITIONS = (
    "clean",
    "C1_L2",
    "C1_L3",
    "C2_L2",
    "fog_L2",
    "fog_L3",
    "rain_L2",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_task(
    model: str,
    condition: str,
    detection_path_text: str,
) -> dict:
    path = Path(detection_path_text)
    ids, detections, ground_truths = load_detections(str(path))
    row = {
        "model": model,
        "condition": condition,
        "detection_path": str(path),
        "detection_sha256": sha256_file(path),
        "n_images": len(ids),
    }
    for max_det in (100, 300):
        metrics = evaluate_pycoco(
            ids,
            detections,
            ground_truths,
            max_det=max_det,
        )
        row[f"mAP50_m{max_det}"] = metrics["mAP50"]
        row[f"mAP50_95_m{max_det}"] = metrics["mAP50_95"]
    row["delta50_m300_minus_m100"] = (
        row["mAP50_m300"] - row["mAP50_m100"]
    )
    row["delta5095_m300_minus_m100"] = (
        row["mAP50_95_m300"] - row["mAP50_95_m100"]
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--detections",
        type=Path,
        default=DETECTIONS_ROOT,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "maxdet_full548.json"
        ),
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    tasks = []
    for model, prefix in MODEL_FILES.items():
        for condition in CONDITIONS:
            path = args.detections / f"{prefix}_{condition}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            tasks.append((model, condition, str(path)))

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_task, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(
                f"{index}/{len(tasks)} {row['model']} {row['condition']} "
                f"delta50={row['delta50_m300_minus_m100']:+.6f}",
                flush=True,
            )
    rows.sort(key=lambda row: (row["model"], row["condition"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with args.output.with_suffix(".csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
