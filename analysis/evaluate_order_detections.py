#!/usr/bin/env python3
"""Parallel pycocotools evaluation of saved order-condition detections."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from reconcile_pycoco import evaluate_pycoco  # noqa: E402
from utils.detection_store import load_detections  # noqa: E402

MODEL_NAMES = (
    "faster_rcnn_r50_fpn_seed42",
    "faster_rcnn_r50_fpn_seed123",
    "faster_rcnn_r50_fpn_seed456",
    "yolo11s_seed42",
    "yolo11s_seed123",
    "yolo11s_seed456",
    "yolo11n",
    "yolo11n_seed123",
    "yolo11n_seed456",
    "rtdetr_l",
    "rtdetr_l_seed123",
    "rtdetr_l_seed456",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def evaluate_one(detection_path_text: str, output_dir_text: str) -> dict[str, object]:
    detection_path = Path(detection_path_text)
    output_dir = Path(output_dir_text)
    model = max(
        (
            candidate
            for candidate in MODEL_NAMES
            if detection_path.stem.startswith(f"{candidate}_")
        ),
        key=len,
        default=None,
    )
    if model is None:
        raise ValueError(f"Unexpected detection filename: {detection_path.name}")
    condition = detection_path.stem[len(model) + 1 :]
    output_path = output_dir / f"{model}_{condition}.json"

    if output_path.is_file():
        cached = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            cached.get("detection_sha256") == sha256_file(detection_path)
            and cached.get("status") == "complete"
        ):
            return cached

    started = time.time()
    image_ids, detections, ground_truths = load_detections(str(detection_path))
    metrics = evaluate_pycoco(
        image_ids,
        detections,
        ground_truths,
        max_det=300,
    )
    metrics.update(
        {
            "status": "complete",
            "model": model,
            "condition": condition,
            "detection_path": str(detection_path),
            "detection_sha256": sha256_file(detection_path),
            "n_images": len(image_ids),
            "n_gt": int(
                sum(len(np.asarray(ground_truths[str(i)])) for i in image_ids)
            ),
            "n_det": int(
                sum(len(np.asarray(detections[str(i)])) for i in image_ids)
            ),
            "elapsed_seconds": time.time() - started,
        }
    )
    atomic_json(output_path, metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    files = sorted(
        path
        for path in args.detections.glob("*.json")
        if any(path.stem.startswith(f"{model}_") for model in MODEL_NAMES)
        and not path.name.endswith("_results.json")
    )
    if not files:
        raise SystemExit("No condition detection files found")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(evaluate_one, str(path), str(args.output_dir)): path
            for path in files
        }
        for index, future in enumerate(as_completed(futures), 1):
            path = futures[future]
            row = future.result()
            rows.append(row)
            print(
                f"{index}/{len(files)} {path.name} "
                f"mAP50={row.get('mAP50')}",
                flush=True,
            )
    rows.sort(key=lambda row: (str(row["model"]), str(row["condition"])))

    json_path = args.output_dir / "all_metrics.json"
    csv_path = args.output_dir / "all_metrics.csv"
    atomic_json(json_path, rows)
    fieldnames = [
        "status",
        "model",
        "condition",
        "mAP50",
        "mAP50_95",
        "mAP75",
        "n_images",
        "n_gt",
        "n_det",
        "max_det",
        "per_class_AP",
        "detection_sha256",
        "detection_path",
        "elapsed_seconds",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            output_row = dict(row)
            per_class = output_row.get("per_class_AP")
            output_row["per_class_AP"] = (
                json.dumps(per_class, sort_keys=True)
                if per_class is not None
                else ""
            )
            writer.writerow(output_row)
    print(
        f"ORDER_METRICS_COMPLETE files={len(rows)} "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
