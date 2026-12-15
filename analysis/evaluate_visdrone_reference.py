#!/usr/bin/env python3
"""Create pycocotools reference metrics for the four seed42 models."""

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
from utils.paths import (
    DETECTIONS_ROOT,
    V3_OUTPUT_ROOT,
)

from reconcile_pycoco import evaluate_pycoco  # noqa: E402
from utils.detection_store import (  # noqa: E402
    load_detections,
    load_legacy_npz_detections,
)

MODEL_FILES = {
    "yolo11n": "yolo11n",
    "yolo11s_seed42": "yolo11s_seed42",
    "rtdetr_l": "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42": "faster_rcnn_r50_fpn_seed42",
}
SINGLE_FAMILIES = [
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
]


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


def evaluate_task(
    model: str,
    condition: str,
    detection_path_text: str,
    output_dir_text: str,
    ground_truth_path_text: str | None = None,
) -> dict:
    detection_path = Path(detection_path_text)
    ground_truth_path = (
        Path(ground_truth_path_text) if ground_truth_path_text else None
    )
    output_path = Path(output_dir_text) / f"{model}_{condition}.json"
    sha = sha256_file(detection_path)
    ground_truth_sha = (
        sha256_file(ground_truth_path) if ground_truth_path else None
    )
    if output_path.is_file():
        cached = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            cached.get("detection_sha256") == sha
            and cached.get("ground_truth_sha256") == ground_truth_sha
            and "vehicle3_mAP50" in cached
            and "vehicle4_mAP50" in cached
            and "per_class_AP" in cached
            and "vehicle3_per_class_AP" in cached
            and "vehicle4_per_class_AP" in cached
        ):
            return cached
    started = time.time()
    if detection_path.suffix == ".npz":
        if ground_truth_path is None:
            raise ValueError("Legacy NPZ requires a ground-truth JSON source")
        image_ids, detections = load_legacy_npz_detections(
            str(detection_path)
        )
        reference = json.loads(
            ground_truth_path.read_text(encoding="utf-8")
        )
        reference_ids = [str(value) for value in reference["image_ids"]]
        if image_ids != reference_ids:
            raise ValueError(
                "Legacy NPZ image IDs differ from the ground-truth source"
            )
        ground_truths = {
            str(key): (
                np.asarray(value, dtype=np.float64)
                if value
                else np.zeros((0, 5), dtype=np.float64)
            )
            for key, value in reference["ground_truths"].items()
        }
        if set(ground_truths) != {str(image_id) for image_id in image_ids}:
            raise ValueError(
                "Ground-truth JSON keys differ from legacy NPZ image IDs"
            )
    else:
        image_ids, detections, ground_truths = load_detections(
            str(detection_path)
        )
    metrics = evaluate_pycoco(
        image_ids,
        detections,
        ground_truths,
        max_det=300,
    )
    restricted = {}
    for label, allowed in (
        ("vehicle3", {3, 5, 8}),
        ("vehicle4", {3, 4, 5, 8}),
    ):
        filtered_detections = {}
        filtered_ground_truths = {}
        for image_id in image_ids:
            key = str(image_id)
            det = np.asarray(detections[key])
            gt = np.asarray(ground_truths[key])
            filtered_detections[key] = (
                det[np.isin(det[:, 5].astype(int), sorted(allowed))]
                if len(det) else det
            )
            filtered_ground_truths[key] = (
                gt[np.isin(gt[:, 4].astype(int), sorted(allowed))]
                if len(gt) else gt
            )
        restricted_metrics = evaluate_pycoco(
            image_ids,
            filtered_detections,
            filtered_ground_truths,
            max_det=300,
        )
        for metric_name, value in restricted_metrics.items():
            restricted[f"{label}_{metric_name}"] = value
    result = {
        "status": "complete",
        "model": model,
        "condition": condition,
        "detection_path": str(detection_path),
        "detection_sha256": sha,
        "ground_truth_path": (
            str(ground_truth_path) if ground_truth_path else None
        ),
        "ground_truth_sha256": ground_truth_sha,
        "n_images": len(image_ids),
        "n_gt": int(
            sum(len(np.asarray(ground_truths[str(image_id)])) for image_id in image_ids)
        ),
        "n_det": int(
            sum(len(np.asarray(detections[str(image_id)])) for image_id in image_ids)
        ),
        "elapsed_seconds": time.time() - started,
        **metrics,
        **restricted,
    }
    atomic_json(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--detections",
        type=Path,
        default=DETECTIONS_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "reference_metrics"
        ),
    )
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    conditions = (
        ["clean"]
        + [
            f"{family}_L{level}"
            for family in SINGLE_FAMILIES
            for level in (2, 4)
        ]
        + [f"C{case}_L2" for case in range(1, 9)]
        + [
            "low_light_L1",
            "fog_L1",
            "gaussian_noise_L1",
            "resolution_drop_L1",
        ]
    )
    tasks = []
    for model, prefix in MODEL_FILES.items():
        for condition in conditions:
            path = args.detections / f"{prefix}_{condition}.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            tasks.append((model, condition, str(path), str(args.output_dir)))

    rows = []
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(evaluate_task, *task): task
            for task in tasks
        }
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(
                f"{index}/{len(tasks)} {row['model']} {row['condition']} "
                f"mAP50={row['mAP50']}",
                flush=True,
            )
    rows.sort(key=lambda row: (row["model"], row["condition"]))
    atomic_json(args.output_dir / "all_metrics.json", rows)
    with (args.output_dir / "all_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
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
                "vehicle3_mAP50",
                "vehicle3_mAP50_95",
                "vehicle4_mAP50",
                "vehicle4_mAP50_95",
                "detection_sha256",
                "detection_path",
                "ground_truth_sha256",
                "ground_truth_path",
                "elapsed_seconds",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"VISDRONE_REFERENCE_METRICS_COMPLETE files={len(rows)} "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
