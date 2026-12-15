#!/usr/bin/env python3
"""Evaluate COCO all/small/medium/large metrics for the 12x124 baseline.

COCO area ranges are interpreted in the same 640-pixel letterbox coordinate
space used by the existing pycocotools baseline. One COCOeval pass computes
all four area ranges, avoiding four independent detection-matching passes.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from utils.paths import (
    DETECTIONS_ROOT,
    V3_OUTPUT_ROOT,
)

from utils.detection_store import load_legacy_npz_detections  # noqa: E402


SIZE_RANGES = (
    ("all", 0.0**2, 1.0e10**2),
    ("small", 0.0**2, 32.0**2),
    ("medium", 32.0**2, 96.0**2),
    ("large", 96.0**2, 1.0e10**2),
)

_REFERENCE_IDS: list[str] | None = None
_REFERENCE_ID_SET: set[str] | None = None
_COCO_GT: COCO | None = None
_ID_MAP: dict[str, int] | None = None
_N_GT_REFERENCE = 0
_N_GT_SIZE: dict[str, int] = {}


def finite(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def build_coco_ground_truth(
    reference_path: Path,
    expected_images: int | None = 548,
) -> COCO:
    data = json.loads(reference_path.read_text(encoding="utf-8"))
    image_ids = [str(value) for value in data["image_ids"]]
    if (
        expected_images is not None
        and (
            len(image_ids) != expected_images
            or len(set(image_ids)) != expected_images
        )
    ):
        raise ValueError(
            f"Expected {expected_images} unique reference image IDs, got "
            f"{len(image_ids)}/{len(set(image_ids))}"
        )
    ground_truths = data["ground_truths"]
    if set(ground_truths) != set(image_ids):
        raise ValueError("Reference GT keys differ from image IDs")

    id_map = {image_id: index + 1 for index, image_id in enumerate(image_ids)}
    categories = [
        {"id": class_id + 1, "name": f"class_{class_id}"}
        for class_id in range(10)
    ]
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    annotation_id = 1
    for image_id in image_ids:
        rows = np.asarray(
            ground_truths[image_id]
            if ground_truths[image_id]
            else np.zeros((0, 5)),
            dtype=np.float64,
        )
        width = max(
            [1.0]
            + ([float(rows[:, 2].max())] if len(rows) else [])
        )
        height = max(
            [1.0]
            + ([float(rows[:, 3].max())] if len(rows) else [])
        )
        images.append(
            {
                "id": id_map[image_id],
                "file_name": f"{image_id}.jpg",
                "width": width,
                "height": height,
            }
        )
        for row in rows:
            x1, y1, x2, y2, class_id = row.tolist()
            box_width = max(0.0, x2 - x1)
            box_height = max(0.0, y2 - y1)
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": id_map[image_id],
                    "category_id": int(class_id) + 1,
                    "bbox": [x1, y1, box_width, box_height],
                    "area": box_width * box_height,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

    dataset = {
        "info": {},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = dataset
        coco.createIndex()
    return coco


def configure_reference(
    reference_path: Path,
    expected_images: int | None = 548,
) -> None:
    global _REFERENCE_IDS, _REFERENCE_ID_SET, _COCO_GT, _ID_MAP
    global _N_GT_REFERENCE, _N_GT_SIZE
    data = json.loads(reference_path.read_text(encoding="utf-8"))
    image_ids = [str(value) for value in data["image_ids"]]
    _COCO_GT = build_coco_ground_truth(reference_path, expected_images)
    _REFERENCE_IDS = image_ids
    _REFERENCE_ID_SET = set(image_ids)
    _ID_MAP = {
        image_id: index + 1 for index, image_id in enumerate(image_ids)
    }
    annotations = _COCO_GT.dataset["annotations"]
    _N_GT_REFERENCE = len(annotations)
    _N_GT_SIZE = {label: 0 for label, _, _ in SIZE_RANGES}
    for annotation in annotations:
        area = float(annotation["area"])
        for label, low, high in SIZE_RANGES:
            if area >= low and (
                area < high or (label == "large" and area <= high)
            ):
                _N_GT_SIZE[label] += 1


def init_worker(reference_path_text: str) -> None:
    configure_reference(Path(reference_path_text), expected_images=548)


def load_detection_only(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    if path.suffix == ".npz":
        image_ids, detections = load_legacy_npz_detections(str(path))
    elif path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        image_ids = [str(value) for value in data["image_ids"]]
        detections = {
            str(key): (
                np.asarray(value, dtype=np.float64)
                if value
                else np.zeros((0, 6), dtype=np.float64)
            )
            for key, value in data["detections"].items()
        }
    else:
        raise ValueError(f"Unsupported detection format: {path}")
    if image_ids != _REFERENCE_IDS:
        raise ValueError("Detection image ID order differs from reference GT")
    if set(detections) != _REFERENCE_ID_SET:
        raise ValueError("Detection keys differ from reference image IDs")
    for image_id, rows in detections.items():
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise ValueError(
                f"{image_id}: expected Nx6 detections, got {rows.shape}"
            )
        if len(rows) and not np.all(np.isfinite(rows)):
            raise ValueError(f"{image_id}: non-finite detection values")
    return image_ids, detections


def fast_evaluate_img(
    evaluator: COCOeval,
    img_id: int,
    category_id: int,
    area_range: list[float],
    max_det: int,
) -> dict[str, Any] | None:
    """Vectorized equivalent of COCOeval.evaluateImg for bbox, no crowd GT."""
    params = evaluator.params
    if params.useCats:
        gt = evaluator._gts[img_id, category_id]
        dt = evaluator._dts[img_id, category_id]
    else:
        gt = [
            value
            for current_category in params.catIds
            for value in evaluator._gts[img_id, current_category]
        ]
        dt = [
            value
            for current_category in params.catIds
            for value in evaluator._dts[img_id, current_category]
        ]
    if not gt and not dt:
        return None

    for annotation in gt:
        annotation["_ignore"] = int(
            annotation["ignore"]
            or annotation["area"] < area_range[0]
            or annotation["area"] > area_range[1]
        )

    gt_indices = np.argsort(
        [annotation["_ignore"] for annotation in gt],
        kind="mergesort",
    )
    gt = [gt[index] for index in gt_indices]
    dt_indices = np.argsort(
        [-annotation["score"] for annotation in dt],
        kind="mergesort",
    )
    dt = [dt[index] for index in dt_indices[:max_det]]

    iscrowd = np.asarray(
        [int(annotation["iscrowd"]) for annotation in gt],
        dtype=np.int64,
    )
    ious = evaluator.ious[img_id, category_id]
    if len(ious):
        ious = ious[:, gt_indices]

    n_thresholds = len(params.iouThrs)
    n_gt = len(gt)
    n_det = len(dt)
    gt_matches = np.zeros((n_thresholds, n_gt))
    dt_matches = np.zeros((n_thresholds, n_det))
    gt_ignore = np.asarray(
        [annotation["_ignore"] for annotation in gt],
        dtype=np.int64,
    )
    dt_ignore = np.zeros((n_thresholds, n_det))

    if len(ious):
        for threshold_index, threshold_value in enumerate(params.iouThrs):
            threshold = min(float(threshold_value), 1.0 - 1e-10)
            for detection_index, detection in enumerate(dt):
                candidates = np.flatnonzero(ious[detection_index] >= threshold)
                if not candidates.size:
                    continue
                candidates = candidates[
                    (gt_matches[threshold_index, candidates] == 0)
                    | (iscrowd[candidates] != 0)
                ]
                if not candidates.size:
                    continue
                regular = candidates[gt_ignore[candidates] == 0]
                ignored = candidates[gt_ignore[candidates] == 1]
                pool = regular if regular.size else ignored
                if not pool.size:
                    continue
                scores = ious[detection_index, pool]
                best_index = int(pool[int(np.argmax(scores))])
                dt_ignore[threshold_index, detection_index] = gt_ignore[
                    best_index
                ]
                dt_matches[threshold_index, detection_index] = gt[
                    best_index
                ]["id"]
                gt_matches[threshold_index, best_index] = detection["id"]

    outside_area = np.asarray(
        [
            detection["area"] < area_range[0]
            or detection["area"] > area_range[1]
            for detection in dt
        ],
        dtype=bool,
    ).reshape((1, n_det))
    dt_ignore = np.logical_or(
        dt_ignore,
        np.logical_and(
            dt_matches == 0,
            np.repeat(outside_area, n_thresholds, axis=0),
        ),
    )
    return {
        "image_id": img_id,
        "category_id": category_id,
        "aRng": area_range,
        "maxDet": max_det,
        "dtIds": [detection["id"] for detection in dt],
        "gtIds": [annotation["id"] for annotation in gt],
        "dtMatches": dt_matches,
        "gtMatches": gt_matches,
        "dtScores": [detection["score"] for detection in dt],
        "gtIgnore": gt_ignore,
        "dtIgnore": dt_ignore,
    }


def fast_coco_evaluate(evaluator: COCOeval) -> None:
    """Run COCOeval with vectorized per-image matching and one IoU pass."""
    params = evaluator.params
    params.imgIds = list(np.unique(params.imgIds))
    if params.useCats:
        params.catIds = list(np.unique(params.catIds))
    params.maxDets = sorted(params.maxDets)
    evaluator._prepare()
    categories = params.catIds if params.useCats else [-1]
    evaluator.ious = {
        (image_id, category_id): evaluator.computeIoU(
            image_id,
            category_id,
        )
        for image_id in params.imgIds
        for category_id in categories
    }
    maximum = params.maxDets[-1]
    evaluator.evalImgs = [
        fast_evaluate_img(
            evaluator,
            image_id,
            category_id,
            area_range,
            maximum,
        )
        for category_id in categories
        for area_range in params.areaRng
        for image_id in params.imgIds
    ]
    evaluator._paramsEval = copy.deepcopy(params)


def evaluate_size_ranges(
    image_ids: list[str],
    detections: dict[str, np.ndarray],
    *,
    use_fast: bool = True,
) -> dict[str, float | int | None]:
    assert _COCO_GT is not None
    assert _ID_MAP is not None
    results: list[dict[str, Any]] = []
    for image_id in image_ids:
        for row in detections[image_id]:
            x1, y1, x2, y2, score, class_id = row.tolist()
            results.append(
                {
                    "image_id": _ID_MAP[image_id],
                    "category_id": int(class_id) + 1,
                    "bbox": [
                        x1,
                        y1,
                        max(0.0, x2 - x1),
                        max(0.0, y2 - y1),
                    ],
                    "score": score,
                }
            )
    if not results:
        return {
            "mAP50": 0.0,
            "mAP50_95": 0.0,
            "mAP75": 0.0,
            "AP_small": 0.0,
            "AP_medium": 0.0,
            "AP_large": 0.0,
            "AP50_small": 0.0,
            "AP50_medium": 0.0,
            "AP50_large": 0.0,
            "AP75_small": 0.0,
            "AP75_medium": 0.0,
            "AP75_large": 0.0,
        }

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = _COCO_GT.loadRes(results)
        evaluator = COCOeval(_COCO_GT, coco_dt, iouType="bbox")
        evaluator.params.imgIds = sorted(_ID_MAP.values())
        evaluator.params.maxDets = [1, 10, 100, 300]
        evaluator.params.areaRng = [
            [low, high] for _, low, high in SIZE_RANGES
        ]
        evaluator.params.areaRngLbl = [label for label, _, _ in SIZE_RANGES]
        if use_fast:
            fast_coco_evaluate(evaluator)
        else:
            evaluator.evaluate()
        evaluator.accumulate()

    precision = evaluator.eval["precision"]

    def mean_precision(iou_slice: slice, area_index: int) -> float | None:
        values = precision[
            iou_slice,
            :,
            :,
            area_index,
            -1,
        ]
        values = values[values > -1]
        return finite(np.mean(values)) if values.size else None

    return {
        "mAP50": mean_precision(slice(0, 1), 0),
        "mAP50_95": mean_precision(slice(0, 10), 0),
        "mAP75": mean_precision(slice(5, 6), 0),
        "AP_small": mean_precision(slice(0, 10), 1),
        "AP_medium": mean_precision(slice(0, 10), 2),
        "AP_large": mean_precision(slice(0, 10), 3),
        "AP50_small": mean_precision(slice(0, 1), 1),
        "AP50_medium": mean_precision(slice(0, 1), 2),
        "AP50_large": mean_precision(slice(0, 1), 3),
        "AP75_small": mean_precision(slice(5, 6), 1),
        "AP75_medium": mean_precision(slice(5, 6), 2),
        "AP75_large": mean_precision(slice(5, 6), 3),
    }


def cache_path(cache_dir: Path, model: str, condition: str) -> Path:
    safe = condition.replace("/", "_")
    return cache_dir / f"{model}__{safe}.json"


def evaluate_task(
    source_row: dict[str, Any],
    cache_dir_text: str,
) -> dict[str, Any]:
    cache_dir = Path(cache_dir_text)
    model = str(source_row["model"])
    condition = str(source_row["condition"])
    detection_path = Path(str(source_row["detection_path"]))
    if not detection_path.is_file() or detection_path.stat().st_size <= 0:
        raise FileNotFoundError(detection_path)
    detection_sha = sha256_file(detection_path)
    source_sha = str(source_row.get("detection_sha256") or "")
    if source_sha and detection_sha != source_sha:
        raise ValueError(
            f"Detection SHA mismatch for {model}/{condition}: "
            f"{detection_sha} != {source_sha}"
        )

    output_path = cache_path(cache_dir, model, condition)
    if output_path.is_file():
        cached = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            cached.get("status") == "complete"
            and cached.get("detection_sha256") == detection_sha
        ):
            return cached

    started = time.time()
    image_ids, detections = load_detection_only(detection_path)
    if len(image_ids) != 548:
        raise ValueError(f"{model}/{condition}: n_images={len(image_ids)}")
    n_gt = _N_GT_REFERENCE
    if int(source_row["n_images"]) != len(image_ids):
        raise ValueError(f"{model}/{condition}: source n_images differs")
    if int(source_row["n_gt"]) != n_gt:
        raise ValueError(
            f"{model}/{condition}: source n_gt={source_row['n_gt']} "
            f"reference={n_gt}"
        )

    metrics = evaluate_size_ranges(image_ids, detections)
    source_map50 = float(source_row["mAP50"])
    source_map5095 = float(source_row["mAP50_95"])
    map50_error = abs(float(metrics["mAP50"]) - source_map50)
    map5095_error = abs(float(metrics["mAP50_95"]) - source_map5095)
    if map50_error > 1e-10 or map5095_error > 1e-10:
        raise ValueError(
            f"{model}/{condition}: source reconciliation failed "
            f"mAP50_err={map50_error} mAP50_95_err={map5095_error}"
        )

    result = {
        "status": "complete",
        "model": model,
        "condition": condition,
        "detection_path": str(detection_path),
        "detection_sha256": detection_sha,
        "n_images": len(image_ids),
        "n_gt": n_gt,
        "n_gt_small": _N_GT_SIZE["small"],
        "n_gt_medium": _N_GT_SIZE["medium"],
        "n_gt_large": _N_GT_SIZE["large"],
        "n_det": int(sum(len(rows) for rows in detections.values())),
        "max_det": 300,
        "area_range_coordinate_space": (
            "model_input_letterbox_pixels"
        ),
        "area_ranges": {
            label: [low, high]
            for label, low, high in SIZE_RANGES
        },
        "source_mAP50": source_map50,
        "source_mAP50_95": source_map5095,
        "mAP50_reconciliation_error": map50_error,
        "mAP50_95_reconciliation_error": map5095_error,
        **metrics,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "all124_12/all124_metrics_12.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "size_metrics_12"
        ),
    )
    parser.add_argument(
        "--reference-detection",
        type=Path,
        default=DETECTIONS_ROOT / "yolo11n_clean.json",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional deterministic prefix limit for smoke timing.",
    )
    parser.add_argument(
        "--smoke-per-format",
        type=int,
        default=0,
        help=(
            "Optional smoke mode selecting N JSON and N NPZ tasks "
            "without running the aggregate outputs."
        ),
    )
    args = parser.parse_args()

    source_rows = json.loads(args.metrics.read_text(encoding="utf-8"))
    if len(source_rows) != 1488:
        raise SystemExit(
            f"Expected 1488 source rows, got {len(source_rows)}"
        )
    keys = [(row["model"], row["condition"]) for row in source_rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("Duplicate model/condition keys")
    smoke_mode = bool(args.limit or args.smoke_per_format)
    if args.limit:
        source_rows = source_rows[: args.limit]
    elif args.smoke_per_format:
        selected: list[dict[str, Any]] = []
        for suffix in (".json", ".npz"):
            matched = [
                row
                for row in source_rows
                if Path(str(row["detection_path"])).suffix == suffix
            ]
            selected.extend(matched[: args.smoke_per_format])
        source_rows = selected

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(args.reference_detection),),
    ) as pool:
        futures = {
            pool.submit(evaluate_task, row, str(cache_dir)): row
            for row in source_rows
        }
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(
                f"{index}/{len(futures)} {row['model']} "
                f"{row['condition']} "
                f"APs={row['AP_small']} "
                f"APm={row['AP_medium']} "
                f"APl={row['AP_large']}",
                flush=True,
            )

    rows.sort(key=lambda row: (row["model"], row["condition"]))
    if smoke_mode:
        print(
            f"SIZE_SMOKE_COMPLETE rows={len(rows)} "
            f"elapsed_seconds={time.time() - started:.3f}"
        )
        return

    output_json = args.output_dir / "all_metrics.json"
    atomic_json(output_json, rows)
    output_csv = args.output_dir / "all_metrics.csv"
    fieldnames = [
        "status",
        "model",
        "condition",
        "n_images",
        "n_gt",
        "n_gt_small",
        "n_gt_medium",
        "n_gt_large",
        "n_det",
        "max_det",
        "mAP50",
        "mAP50_95",
        "mAP75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "AP50_small",
        "AP50_medium",
        "AP50_large",
        "AP75_small",
        "AP75_medium",
        "AP75_large",
        "source_mAP50",
        "source_mAP50_95",
        "mAP50_reconciliation_error",
        "mAP50_95_reconciliation_error",
        "detection_path",
        "detection_sha256",
        "elapsed_seconds",
    ]
    temporary_csv = output_csv.with_name(
        f".{output_csv.name}.{os.getpid()}.tmp"
    )
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_csv, output_csv)
    print(
        f"SIZE_METRICS_COMPLETE rows={len(rows)} "
        f"elapsed_seconds={time.time() - started:.3f}"
    )


if __name__ == "__main__":
    main()
