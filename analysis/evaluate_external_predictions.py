#!/usr/bin/env python3
"""Evaluate external COCO prediction files in parallel."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import gzip
import io
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

MODEL_NAMES = (
    "faster_rcnn_r50_fpn_seed42",
    "yolo11s_seed42",
    "yolo11n",
    "rtdetr_l",
)
EVALUATOR_VERSION = "external-coco-maxdets-v4-20261112"
_GT: COCO | None = None
_GT_PATH: str | None = None
_CATEGORY_NAMES: dict[int, str] = {}


def init_worker(gt_path: str) -> None:
    global _GT, _GT_PATH, _CATEGORY_NAMES
    with contextlib.redirect_stdout(io.StringIO()):
        _GT = COCO(gt_path)
    _GT_PATH = gt_path
    _CATEGORY_NAMES = {
        int(category["id"]): str(category["name"])
        for category in _GT.dataset["categories"]
    }


def sha256_file(path: Path, *, decompress: bool = False) -> str:
    digest = hashlib.sha256()
    opener = gzip.open if decompress else open
    with opener(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def summarize_at(evaluator: COCOeval, max_det_index: int) -> dict:
    precision = evaluator.eval["precision"]

    def valid_mean(values) -> float | None:
        values = values[values > -1]
        return finite(np.mean(values)) if values.size else None

    per_class = {}
    for category_index, category_id in enumerate(evaluator.params.catIds):
        per_class[str(category_id)] = {
            "name": _CATEGORY_NAMES[int(category_id)],
            "AP50": valid_mean(
                precision[0, :, category_index, 0, max_det_index]
            ),
        }
    return {
        "mAP50": valid_mean(precision[0, :, :, 0, max_det_index]),
        "mAP50_95": valid_mean(precision[:, :, :, 0, max_det_index]),
        "mAP75": valid_mean(precision[5, :, :, 0, max_det_index]),
        "per_class_AP50": per_class,
    }


def evaluate_all(predictions: list[dict]) -> dict[str, dict]:
    assert _GT is not None
    if not predictions:
        return {
            "max_det_100": {
                "mAP50": 0.0,
                "mAP50_95": 0.0,
                "mAP75": 0.0,
                "per_class_AP50": {},
            },
            "max_det_300": {
                "mAP50": 0.0,
                "mAP50_95": 0.0,
                "mAP75": 0.0,
                "per_class_AP50": {},
            },
        }
    with contextlib.redirect_stdout(io.StringIO()):
        # COCO's maxDets is applied separately to each image/category pair
        # inside COCOeval. Pre-truncating by image across all classes changes
        # the protocol and can discard valid class-specific detections.
        coco_dt = _GT.loadRes(predictions)
        evaluator = COCOeval(_GT, coco_dt, iouType="bbox")
        evaluator.params.imgIds = sorted(_GT.getImgIds())
        evaluator.params.catIds = sorted(_CATEGORY_NAMES)
        # Only the two endpoints are requested. COCO computes a maxDet
        # assignment independently for each value, so omitting the unused
        # 1/10 entries does not change the 100 or 300 result.
        evaluator.params.maxDets = [100, 300]
        evaluator.params.areaRng = [[0**2, 1e10**2]]
        evaluator.params.areaRngLbl = ["all"]
        evaluator.evaluate()
        evaluator.accumulate()
    return {
        "max_det_100": summarize_at(evaluator, 0),
        "max_det_300": summarize_at(evaluator, 1),
    }


def evaluate(max_det: int, predictions: list[dict]) -> dict:
    if max_det not in (100, 300):
        raise ValueError(f"Unsupported COCO maxDets setting: {max_det}")
    return evaluate_all(predictions)[f"max_det_{max_det}"]


def evaluate_file(path_text: str, output_dir_text: str) -> dict:
    path = Path(path_text)
    output_dir = Path(output_dir_text)
    logical_name = path.name[:-3] if path.name.endswith(".gz") else path.name
    logical_stem = Path(logical_name).stem
    matched_model = max(
        (
            model_name
            for model_name in MODEL_NAMES
            if logical_stem.startswith(f"{model_name}_")
        ),
        key=len,
        default=None,
    )
    if matched_model is None:
        raise ValueError(f"Unexpected prediction filename: {path.name}")
    model = matched_model
    condition = logical_stem[len(model) + 1 :]
    output_path = output_dir / f"{model}_{condition}.json"
    is_gzip = path.name.endswith(".gz")
    prediction_sha256 = sha256_file(path, decompress=is_gzip)
    if output_path.is_file():
        cached = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            cached.get("status") == "complete"
            and cached.get("evaluator_version") == EVALUATOR_VERSION
            and cached.get("prediction_sha256") == prediction_sha256
        ):
            # Compression can change the physical storage after the COCO
            # result was cached. Refresh provenance fields without rerunning
            # COCOeval; the decompressed prediction SHA is unchanged.
            cached["prediction_path"] = str(path)
            cached["prediction_storage"] = "gzip" if is_gzip else "plain"
            temporary = output_path.with_name(
                f".{output_path.name}.{os.getpid()}.tmp"
            )
            with temporary.open("w", encoding="utf-8") as handle:
                handle.write(json.dumps(cached, indent=2, ensure_ascii=False))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, output_path)
            return cached

    started = time.time()
    if is_gzip:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            predictions = json.load(handle)
    else:
        predictions = json.loads(path.read_text(encoding="utf-8"))
    result = {
        "status": "complete",
        "model": model,
        "condition": condition,
        "prediction_path": str(path),
        "prediction_sha256": prediction_sha256,
        "prediction_storage": "gzip" if is_gzip else "plain",
        "gt_path": _GT_PATH,
        "evaluator_version": EVALUATOR_VERSION,
        "n_predictions": len(predictions),
        **evaluate_all(predictions),
        "elapsed_seconds": time.time() - started,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    files = sorted(
        list(args.predictions.glob("*.json"))
        + list(args.predictions.glob("*.json.gz"))
    )
    if not files:
        raise SystemExit("No prediction files found")
    logical_stems = [
        Path(path.name[:-3]).stem
        if path.name.endswith(".json.gz")
        else path.stem
        for path in files
    ]
    if len(logical_stems) != len(set(logical_stems)):
        raise SystemExit("Both plain and gzip versions of a prediction exist")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.time()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(args.gt),),
    ) as pool:
        futures = {
            pool.submit(evaluate_file, str(path), str(args.output_dir)): path
            for path in files
        }
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(
                f"{index}/{len(files)} {futures[future].name} "
                f"mAP50={row['max_det_300']['mAP50']}",
                flush=True,
            )
    rows.sort(key=lambda row: (row["model"], row["condition"]))
    output_json = args.output_dir / "all_metrics.json"
    temporary_json = output_json.with_name(
        f".{output_json.name}.{os.getpid()}.tmp"
    )
    with temporary_json.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(rows, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_json, output_json)
    output_csv = args.output_dir / "all_metrics.csv"
    temporary_csv = output_csv.with_name(
        f".{output_csv.name}.{os.getpid()}.tmp"
    )
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model",
                "condition",
                "n_predictions",
                "prediction_sha256",
                "evaluator_version",
                "mAP50_300",
                "mAP50_95_300",
                "mAP50_100",
                "mAP50_95_100",
                "elapsed_seconds",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "model": row["model"],
                    "condition": row["condition"],
                    "n_predictions": row["n_predictions"],
                    "prediction_sha256": row["prediction_sha256"],
                    "evaluator_version": row["evaluator_version"],
                    "mAP50_300": row["max_det_300"]["mAP50"],
                    "mAP50_95_300": row["max_det_300"]["mAP50_95"],
                    "mAP50_100": row["max_det_100"]["mAP50"],
                    "mAP50_95_100": row["max_det_100"]["mAP50_95"],
                    "elapsed_seconds": row["elapsed_seconds"],
                }
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_csv, output_csv)
    print(
        f"EXTERNAL_METRICS_COMPLETE files={len(rows)} "
        f"elapsed={time.time() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
