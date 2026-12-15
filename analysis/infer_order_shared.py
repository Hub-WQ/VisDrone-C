#!/usr/bin/env python3
"""Inference for component-shared order pairs with a fixed evaluation protocol."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    GENERATED_ROOT,
    RUNS_ROOT,
    V3_OUTPUT_ROOT,
)

from reconcile_pycoco import evaluate_pycoco  # noqa: E402
from utils.detection_store import load_detections, save_detections  # noqa: E402

CLASS_NAMES = [
    "pedestrian",
    "person",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]
DEFAULT_ROOT = GENERATED_ROOT / "VisDrone-C-OrderShared-v1"
DEFAULT_OUTPUT = V3_OUTPUT_ROOT / "order_detections"
MODEL_SPECS = {
    "yolo11n": {
        "backend": "ultralytics",
        "arch": "yolo",
        "weights": (
            f"{RUNS_ROOT}/"
            "yolo11n_seed42/weights/best.pt"
        ),
        "batch": 16,
    },
    "yolo11s_seed42": {
        "backend": "ultralytics",
        "arch": "yolo",
        "weights": (
            f"{RUNS_ROOT}/"
            "yolo11s_seed42/weights/best.pt"
        ),
        "batch": 16,
    },
    "yolo11s_seed123": {
        "backend": "ultralytics",
        "arch": "yolo",
        "weights": (
            f"{RUNS_ROOT}/"
            "yolo11s_seed123/weights/best.pt"
        ),
        "batch": 16,
    },
    "yolo11s_seed456": {
        "backend": "ultralytics",
        "arch": "yolo",
        "weights": (
            f"{RUNS_ROOT}/"
            "yolo11s_seed456/weights/best.pt"
        ),
        "batch": 16,
    },
    "yolo11n_seed123": {
        "backend": "ultralytics",
        "arch": "yolo",
        "weights": (
            f"{RUNS_ROOT}/"
            "yolo11n_seed123/weights/best.pt"
        ),
        "batch": 16,
    },
    "yolo11n_seed456": {
        "backend": "ultralytics",
        "arch": "yolo",
        "weights": (
            f"{RUNS_ROOT}/"
            "yolo11n_seed456/weights/best.pt"
        ),
        "batch": 16,
    },
    "rtdetr_l": {
        "backend": "ultralytics",
        "arch": "rtdetr",
        "weights": (
            f"{RUNS_ROOT}/"
            "rtdetr_l_seed42/weights/best.pt"
        ),
        "batch": 8,
    },
    "rtdetr_l_seed123": {
        "backend": "ultralytics",
        "arch": "rtdetr",
        "weights": (
            f"{RUNS_ROOT}/"
            "rtdetr_l_seed123/weights/best.pt"
        ),
        "batch": 8,
    },
    "rtdetr_l_seed456": {
        "backend": "ultralytics",
        "arch": "rtdetr",
        "weights": (
            f"{RUNS_ROOT}/"
            "rtdetr_l_seed456/weights/best.pt"
        ),
        "batch": 8,
    },
    "faster_rcnn_r50_fpn_seed42": {
        "backend": "mmdet",
        "weights": (
            f"{RUNS_ROOT}/faster_rcnn_r50_fpn_seed42_v2/"
            "best_coco_bbox_mAP_epoch_63.pth"
        ),
        "config": str(PROJECT / "frcnn" / "faster_rcnn_r50_fpn_visdrone.py"),
        "batch": 8,
    },
    "faster_rcnn_r50_fpn_seed123": {
        "backend": "mmdet",
        "weights": (
            f"{RUNS_ROOT}/faster_rcnn_r50_fpn_seed123/"
            "best_coco_bbox_mAP_epoch_76.pth"
        ),
        "config": str(PROJECT / "frcnn" / "faster_rcnn_r50_fpn_visdrone.py"),
        "batch": 8,
    },
    "faster_rcnn_r50_fpn_seed456": {
        "backend": "mmdet",
        "weights": (
            f"{RUNS_ROOT}/faster_rcnn_r50_fpn_seed456/"
            "best_coco_bbox_mAP_epoch_77.pth"
        ),
        "config": str(PROJECT / "frcnn" / "faster_rcnn_r50_fpn_visdrone.py"),
        "batch": 8,
    },
}


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_gt_yolo(path: Path, width: int, height: int) -> np.ndarray:
    rows: list[list[float]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            class_id = int(parts[0])
            cx, cy, box_width, box_height = map(float, parts[1:5])
            rows.append(
                [
                    (cx - box_width / 2) * width,
                    (cy - box_height / 2) * height,
                    (cx + box_width / 2) * width,
                    (cy + box_height / 2) * height,
                    class_id,
                ]
            )
    return np.asarray(rows, dtype=float) if rows else np.zeros((0, 5))


def load_ground_truths(
    images: list[Path],
    labels: Path,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, tuple[int, int]]]:
    image_ids: list[str] = []
    ground_truths: dict[str, np.ndarray] = {}
    shapes: dict[str, tuple[int, int]] = {}
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unreadable image: {path}")
        height, width = image.shape[:2]
        image_id = path.stem
        image_ids.append(image_id)
        shapes[image_id] = (width, height)
        ground_truths[image_id] = load_gt_yolo(
            labels / f"{image_id}.txt",
            width,
            height,
        )
    return image_ids, ground_truths, shapes


def validate_detections(
    detections: dict[str, list[list[float]]],
    shapes: dict[str, tuple[int, int]],
) -> None:
    if set(detections) != set(shapes):
        raise RuntimeError("Detection image IDs do not match source image IDs")
    for image_id, rows in detections.items():
        width, height = shapes[image_id]
        if len(rows) > 300:
            raise RuntimeError(f"More than 300 detections for {image_id}: {len(rows)}")
        cleaned_rows: list[list[float]] = []
        for row in rows:
            x1, y1, x2, y2, score, class_id = row
            if not (0 <= int(class_id) < len(CLASS_NAMES)):
                raise RuntimeError(f"Invalid class in {image_id}: {class_id}")
            if not (0.0 <= float(score) <= 1.0 + 1e-6):
                raise RuntimeError(f"Invalid score in {image_id}: {score}")
            if not all(np.isfinite([x1, y1, x2, y2, score])):
                raise RuntimeError(f"Non-finite box in {image_id}: {row}")
            clipped_x1 = min(max(float(x1), 0.0), float(width))
            clipped_y1 = min(max(float(y1), 0.0), float(height))
            clipped_x2 = min(max(float(x2), 0.0), float(width))
            clipped_y2 = min(max(float(y2), 0.0), float(height))
            if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
                continue
            cleaned_rows.append(
                [
                    clipped_x1,
                    clipped_y1,
                    clipped_x2,
                    clipped_y2,
                    float(score),
                    int(class_id),
                ]
            )
        detections[image_id] = cleaned_rows


def load_val_predictions(
    prediction_dir: Path,
    images: list[Path],
    shapes: dict[str, tuple[int, int]],
) -> dict[str, list[list[float]]]:
    detections: dict[str, list[list[float]]] = {}
    for path in images:
        image_id = path.stem
        width, height = shapes[image_id]
        rows: list[list[float]] = []
        prediction_path = prediction_dir / f"{image_id}.txt"
        if prediction_path.exists():
            for line in prediction_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 6:
                    continue
                class_id = int(parts[0])
                cx, cy, box_width, box_height, confidence = map(
                    float,
                    parts[1:6],
                )
                rows.append(
                    [
                        (cx - box_width / 2) * width,
                        (cy - box_height / 2) * height,
                        (cx + box_width / 2) * width,
                        (cy + box_height / 2) * height,
                        confidence,
                        class_id,
                    ]
                )
        detections[image_id] = rows
    return detections


def load_model(spec: dict[str, Any]):
    if spec["backend"] == "ultralytics":
        from ultralytics import RTDETR, YOLO

        model_class = RTDETR if spec["arch"] == "rtdetr" else YOLO
        return model_class(spec["weights"])

    from mmdet.apis import init_detector

    model = init_detector(spec["config"], spec["weights"], device="cuda:0")
    model.eval()
    if tuple(model.cfg.classes) != tuple(CLASS_NAMES):
        raise RuntimeError("MMDetection class order does not match VisDrone")
    return model


def run_ultralytics(
    spec: dict[str, Any],
    model: Any,
    images: list[Path],
    batch: int,
) -> dict[str, list[list[float]]]:
    condition = images[0].parent.parent.name
    run_name = f"{Path(spec['weights']).parent.parent.name}_{condition}"
    val_project = V3_OUTPUT_ROOT / "val_labels"
    val_project.mkdir(parents=True, exist_ok=True)
    val_output = val_project / run_name
    if val_output.exists():
        shutil.rmtree(val_output)
    empty_labels = val_project / "empty_dataset_labels"
    empty_labels.mkdir(parents=True, exist_ok=True)
    for image in images:
        (empty_labels / f"{image.stem}.txt").touch(exist_ok=True)
    # Keep each model/condition staging tree isolated. Independent workers for
    # different model families can then run concurrently without symlink or
    # labels.cache races while reading the same immutable rendered images.
    staging_name = run_name
    staging_condition = val_project / "dataset_staging" / staging_name
    staging_images = staging_condition / "images"
    staging_images.mkdir(parents=True, exist_ok=True)
    if len(list(staging_images.glob("*.jpg"))) != len(images):
        for path in staging_images.glob("*.jpg"):
            path.unlink()
        for image in images:
            os.symlink(str(image), str(staging_images / image.name))
    staging_labels = staging_condition / "labels"
    if not staging_labels.exists():
        os.symlink(
            str(empty_labels),
            str(staging_labels),
            target_is_directory=True,
        )
    data_yaml = val_project / f"{run_name}.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(val_project),
                "train": f"dataset_staging/{staging_name}/images",
                "val": f"dataset_staging/{staging_name}/images",
                "nc": len(CLASS_NAMES),
                "names": CLASS_NAMES,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    started = time.time()
    captured: dict[str, list[dict[str, Any]]] = {}

    def capture(validator: Any) -> None:
        captured["rows"] = list(validator.jdict)
        validator.args.save_json = False

    callbacks = model.callbacks["on_val_end"]
    callbacks.append(capture)
    validator = None
    try:
        # Instantiate the validator explicitly so its InfiniteDataLoader can be
        # shut down after every condition. Model.val() otherwise hides the
        # validator and leaves multiprocessing workers alive across calls.
        val_kwargs = {
            "data": str(data_yaml),
            "imgsz": 640,
            "batch": batch,
            "split": "val",
            "conf": 0.001,
            "iou": 0.7,
            "max_det": 300,
            "half": True,
            "device": 0,
            "verbose": False,
            "plots": False,
            "workers": 2,
            "save_txt": False,
            "save_json": True,
            "project": str(val_project),
            "name": run_name,
            "exist_ok": True,
            "mode": "val",
        }
        validator_args = {
            **model.overrides,
            "rect": True,
            **val_kwargs,
        }
        validator = model._smart_load("validator")(
            args=validator_args,
            _callbacks=model.callbacks,
        )
        validator(model=model.model)
        model.metrics = validator.metrics
    finally:
        callbacks.remove(capture)
        data_yaml.unlink(missing_ok=True)
        if val_output.exists():
            shutil.rmtree(val_output)
        if validator is not None:
            dataloader = getattr(validator, "dataloader", None)
            iterator = getattr(dataloader, "iterator", None)
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown):
                shutdown()
            if dataloader is not None:
                dataloader.iterator = None
            validator.dataloader = None
            del iterator, dataloader, validator
    gc.collect()

    rows = captured.get("rows")
    if rows is None:
        raise RuntimeError("model.val did not capture predictions")
    detections: dict[str, list[list[float]]] = {
        path.stem: [] for path in images
    }
    for row in rows:
        image_id = str(row["image_id"])
        if image_id not in detections:
            raise RuntimeError(f"Unknown image in captured predictions: {image_id}")
        x, y, width, height = map(float, row["bbox"])
        detections[image_id].append(
            [
                x,
                y,
                x + width,
                y + height,
                float(row["score"]),
                int(row["category_id"]),
            ]
        )
    print(
        f"model.val condition={condition} elapsed={time.time() - started:.0f}s",
        flush=True,
    )
    return detections


def build_mmdet_pipeline():
    from mmcv.transforms import Compose

    return Compose(
        [
            dict(type="LoadImageFromFile"),
            dict(type="Resize", scale=(640, 640), keep_ratio=True),
            dict(type="PackDetInputs"),
        ]
    )


def run_mmdet(
    spec: dict[str, Any],
    model: Any,
    images: list[Path],
    batch: int,
) -> dict[str, list[list[float]]]:
    import torch

    pipeline = build_mmdet_pipeline()
    detections: dict[str, list[list[float]]] = {}
    buffer_inputs = []
    buffer_samples = []
    buffer_ids: list[str] = []
    started = time.time()
    for index, path in enumerate(images, 1):
        data = pipeline({"img_path": str(path), "img_id": path.stem})
        buffer_inputs.append(data["inputs"])
        buffer_samples.append(data["data_samples"])
        buffer_ids.append(path.stem)
        if len(buffer_inputs) >= batch or index == len(images):
            with torch.no_grad():
                outputs = model.test_step(
                    {"inputs": buffer_inputs, "data_samples": buffer_samples}
                )
            for image_id, output in zip(buffer_ids, outputs):
                instances = output.pred_instances
                if len(instances):
                    boxes = instances.bboxes.detach().cpu().numpy().astype(float)
                    scores = instances.scores.detach().cpu().numpy().astype(float)
                    classes = instances.labels.detach().cpu().numpy().astype(int)
                    rows = [
                        [
                            float(box[0]),
                            float(box[1]),
                            float(box[2]),
                            float(box[3]),
                            float(score),
                            int(class_id),
                        ]
                        for box, score, class_id in zip(boxes, scores, classes)
                    ]
                else:
                    rows = []
                detections[image_id] = rows
            buffer_inputs = []
            buffer_samples = []
            buffer_ids = []
            if index % 100 == 0 or index == len(images):
                print(
                    f"infer {index}/{len(images)} elapsed={time.time() - started:.0f}s",
                    flush=True,
                )
    return detections


def result_path(output: Path, model_name: str) -> Path:
    return output / f"{model_name}_results.json"


def save_result(
    output: Path,
    model_name: str,
    condition: str,
    metrics: dict[str, Any],
) -> None:
    path = result_path(output, model_name)
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current[condition] = metrics
    atomic_json(path, current)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", default="all")
    parser.add_argument("--conditions", default="all")
    parser.add_argument("--exclude-conditions", default="")
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--source-image-count", type=int, default=548)
    args = parser.parse_args()

    manifest_path = args.root / "component_shared_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["status"] != "complete":
            raise SystemExit("Component-shared manifest is not complete")
    else:
        # Parameter-audit roots have their own completed manifests. Fall back
        # to an explicit image count and still require every condition to match.
        manifest = {
            "status": "implicit",
            "source_image_count": args.source_image_count,
        }
    if int(manifest["source_image_count"]) < 1:
        raise SystemExit("--source-image-count must be positive")

    model_names = (
        list(MODEL_SPECS)
        if args.models == "all"
        else [item.strip() for item in args.models.split(",") if item.strip()]
    )
    unknown_models = [name for name in model_names if name not in MODEL_SPECS]
    if unknown_models:
        raise SystemExit(f"Unknown models: {unknown_models}")

    available = sorted(
        [
            path.name
            for path in args.root.iterdir()
            if path.is_dir()
            and (path / "images").is_dir()
        ]
    )
    condition_names = (
        available
        if args.conditions == "all"
        else [item.strip() for item in args.conditions.split(",") if item.strip()]
    )
    excluded_conditions = {
        item.strip()
        for item in args.exclude_conditions.split(",")
        if item.strip()
    }
    condition_names = [
        condition
        for condition in condition_names
        if condition not in excluded_conditions
    ]
    if not condition_names:
        raise SystemExit("No conditions remain after filtering")
    unknown_conditions = [name for name in condition_names if name not in available]
    if unknown_conditions:
        raise SystemExit(f"Unknown or incomplete conditions: {unknown_conditions}")

    args.output.mkdir(parents=True, exist_ok=True)
    tmp = args.output / "tmp"
    labels_cache = args.output / "val_labels"
    tmp.mkdir(exist_ok=True)
    labels_cache.mkdir(exist_ok=True)

    total = len(model_names) * len(condition_names)
    completed = 0
    overall_started = time.time()
    condition_cache: dict[
        str,
        tuple[
            list[Path],
            list[str],
            dict[str, np.ndarray],
            dict[str, tuple[int, int]],
        ],
    ] = {}
    for model_name in model_names:
        spec = MODEL_SPECS[model_name]
        half_precision = spec["backend"] == "ultralytics"
        if not Path(spec["weights"]).is_file():
            raise FileNotFoundError(spec["weights"])
        model_instance = load_model(spec)
        for condition in condition_names:
            completed += 1
            condition_dir = args.root / condition
            detection_path = args.output / f"{model_name}_{condition}.json"
            result_file = result_path(args.output, model_name)
            previous = (
                json.loads(result_file.read_text(encoding="utf-8"))
                if result_file.exists()
                else {}
            )
            if detection_path.is_file():
                if args.skip_metrics:
                    print(
                        f"SKIP {completed}/{total} {model_name} {condition}",
                        flush=True,
                    )
                    continue
                if (
                    condition in previous
                    and previous[condition].get("mAP50") is not None
                ):
                    print(
                        f"SKIP {completed}/{total} {model_name} {condition}",
                        flush=True,
                    )
                    continue

            if condition not in condition_cache:
                images = sorted((condition_dir / "images").glob("*.jpg"))
                if len(images) != manifest["source_image_count"]:
                    raise RuntimeError(
                        f"{condition}: expected "
                        f"{manifest['source_image_count']} images, "
                        f"found {len(images)}"
                    )
                image_ids, ground_truths, gt_shapes = load_ground_truths(
                    images,
                    condition_dir / "labels",
                )
                condition_cache[condition] = (
                    images,
                    image_ids,
                    ground_truths,
                    gt_shapes,
                )
            images, image_ids, ground_truths, gt_shapes = condition_cache[condition]

            condition_started = time.time()
            if detection_path.is_file():
                saved_ids, saved_detections, saved_gts = load_detections(
                    str(detection_path)
                )
                if saved_ids != image_ids:
                    raise RuntimeError(
                        f"Saved detections have a different image order: "
                        f"{detection_path}"
                    )
                metrics = evaluate_pycoco(
                    image_ids,
                    saved_detections,
                    saved_gts,
                    max_det=300,
                )
                metrics["n_gt"] = int(
                    sum(len(saved_gts[image_id]) for image_id in image_ids)
                )
                metrics["n_det"] = int(
                    sum(len(saved_detections[image_id]) for image_id in image_ids)
                )
                metrics["elapsed_seconds"] = time.time() - condition_started
                metrics["detections_path"] = str(detection_path)
                metrics["protocol"] = {
                    "imgsz": 640,
                    "confidence": 0.001,
                    "nms_iou": 0.7,
                    "max_det": 300,
                    "batch": spec["batch"],
                    "half": half_precision,
                    "weights": spec["weights"],
                    "metrics_source": "existing_detections",
                }
                save_result(args.output, model_name, condition, metrics)
                print(
                    f"METRICS_DONE {completed}/{total} {model_name} {condition} "
                    f"mAP50={metrics.get('mAP50')}",
                    flush=True,
                )
                continue

            if spec["backend"] == "ultralytics":
                detections = run_ultralytics(
                    spec,
                    model_instance,
                    images,
                    spec["batch"],
                )
                shapes = gt_shapes
            else:
                detections = run_mmdet(
                    spec,
                    model_instance,
                    images,
                    spec["batch"],
                )
                shapes = gt_shapes
            if shapes != gt_shapes:
                raise RuntimeError(f"Shape mismatch for {model_name} {condition}")
            validate_detections(detections, shapes)
            ordered_detections = {image_id: detections[image_id] for image_id in image_ids}
            save_detections(
                str(detection_path),
                image_ids,
                ordered_detections,
                {image_id: ground_truths[image_id].tolist() for image_id in image_ids},
            )

            if args.skip_metrics:
                metrics = {
                    "status": "detections_saved",
                    "n_images": len(image_ids),
                    "n_gt": int(sum(len(ground_truths[i]) for i in image_ids)),
                    "n_det": int(sum(len(ordered_detections[i]) for i in image_ids)),
                    "elapsed_seconds": time.time() - condition_started,
                }
            else:
                metrics = evaluate_pycoco(
                    image_ids,
                    ordered_detections,
                    ground_truths,
                    max_det=300,
                )
                metrics["n_gt"] = int(sum(len(ground_truths[i]) for i in image_ids))
                metrics["n_det"] = int(sum(len(ordered_detections[i]) for i in image_ids))
                metrics["elapsed_seconds"] = time.time() - condition_started
            metrics["detections_path"] = str(detection_path)
            metrics["protocol"] = {
                "imgsz": 640,
                "confidence": 0.001,
                "nms_iou": 0.7,
                "max_det": 300,
                "batch": spec["batch"],
                "half": half_precision,
                "weights": spec["weights"],
            }
            save_result(args.output, model_name, condition, metrics)
            print(
                f"DONE {completed}/{total} {model_name} {condition} "
                f"mAP50={metrics.get('mAP50')} "
                f"elapsed={time.time() - condition_started:.0f}s",
                flush=True,
            )
        del model_instance
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass

    print(
        f"ORDER_INFERENCE_COMPLETE models={len(model_names)} "
        f"conditions={len(condition_names)} elapsed={time.time() - overall_started:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
