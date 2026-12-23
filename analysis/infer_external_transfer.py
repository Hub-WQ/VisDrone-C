#!/usr/bin/env python3
"""Stream Transfer-Core 50 degradations to fixed detectors on external data."""

from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import hashlib
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

PROJECT = Path("/root/antiuav_robustness")
sys.path.insert(0, str(PROJECT))

from utils.corruptions import apply_single_corruption, load_config  # noqa: E402

CONDITIONS_CSV = Path(
    "/root/autodl-tmp/antiuav_outputs/v3_order_shared/freeze/"
    "Transfer-Core50.csv"
)
EXTERNAL_ROOT = Path(
    "/root/autodl-tmp/antiuav_outputs/v3_order_shared/external"
)
OUTPUT_ROOT = Path(
    "/root/autodl-tmp/antiuav_outputs/v3_order_shared/external_predictions"
)
MODEL_SPECS = {
    "yolo11n": {
        "backend": "ultralytics",
        "arch": "yolo",
        "weights": (
            "/root/autodl-tmp/antiuav_outputs/runs/"
            "yolo11n_seed42/weights/best.pt"
        ),
        "batch": 16,
    },
    "yolo11s_seed42": {
        "backend": "ultralytics",
        "arch": "yolo",
        "weights": (
            "/root/autodl-tmp/antiuav_outputs/runs/"
            "yolo11s_seed42/weights/best.pt"
        ),
        "batch": 16,
    },
    "rtdetr_l": {
        "backend": "ultralytics",
        "arch": "rtdetr",
        "weights": (
            "/root/autodl-tmp/antiuav_outputs/runs/"
            "rtdetr_l_seed42/weights/best.pt"
        ),
        "batch": 8,
    },
    "faster_rcnn_r50_fpn_seed42": {
        "backend": "mmdet",
        "weights": (
            "/root/autodl-tmp/runs/faster_rcnn_r50_fpn_seed42_v2/"
            "best_coco_bbox_mAP_epoch_63.pth"
        ),
        "config": str(PROJECT / "frcnn" / "faster_rcnn_r50_fpn_visdrone.py"),
        "batch": 8,
    },
}
SEED_BASE = 42


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def prediction_exists(prediction_dir: Path, model_name: str, name: str) -> bool:
    plain = prediction_dir / f"{model_name}_{name}.json"
    compressed = prediction_dir / f"{model_name}_{name}.json.gz"
    if plain.is_file() and compressed.is_file():
        raise RuntimeError(f"Both plain and gzip predictions exist: {plain}")
    return plain.is_file() or compressed.is_file()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_for_component(component: str, level: int, image_index: int) -> int:
    name = f"{component}_L{level}"
    base = SEED_BASE + (zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF) % 100000
    return base + image_index


def parse_conditions(
    path: Path,
    expected_count: int | None = None,
) -> list[dict[str, Any]]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if expected_count is not None and len(rows) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} conditions, found {len(rows)}"
        )
    if not rows:
        raise RuntimeError(f"No conditions found in {path}")
    conditions: list[dict[str, Any]] = []
    names = set()
    for row in rows:
        name = row["condition"].strip()
        if name in names:
            raise RuntimeError(f"Duplicate condition: {name}")
        names.add(name)
        components = [
            item.strip()
            for item in row["components"].split("+")
            if item.strip()
        ]
        order_text = row["application_order"].strip()
        order = (
            [item.strip() for item in order_text.split(">") if item.strip()]
            if order_text
            else list(components)
        )
        if name == "clean":
            order = []
        if name != "clean" and sorted(order) != sorted(components):
            raise RuntimeError(f"Order/components mismatch for {name}")
        conditions.append(
            {
                "condition": name,
                "role": row["role"].strip(),
                "components": components,
                "component_severity": int(row["component_severity"]),
                "order": order,
            }
        )
    return conditions


def load_dataset(
    dataset: str,
    dataset_root: Path,
    limit: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = dataset_root / dataset / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["records"]
    if limit:
        records = records[:limit]
    loaded = []
    for record in records:
        path = Path(record["image_path"])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {path}")
        x1, y1, x2, y2 = map(int, record["crop_box"])
        if [x1, y1, x2, y2] != [0, 0, image.shape[1], image.shape[0]]:
            image = image[y1:y2, x1:x2].copy()
        if image.shape[1] != record["width"] or image.shape[0] != record["height"]:
            raise RuntimeError(
                f"Shape mismatch for {record['stem']}: "
                f"{image.shape[1]}x{image.shape[0]} vs manifest"
            )
        loaded.append({**record, "image": image})
    return manifest, loaded


def staging_stem(record: dict[str, Any]) -> str:
    # Ultralytics casts purely numeric filename stems to int in jdict.
    # A non-numeric prefix preserves zero-padded external IDs exactly.
    return f"img_{record['stem']}"


def render_condition(
    images: list[dict[str, Any]],
    condition: dict[str, Any],
    config: dict[str, Any],
) -> list[np.ndarray]:
    outputs: list[np.ndarray] = []
    for index, record in enumerate(images):
        result = record["image"].copy()
        for component in condition["order"]:
            seed = seed_for_component(
                component,
                condition["component_severity"],
                index,
            )
            result = apply_single_corruption(
                result,
                component,
                condition["component_severity"],
                config,
                seed=seed,
            )
        outputs.append(result)
    return outputs


def clip_detection_rows(
    rows: list[list[float]],
    width: int,
    height: int,
) -> list[list[float]]:
    clipped = []
    for x1, y1, x2, y2, score, class_id in rows:
        if not all(np.isfinite([x1, y1, x2, y2, score])):
            continue
        cx1 = min(max(float(x1), 0.0), float(width))
        cy1 = min(max(float(y1), 0.0), float(height))
        cx2 = min(max(float(x2), 0.0), float(width))
        cy2 = min(max(float(y2), 0.0), float(height))
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        clipped.append([cx1, cy1, cx2, cy2, float(score), int(class_id)])
    return clipped


def prepare_staging(
    condition_root: Path,
    arrays: list[np.ndarray],
    records: list[dict[str, Any]],
    empty_labels: Path,
) -> Path:
    image_dir = condition_root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_link = condition_root / "labels"
    if label_link.is_symlink():
        if label_link.resolve() != empty_labels.resolve():
            raise RuntimeError(f"Unexpected label symlink: {label_link}")
    elif label_link.exists():
        raise RuntimeError(f"Label path is not a symlink: {label_link}")
    else:
        os.symlink(str(empty_labels), str(label_link), target_is_directory=True)

    expected_names = {
        f"{staging_stem(record)}.jpg"
        for record in records
    }
    existing = list(image_dir.glob("*.jpg"))
    existing_names = {path.name for path in existing}
    if existing_names != expected_names:
        for path in existing:
            path.unlink()
        for array, record in zip(arrays, records):
            output_path = image_dir / f"{staging_stem(record)}.jpg"
            if not cv2.imwrite(
                str(output_path),
                array,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            ):
                raise RuntimeError(f"Failed to write staged image: {output_path}")
    return image_dir


def load_val_predictions(
    prediction_dir: Path,
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    predictions = []
    for record in records:
        width = int(record["width"])
        height = int(record["height"])
        rows = []
        path = prediction_dir / f"{staging_stem(record)}.txt"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 6:
                    continue
                class_id = int(parts[0])
                cx, cy, box_width, box_height, confidence = map(
                    float, parts[1:6]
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
        rows = clip_detection_rows(rows, width, height)
        predictions.extend(coco_rows(record["image_id"], rows))
    return predictions


def predict_ultralytics_val(
    model: Any,
    image_dir: Path,
    records: list[dict[str, Any]],
    batch: int,
    allowed_classes: set[int],
    run_name: str,
    staging_root: Path,
) -> list[dict[str, Any]]:
    captured: dict[str, list[dict[str, Any]]] = {}

    def capture(validator: Any) -> None:
        captured["rows"] = list(validator.jdict)
        # The project supplies its own COCO GT, so prevent Ultralytics from
        # trying to resolve a dataset anno_json after the predictions exist.
        validator.args.save_json = False

    callbacks = model.callbacks["on_val_end"]
    callbacks.append(capture)
    data_yaml = staging_root / f"{run_name}.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(staging_root),
                "train": f"{image_dir.parent.name}/images",
                "val": f"{image_dir.parent.name}/images",
                "nc": 10,
                "names": [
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
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    run_project = staging_root / "val_runs"
    run_project.mkdir(parents=True, exist_ok=True)
    run_output = run_project / run_name
    if run_output.exists():
        shutil.rmtree(run_output)
    validator = None
    try:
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
            "save_conf": True,
            "save_json": True,
            "project": str(run_project),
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
        if run_output.exists():
            shutil.rmtree(run_output)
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
        raise RuntimeError("model.val callback did not capture predictions")
    id_map = {
        staging_stem(record): int(record["image_id"])
        for record in records
    }
    predictions = []
    for row in rows:
        stem = str(row["image_id"])
        if stem not in id_map:
            raise RuntimeError(f"Unknown prediction image_id: {stem}")
        class_id = int(row["category_id"])
        if class_id not in allowed_classes:
            continue
        predictions.append(
            {
                **row,
                "image_id": id_map[stem],
                "category_id": class_id + 1,
            }
        )
    return predictions


def build_mmdet_pipeline():
    from mmcv.transforms import Compose
    from mmdet.datasets.transforms import (
        LoadImageFromNDArray,
        PackDetInputs,
        Resize,
    )

    return Compose(
        [
            LoadImageFromNDArray(color_type="color"),
            Resize(scale=(640, 640), keep_ratio=True),
            PackDetInputs(),
        ]
    )


def predict_mmdet(
    model: Any,
    arrays: list[np.ndarray],
    records: list[dict[str, Any]],
    batch: int,
    allowed_classes: set[int],
) -> list[dict[str, Any]]:
    pipeline = build_mmdet_pipeline()
    predictions = []
    buffer_inputs = []
    buffer_samples = []
    buffer_records: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal predictions, buffer_inputs, buffer_samples, buffer_records
        if not buffer_inputs:
            return
        with torch.no_grad():
            outputs = model.test_step(
                {"inputs": buffer_inputs, "data_samples": buffer_samples}
            )
        if len(outputs) != len(buffer_records):
            raise RuntimeError("mmdet output count mismatch")
        for record, output in zip(buffer_records, outputs):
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
                    if int(class_id) in allowed_classes
                ]
            else:
                rows = []
            rows = clip_detection_rows(rows, record["width"], record["height"])
            predictions.extend(coco_rows(record["image_id"], rows))
        buffer_inputs = []
        buffer_samples = []
        buffer_records = []

    for array, record in zip(arrays, records):
        data = pipeline(
            {
                "img": array,
                "img_id": record["image_id"],
            }
        )
        buffer_inputs.append(data["inputs"])
        buffer_samples.append(data["data_samples"])
        buffer_records.append(record)
        if len(buffer_inputs) >= batch:
            flush()
    flush()
    return predictions


def coco_rows(image_id: int, rows: list[list[float]]) -> list[dict[str, Any]]:
    return [
        {
            "image_id": int(image_id),
            "category_id": int(class_id) + 1,
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "score": float(score),
        }
        for x1, y1, x2, y2, score, class_id in rows
    ]


def load_models(model_names: list[str]) -> dict[str, dict[str, Any]]:
    from mmdet.apis import init_detector
    from ultralytics import RTDETR, YOLO

    models = {}
    for model_name in model_names:
        spec = MODEL_SPECS[model_name]
        if spec["backend"] == "ultralytics":
            model_class = RTDETR if spec["arch"] == "rtdetr" else YOLO
            model = model_class(spec["weights"])
        else:
            model = init_detector(spec["config"], spec["weights"], device="cuda:0")
            model.eval()
        models[model_name] = {**spec, "model": model}
    return models


def condition_metadata(
    name: str,
    dataset: str,
    condition: dict[str, Any],
    arrays: list[np.ndarray],
) -> dict[str, Any]:
    brightness = np.asarray(
        [float(array.mean()) for array in arrays],
        dtype=np.float64,
    )
    contrast = np.asarray(
        [float(array.std()) for array in arrays],
        dtype=np.float64,
    )
    return {
        "status": "rendered",
        "dataset": dataset,
        "condition": name,
        "role": condition["role"],
        "components": condition["components"],
        "application_order": condition["order"],
        "component_severity": condition["component_severity"],
        "n_images": len(arrays),
        "brightness_mean": float(brightness.mean()),
        "brightness_p05": float(np.percentile(brightness, 5)),
        "brightness_p95": float(np.percentile(brightness, 95)),
        "contrast_mean": float(contrast.mean()),
        "contrast_p05": float(np.percentile(contrast, 5)),
        "contrast_p95": float(np.percentile(contrast, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["UAVDT", "DroneVehicle"], required=True)
    parser.add_argument("--models", default=",".join(MODEL_SPECS))
    parser.add_argument("--conditions", default="all")
    parser.add_argument("--conditions-csv", type=Path, default=CONDITIONS_CSV)
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=EXTERNAL_ROOT)
    args = parser.parse_args()

    expected_count = (
        50 if args.conditions_csv.resolve() == CONDITIONS_CSV.resolve() else None
    )
    conditions = parse_conditions(args.conditions_csv, expected_count)
    if args.conditions != "all":
        wanted = {
            item.strip()
            for item in args.conditions.split(",")
            if item.strip()
        }
        conditions = [item for item in conditions if item["condition"] in wanted]
        if len(conditions) != len(wanted):
            raise SystemExit("Unknown condition requested")
    model_names = (
        list(MODEL_SPECS)
        if args.models == "all"
        else [
            item.strip()
            for item in args.models.split(",")
            if item.strip()
        ]
    )
    if not model_names or any(name not in MODEL_SPECS for name in model_names):
        raise SystemExit("Unknown model requested")

    output_root = args.output_root / args.dataset
    prediction_dir = output_root / "predictions"
    condition_dir = output_root / "condition_metadata"
    sample_dir = output_root / "samples"
    staging_root = output_root / "staging"
    empty_labels = staging_root / "empty_labels"
    output_root.mkdir(parents=True, exist_ok=True)
    # A dataset-wide advisory lock permits independent processes to prepare
    # UAVDT and DroneVehicle concurrently without ever sharing a staging path.
    # A second worker for the same dataset waits, then skips completed files.
    lock_handle = (output_root / ".inference.lock").open(
        "a+",
        encoding="utf-8",
    )
    print(f"WAITING_INFERENCE_LOCK dataset={args.dataset}", flush=True)
    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
    lock_handle.seek(0)
    lock_handle.truncate()
    lock_handle.write(f"pid={os.getpid()}\n")
    lock_handle.flush()
    print(f"INFERENCE_LOCK_ACQUIRED dataset={args.dataset}", flush=True)
    dataset_manifest, images = load_dataset(
        args.dataset,
        args.dataset_root,
        args.limit_images,
    )
    prediction_dir.mkdir(parents=True, exist_ok=True)
    condition_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    empty_labels.mkdir(parents=True, exist_ok=True)
    for record in images:
        (empty_labels / f"{staging_stem(record)}.txt").touch(exist_ok=True)

    allowed_classes = set(dataset_manifest["mapped_classes"])
    config = load_config(str(PROJECT / "configs" / "corruptions.yaml"))
    models = load_models(model_names)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    torch.cuda.empty_cache()
    for condition_index, condition in enumerate(conditions, 1):
        name = condition["condition"]
        if all(
            prediction_exists(prediction_dir, model_name, name)
            for model_name in model_names
        ):
            print(f"SKIP_CONDITION {name}: all requested predictions exist", flush=True)
            continue
        condition_started = time.time()
        arrays = render_condition(images, condition, config)
        metadata = condition_metadata(name, args.dataset, condition, arrays)
        if arrays:
            sample = cv2.resize(arrays[0], (640, int(arrays[0].shape[0] * 640 / arrays[0].shape[1])))
            cv2.imwrite(
                str(sample_dir / f"{name}.jpg"),
                sample,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )
        atomic_json(condition_dir / f"{name}.json", metadata)
        condition_root = staging_root / name
        image_dir = prepare_staging(
            condition_root,
            arrays,
            images,
            empty_labels,
        )
        staged_arrays = None

        print(
            f"CONDITION {condition_index}/{len(conditions)} {name} "
            f"rendered={time.time() - condition_started:.1f}s",
            flush=True,
        )
        for model_name in model_names:
            prediction_path = prediction_dir / f"{model_name}_{name}.json"
            if prediction_exists(prediction_dir, model_name, name):
                print(f"SKIP {model_name} {name}", flush=True)
                continue
            spec = models[model_name]
            model_started = time.time()
            if spec["backend"] == "ultralytics":
                predictions = predict_ultralytics_val(
                    spec["model"],
                    image_dir,
                    images,
                    spec["batch"],
                    allowed_classes,
                    f"{Path(spec['weights']).parent.parent.name}_{name}",
                    staging_root,
                )
            else:
                if staged_arrays is None:
                    staged_arrays = [
                        cv2.imread(
                            str(image_dir / f"{staging_stem(record)}.jpg"),
                            cv2.IMREAD_COLOR,
                        )
                        for record in images
                    ]
                    if any(array is None for array in staged_arrays):
                        raise RuntimeError("Failed to read staged mmdet images")
                predictions = predict_mmdet(
                    spec["model"],
                    staged_arrays,
                    images,
                    spec["batch"],
                    allowed_classes,
                )
            atomic_json(prediction_path, predictions)
            model_meta = {
                **metadata,
                "status": "predicted",
                "model": model_name,
                "n_predictions": len(predictions),
                "prediction_path": str(prediction_path),
                "prediction_sha256": sha256_file(prediction_path),
                "elapsed_seconds": time.time() - model_started,
                "protocol": {
                    "weights": spec["weights"],
                    "imgsz": 640,
                    "confidence": 0.001,
                    "nms_iou": 0.7,
                    "max_det": 300,
                    "batch": spec["batch"],
                    "half": spec["backend"] == "ultralytics",
                    "rect": True,
                },
            }
            atomic_json(
                condition_dir / f"{name}_{model_name}.json",
                model_meta,
            )
            print(
                f"DONE {model_name} {name} preds={len(predictions)} "
                f"elapsed={time.time() - model_started:.1f}s",
                flush=True,
            )
        shutil.rmtree(condition_root)
        del arrays
        if staged_arrays is not None:
            del staged_arrays
        gc.collect()
        torch.cuda.empty_cache()

    print(
        f"EXTERNAL_INFERENCE_COMPLETE dataset={args.dataset} "
        f"conditions={len(conditions)} models={len(model_names)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
