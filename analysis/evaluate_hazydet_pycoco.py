#!/usr/bin/env python3
"""Re-evaluate HazyDet/RDDTS real-fog results with pycocotools."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from utils.paths import (
    ANALYSIS_OUTPUT_ROOT,
    DETECTIONS_ROOT,
    HAZYDET_ROOT,
)

from utils.detection_store import load_detections  # noqa: E402

MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "yolo11s_seed123",
    "yolo11s_seed456",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
    "faster_rcnn_r50_fpn_seed123",
    "faster_rcnn_r50_fpn_seed456",
)
DETECTIONS = DETECTIONS_ROOT / "q4"
HAZY = HAZYDET_ROOT
M3 = ANALYSIS_OUTPUT_ROOT / "m3_hazydet_leak_subset.json"
REAL_NEIGHBORS = Path(
    f"{ANALYSIS_OUTPUT_ROOT}/"
    "hazydet_real_leak_distances.json"
)
OUTPUT = Path(
    f"{ANALYSIS_OUTPUT_ROOT}/"
    "q4_hazydet_validation_pycoco.json"
)


def finite_mean(values) -> float | None:
    values = np.asarray(values, dtype=float)
    values = values[values > -1]
    return float(np.mean(values)) if values.size else None


def load_coco_subset(
    path: Path,
    selected_stems: set[str] | None,
) -> tuple[COCO, dict[str, int], list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    images = []
    stem_to_internal = {}
    original_to_internal = {}
    selected_names = []
    selected_original_ids = set()
    for image in raw["images"]:
        stem = Path(image["file_name"]).stem
        if selected_stems is not None and stem not in selected_stems:
            continue
        internal_id = len(images) + 1
        selected_original_ids.add(image["id"])
        original_to_internal[image["id"]] = internal_id
        stem_to_internal[stem] = internal_id
        selected_names.append(stem)
        images.append(
            {
                **image,
                "id": internal_id,
                "original_id": image["id"],
            }
        )

    annotations = []
    seen = set()
    for annotation in raw.get("annotations", []):
        if annotation["image_id"] not in selected_original_ids:
            continue
        category = int(annotation["category_id"])
        if category not in (0, 1, 2):
            raise ValueError(f"Unexpected HazyDet category: {category}")
        signature = (
            str(annotation["image_id"]),
            tuple(float(value) for value in annotation["bbox"]),
            category,
            int(annotation.get("iscrowd", 0)),
        )
        if signature in seen:
            continue
        seen.add(signature)
        x, y, width, height = map(float, annotation["bbox"])
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": original_to_internal[annotation["image_id"]],
                "category_id": category + 1,
                "bbox": [x, y, width, height],
                "area": float(
                    annotation.get("area", max(0.0, width) * max(0.0, height))
                ),
                "iscrowd": int(annotation.get("iscrowd", 0)),
            }
        )

    dataset = {
        "info": raw.get("info", {}),
        "licenses": raw.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "car"},
            {"id": 2, "name": "truck"},
            {"id": 3, "name": "bus"},
        ],
    }
    coco = COCO()
    with contextlib.redirect_stdout(io.StringIO()):
        coco.dataset = dataset
        coco.createIndex()
    return coco, stem_to_internal, selected_names


def remap_detections(
    detections: dict[str, np.ndarray],
    image_ids: list[str],
    *,
    include_van: bool = True,
) -> list[dict]:
    rows = []
    image_id_map = {str(image_id): index + 1 for index, image_id in enumerate(image_ids)}
    for image_id in image_ids:
        for row in np.asarray(detections.get(str(image_id), np.zeros((0, 6)))):
            x1, y1, x2, y2, score, class_id = row.tolist()
            class_id = int(class_id)
            if class_id == 3 or (include_van and class_id == 4):
                category = 1
            elif class_id == 5:
                category = 2
            elif class_id == 8:
                category = 3
            else:
                continue
            rows.append(
                {
                    "image_id": image_id_map[str(image_id)],
                    "category_id": category,
                    "bbox": [
                        float(x1),
                        float(y1),
                        max(0.0, float(x2 - x1)),
                        max(0.0, float(y2 - y1)),
                    ],
                    "score": float(score),
                }
            )
    return rows


def evaluate(
    coco: COCO,
    predictions: list[dict],
    max_det: int = 300,
) -> dict:
    if max_det != 300:
        raise ValueError("HazyDet pycocotools evaluation uses maxDets=300")
    if not predictions:
        return {
            "mAP50": 0.0,
            "mAP50_95": 0.0,
            "per_class_AP50": {"car": 0.0, "truck": 0.0, "bus": 0.0},
        }
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco.loadRes(predictions)
        evaluator = COCOeval(coco, coco_dt, iouType="bbox")
        evaluator.params.imgIds = sorted(coco.getImgIds())
        evaluator.params.catIds = [1, 2, 3]
        evaluator.params.maxDets = [300]
        evaluator.params.areaRng = [[0**2, 1e10**2]]
        evaluator.params.areaRngLbl = ["all"]
        evaluator.evaluate()
        evaluator.accumulate()
    index = 0
    precision = evaluator.eval["precision"]
    per_class = {}
    for class_index, name in enumerate(("car", "truck", "bus")):
        per_class[name] = finite_mean(
            precision[0, :, class_index, 0, index]
        )
    return {
        "mAP50": finite_mean(precision[0, :, :, 0, index]),
        "mAP50_95": finite_mean(precision[:, :, :, 0, index]),
        "per_class_AP50": per_class,
    }


def relative_degradation(clean: float, degraded: float) -> float:
    return (clean - degraded) / clean if clean > 0 else math.nan


def evaluate_model(
    model: str,
    nohash_ids: list[str],
) -> tuple[str, dict]:
    test_gt, test_stem_to_id, test_ids = load_coco_subset(
        HAZY / "test" / "test_coco.json",
        None,
    )
    real_gt, real_stem_to_id, real_ids = load_coco_subset(
        HAZY / "RDDTS" / "train_coco.json",
        None,
    )
    nohash_gt, nohash_stem_to_id, nohash_ordered = load_coco_subset(
        HAZY / "test" / "test_coco.json",
        set(nohash_ids),
    )
    strict_test_ids = None
    strict_real_ids = None
    strict_test_gt = None
    strict_real_gt = None
    if REAL_NEIGHBORS.is_file():
        m3 = json.loads(M3.read_text(encoding="utf-8"))
        strict_test_ids = {
            str(frame)
            for frame, distance in zip(
                m3["per_frame"]["frame"],
                m3["per_frame"]["d_train"],
            )
            if int(distance) > 10
        }
        neighbor_data = json.loads(REAL_NEIGHBORS.read_text(encoding="utf-8"))
        strict_real_ids = {
            str(frame)
            for frame, distance in zip(
                neighbor_data["frames"],
                neighbor_data["d_train"],
            )
            if int(distance) > 10
        }
        strict_test_gt, _, strict_test_ordered = load_coco_subset(
            HAZY / "test" / "test_coco.json",
            strict_test_ids,
        )
        strict_real_gt, _, strict_real_ordered = load_coco_subset(
            HAZY / "RDDTS" / "train_coco.json",
            strict_real_ids,
        )
    results = {}
    for condition, gt, allowed_ids in (
        ("clean", test_gt, test_ids),
        ("hazy", test_gt, test_ids),
        ("real", real_gt, real_ids),
    ):
        ids, detections, _ = load_detections(
            str(DETECTIONS / f"{model}_{condition}.json")
        )
        intersection = [image_id for image_id in ids if image_id in allowed_ids]
        if len(intersection) != len(allowed_ids):
            raise RuntimeError(
                f"{model}/{condition}: detection {len(intersection)} vs "
                f"GT {len(allowed_ids)}"
            )
        predictions = remap_detections(detections, allowed_ids)
        results[condition] = evaluate(gt, predictions)
        print(f"{model} {condition} complete", flush=True)
        results[f"{condition}_car_only"] = evaluate(
            gt,
            remap_detections(detections, allowed_ids, include_van=False),
        )
        print(f"{model} {condition}_car_only complete", flush=True)

    subset_predictions = {}
    for condition in ("clean", "hazy"):
        ids, detections, _ = load_detections(
            str(DETECTIONS / f"{model}_{condition}.json")
        )
        predictions = remap_detections(detections, nohash_ordered)
        subset_predictions[condition] = evaluate(nohash_gt, predictions)
        print(f"{model} {condition}_nohash complete", flush=True)

    results["clean_nohash"] = subset_predictions["clean"]
    results["hazy_nohash"] = subset_predictions["hazy"]
    if strict_test_gt is not None and strict_real_gt is not None:
        for condition, gt, image_ids in (
            ("clean_strict10", strict_test_gt, strict_test_ordered),
            ("hazy_strict10", strict_test_gt, strict_test_ordered),
            ("real_strict10", strict_real_gt, strict_real_ordered),
        ):
            _, detections, _ = load_detections(
                str(DETECTIONS / f"{model}_{condition.split('_strict')[0]}.json")
            )
            results[condition] = evaluate(
                gt,
                remap_detections(detections, image_ids),
            )
            print(f"{model} {condition} complete", flush=True)
    for prefix, clean_key, degraded_key in (
        (
            "full",
            "clean",
            "real",
        ),
        (
            "nohash_vs_real",
            "clean_nohash",
            "real",
        ),
    ):
        clean_map = float(results[clean_key]["mAP50"])
        degraded_map = float(results[degraded_key]["mAP50"])
        results[f"{prefix}_rd"] = relative_degradation(clean_map, degraded_map)
    clean_full = float(results["clean"]["mAP50"])
    results["hazy_full_rd"] = relative_degradation(
        clean_full,
        float(results["hazy"]["mAP50"]),
    )
    clean_nohash = float(results["clean_nohash"]["mAP50"])
    results["hazy_nohash_rd"] = relative_degradation(
        clean_nohash,
        float(results["hazy_nohash"]["mAP50"]),
    )
    results["real_minus_hazy_full_rd"] = (
        results["full_rd"] - results["hazy_full_rd"]
    )
    results["real_minus_hazy_nohash_rd"] = (
        results["nohash_vs_real_rd"] - results["hazy_nohash_rd"]
    )
    if "clean_strict10" in results:
        strict_clean = float(results["clean_strict10"]["mAP50"])
        results["hazy_strict10_rd"] = relative_degradation(
            strict_clean,
            float(results["hazy_strict10"]["mAP50"]),
        )
        results["strict10_real_rd"] = relative_degradation(
            strict_clean,
            float(results["real_strict10"]["mAP50"]),
        )
        results["real_minus_hazy_strict10_rd"] = (
            results["strict10_real_rd"] - results["hazy_strict10_rd"]
        )
    class_rd = {}
    for class_name in ("car", "truck", "bus"):
        full_clean = float(results["clean"]["per_class_AP50"][class_name])
        full_hazy = float(results["hazy"]["per_class_AP50"][class_name])
        real = float(results["real"]["per_class_AP50"][class_name])
        subset_clean = float(
            results["clean_nohash"]["per_class_AP50"][class_name]
        )
        subset_hazy = float(
            results["hazy_nohash"]["per_class_AP50"][class_name]
        )
        full_hazy_rd = relative_degradation(full_clean, full_hazy)
        full_real_rd = relative_degradation(full_clean, real)
        subset_hazy_rd = relative_degradation(subset_clean, subset_hazy)
        subset_real_rd = relative_degradation(subset_clean, real)
        class_rd[class_name] = {
            "full_hazy_RD": full_hazy_rd,
            "full_real_RD": full_real_rd,
            "full_real_minus_hazy_RD": full_real_rd - full_hazy_rd,
            "nohash_hazy_RD": subset_hazy_rd,
            "nohash_real_RD": subset_real_rd,
            "nohash_real_minus_hazy_RD": subset_real_rd - subset_hazy_rd,
        }
    results["class_relative_degradation"] = class_rd
    results["n_test"] = len(test_ids)
    results["n_real"] = len(real_ids)
    results["n_nohash"] = len(nohash_ordered)
    if "clean_strict10" in results:
        results["n_test_strict10"] = len(strict_test_ordered)
        results["n_real_strict10"] = len(strict_real_ordered)
    return model, results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    models = [
        item.strip()
        for item in args.models.split(",")
        if item.strip()
    ]
    unknown = sorted(set(models) - set(MODELS))
    if not models or unknown:
        raise SystemExit(f"Unknown models: {unknown}")

    m3 = json.loads(M3.read_text(encoding="utf-8"))
    nohash_ids = [
        str(frame)
        for frame, distance in zip(
            m3["per_frame"]["frame"],
            m3["per_frame"]["d_train"],
        )
        if int(distance) > 0
    ]
    if len(nohash_ids) != 1029:
        raise RuntimeError(
            f"Expected 1029 no-near-neighbor frames, found {len(nohash_ids)}"
        )

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(evaluate_model, model, nohash_ids)
            for model in models
        ]
        for index, future in enumerate(as_completed(futures), 1):
            model, result = future.result()
            rows.append({"model": model, **result})
            print(
                f"{index}/{len(models)} {model} "
                f"real_RD={result['full_rd']:.4f} "
                f"nohash_RD={result['nohash_vs_real_rd']:.4f}",
                flush=True,
            )
    rows.sort(key=lambda row: row["model"])
    result = {
        "status": "complete",
        "evaluator": "pycocotools",
        "classes": ["car", "truck", "bus"],
        "van_mapping": "van(4) merged into car unless field ends with _car_only",
        "nohash_rule": "dHash distance to VisDrone training pool > 0",
        "models": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
