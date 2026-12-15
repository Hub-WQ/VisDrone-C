#!/usr/bin/env python3
"""Reconcile saved detections under pycocotools and project metrics."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from frcnn import frcnn_metrics  # noqa: E402
from utils.detection_store import load_detections  # noqa: E402


def finite(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def evaluate_pycoco(
    image_ids: list[str],
    detections: dict[str, np.ndarray],
    ground_truths: dict[str, np.ndarray],
    max_det: int,
) -> dict[str, float | int | None]:
    id_map = {str(image_id): index + 1 for index, image_id in enumerate(image_ids)}
    images = []
    annotations = []
    annotation_id = 1
    class_to_category = {class_id: class_id + 1 for class_id in range(10)}
    categories = [
        {"id": category_id, "name": f"class_{class_id}"}
        for class_id, category_id in class_to_category.items()
    ]

    for image_id in image_ids:
        key = str(image_id)
        gt = np.asarray(ground_truths.get(key, np.zeros((0, 5))), dtype=float)
        det = np.asarray(detections.get(key, np.zeros((0, 6))), dtype=float)
        width = max(
            [1.0]
            + ([float(gt[:, 2].max())] if len(gt) else [])
            + ([float(det[:, 2].max())] if len(det) else [])
        )
        height = max(
            [1.0]
            + ([float(gt[:, 3].max())] if len(gt) else [])
            + ([float(det[:, 3].max())] if len(det) else [])
        )
        images.append(
            {
                "id": id_map[key],
                "file_name": f"{key}.jpg",
                "width": width,
                "height": height,
            }
        )
        for box in gt:
            x1, y1, x2, y2, class_id = box.tolist()
            box_width = max(0.0, x2 - x1)
            box_height = max(0.0, y2 - y1)
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": id_map[key],
                    "category_id": class_to_category[int(class_id)],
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
        coco_gt = COCO()
        coco_gt.dataset = dataset
        coco_gt.createIndex()

    results = []
    for image_id in image_ids:
        key = str(image_id)
        for row in np.asarray(detections.get(key, np.zeros((0, 6))), dtype=float):
            x1, y1, x2, y2, score, class_id = row.tolist()
            results.append(
                {
                    "image_id": id_map[key],
                    "category_id": class_to_category[int(class_id)],
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": score,
                }
            )
    if not results:
        return {
            "mAP50": 0.0,
            "mAP50_95": 0.0,
            "n_images": len(image_ids),
            "n_gt": len(annotations),
            "n_det": 0,
            "max_det": max_det,
        }

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(results)
        evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
        evaluator.params.imgIds = sorted(id_map.values())
        evaluator.params.maxDets = sorted({1, 10, 100, max_det})
        evaluator.params.areaRng = [[0**2, 1e10**2]]
        evaluator.params.areaRngLbl = ["all"]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    precision = evaluator.eval["precision"]
    per_class = {}
    for category_index, category_id in enumerate(evaluator.params.catIds):
        class_id = int(category_id) - 1

        def class_mean(iou_index):
            values = precision[iou_index, :, category_index, 0, -1]
            values = values[values > -1]
            return finite(np.mean(values)) if values.size else None

        per_class[str(class_id)] = {
            "AP50": class_mean(0),
            "AP50_95": finite(
                np.mean(
                    precision[:, :, category_index, 0, -1][
                        precision[:, :, category_index, 0, -1] > -1
                    ]
                )
            )
            if np.any(precision[:, :, category_index, 0, -1] > -1)
            else None,
            "AP75": class_mean(5),
        }
    return {
        "mAP50": finite(evaluator.stats[1]),
        "mAP50_95": finite(evaluator.stats[0]),
        "mAP75": finite(evaluator.stats[2]),
        "per_class_AP": per_class,
        "n_images": len(image_ids),
        "n_gt": len(annotations),
        "n_det": len(results),
        "max_det": max_det,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", nargs="+", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for path in args.detections:
        image_ids, detections, ground_truths = load_detections(str(path))
        custom = frcnn_metrics.compute_map(image_ids, detections, ground_truths)
        row = {
            "name": path.stem,
            "path": str(path),
            "custom_mAP50": custom["mAP50"],
            "custom_mAP50_95": custom["mAP50_95"],
            "n_images": len(image_ids),
            "n_gt": int(
                sum(
                    int(np.asarray(ground_truths.get(str(image_id))).shape[0])
                    for image_id in image_ids
                )
            ),
            "n_det": int(
                sum(
                    int(np.asarray(detections.get(str(image_id))).shape[0])
                    for image_id in image_ids
                )
            ),
        }
        for max_det in (100, 300):
            metrics = evaluate_pycoco(
                image_ids,
                detections,
                ground_truths,
                max_det=max_det,
            )
            for key, value in metrics.items():
                row[f"coco{max_det}_{key}"] = value
            row[f"delta50_custom_minus_coco{max_det}"] = (
                row["custom_mAP50"] - metrics["mAP50"]
            )
            row[f"delta5095_custom_minus_coco{max_det}"] = (
                row["custom_mAP50_95"] - metrics["mAP50_95"]
            )
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fieldnames = list(rows[0].keys())
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"WROTE {args.output_json}")
    print(f"WROTE {args.output_csv}")


if __name__ == "__main__":
    main()
