#!/usr/bin/env python3
"""Regression test for COCO per-image/per-category maxDets semantics."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import evaluate_external_predictions as evaluator
from pycocotools.cocoeval import COCOeval


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        gt_path = Path(temporary) / "gt.json"
        ground_truth = {
            "images": [{"id": 1, "width": 100, "height": 100}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10, 10, 20, 20],
                    "area": 400,
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 2,
                    "bbox": [50, 50, 20, 20],
                    "area": 400,
                    "iscrowd": 0,
                },
            ],
            "categories": [
                {"id": 1, "name": "first"},
                {"id": 2, "name": "second"},
            ],
        }
        gt_path.write_text(json.dumps(ground_truth), encoding="utf-8")
        evaluator.init_worker(str(gt_path))

        predictions = []
        for category_id, bbox, score in (
            (1, [10, 10, 20, 20], 0.9),
            (2, [50, 50, 20, 20], 0.8),
        ):
            for _ in range(100):
                predictions.append(
                    {
                        "image_id": 1,
                        "category_id": category_id,
                        "bbox": bbox,
                        "score": score,
                    }
                )

        result_100 = evaluator.evaluate(100, predictions)
        result_300 = evaluator.evaluate(300, predictions)
        expected = 1.0
        for label, result in (("100", result_100), ("300", result_300)):
            for metric in ("mAP50", "mAP50_95", "mAP75"):
                observed = result[metric]
                if observed is None or abs(observed - expected) > 1e-12:
                    raise AssertionError(
                        f"maxDets={label}: expected {metric}={expected}, "
                        f"observed={observed}"
                    )
            for category_id in (1, 2):
                class_result = result["per_class_AP50"][str(category_id)]
                class_ap = class_result["AP50"]
                if class_ap is None or abs(class_ap - expected) > 1e-12:
                    raise AssertionError(
                        f"maxDets={label}, category={category_id}: "
                        f"expected AP50={expected}, observed={class_ap}"
                    )

        for max_det, result in ((100, result_100), (300, result_300)):
            with contextlib.redirect_stdout(io.StringIO()):
                coco_dt = evaluator._GT.loadRes(predictions)
                official = COCOeval(
                    evaluator._GT,
                    coco_dt,
                    iouType="bbox",
                )
                official.params.imgIds = sorted(evaluator._GT.getImgIds())
                official.params.catIds = sorted(evaluator._CATEGORY_NAMES)
                official.params.maxDets = (
                    [1, 10, 100] if max_det == 100
                    else [1, 10, 100, 300]
                )
                official.params.areaRng = [[0**2, 1e10**2]]
                official.params.areaRngLbl = ["all"]
                official.evaluate()
                official.accumulate()
                official.summarize()
            for metric, official_index in (
                ("mAP50_95", 0),
                ("mAP50", 1),
                ("mAP75", 2),
            ):
                if abs(
                    float(result[metric])
                    - float(official.stats[official_index])
                ) > 1e-12:
                    raise AssertionError(
                        f"Manual summary mismatch maxDet={max_det} "
                        f"metric={metric}"
                    )

        prediction_dir = Path(temporary) / "predictions"
        metric_dir = Path(temporary) / "metrics"
        prediction_dir.mkdir()
        compressed = prediction_dir / "yolo11n_clean.json.gz"
        with gzip.open(compressed, "wt", encoding="utf-8") as handle:
            json.dump(predictions, handle)
        gzip_result = evaluator.evaluate_file(
            str(compressed),
            str(metric_dir),
        )
        if abs(
            gzip_result["max_det_300"]["mAP50"]
            - result_300["mAP50"]
        ) > 1e-12:
            raise AssertionError("gzip prediction path changed mAP50")

        print(
            "MAX_DETS_REGRESSION_OK "
            f"mAP50_100={result_100['mAP50']:.12f} "
            f"mAP50_300={result_300['mAP50']:.12f}"
        )


if __name__ == "__main__":
    main()
