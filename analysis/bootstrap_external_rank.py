#!/usr/bin/env python3
"""Block-bootstrap external family-rank correlations with validated AP50 cache."""

from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import (
    V3_OUTPUT_ROOT,
)

import numpy as np

OUT = V3_OUTPUT_ROOT
EXTERNAL = OUT / "external"
PRED = OUT / "external_predictions_v2"
MET = OUT / "external_metrics_v2"
REFERENCE = OUT / "reference_metrics" / "all_metrics.json"
MODELS = ("yolo11n", "yolo11s_seed42", "rtdetr_l", "faster_rcnn_r50_fpn_seed42")
SINGLE_FAMILIES = (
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
)
CONDITIONS = ("clean",) + tuple(
    f"{family}_L{level}"
    for family in SINGLE_FAMILIES
    for level in (2, 4)
)


def read_json_any(path: Path):
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_path(dataset: str, model: str, condition: str) -> Path:
    root = PRED / dataset / "predictions"
    plain = root / f"{model}_{condition}.json"
    compressed = root / f"{model}_{condition}.json.gz"
    if plain.is_file():
        return plain
    if compressed.is_file():
        return compressed
    raise FileNotFoundError(plain)


def iou_matrix(gt_boxes: np.ndarray, det_boxes: np.ndarray, crowd: bool) -> np.ndarray:
    if len(gt_boxes) == 0 or len(det_boxes) == 0:
        return np.zeros((len(det_boxes), len(gt_boxes)), dtype=np.float64)
    gt_x1 = gt_boxes[:, 0, None]
    gt_y1 = gt_boxes[:, 1, None]
    gt_x2 = gt_boxes[:, 2, None]
    gt_y2 = gt_boxes[:, 3, None]
    dt_x1 = det_boxes[None, :, 0]
    dt_y1 = det_boxes[None, :, 1]
    dt_x2 = det_boxes[None, :, 2]
    dt_y2 = det_boxes[None, :, 3]
    iw = np.maximum(0.0, np.minimum(gt_x2, dt_x2) - np.maximum(gt_x1, dt_x1))
    ih = np.maximum(0.0, np.minimum(gt_y2, dt_y2) - np.maximum(gt_y1, dt_y1))
    intersection = iw * ih
    gt_area = np.maximum(0.0, gt_x2 - gt_x1) * np.maximum(0.0, gt_y2 - gt_y1)
    dt_area = np.maximum(0.0, dt_x2 - dt_x1) * np.maximum(0.0, dt_y2 - dt_y1)
    denominator = dt_area if crowd else gt_area + dt_area - intersection
    return (intersection / np.maximum(denominator, 1e-12)).T


def build_events(
    dataset: str,
    model: str,
    condition: str,
    gt_data: dict,
    block_map: dict[int, int],
    unit_map: dict[int, int] | None = None,
) -> dict:
    category_ids = sorted(
        int(category["id"]) for category in gt_data["categories"]
    )
    normal = {category: {} for category in category_ids}
    crowd = {category: {} for category in category_ids}
    for annotation in gt_data["annotations"]:
        category = int(annotation["category_id"])
        target = crowd if int(annotation.get("iscrowd", 0)) else normal
        target[category].setdefault(int(annotation["image_id"]), []).append(
            list(map(float, annotation["bbox"]))
        )

    image_ids = sorted(int(image["id"]) for image in gt_data["images"])
    detections = read_json_any(prediction_path(dataset, model, condition))
    by_image_category = {}
    for row in detections:
        key = (int(row["image_id"]), int(row["category_id"]))
        by_image_category.setdefault(key, []).append(row)

    per_category_events = {
        category: {"score": [], "tp": [], "fp": [], "block": []}
        for category in category_ids
    }
    selected_unit_map = unit_map if unit_map is not None else block_map
    n_units = max(selected_unit_map.values()) + 1
    gt_counts = {
        category: np.zeros(n_units, dtype=np.int64)
        for category in category_ids
    }
    for image_id in image_ids:
        unit = selected_unit_map[image_id]
        for category in category_ids:
            normal_rows = normal[category].get(image_id, [])
            crowd_rows = crowd[category].get(image_id, [])
            normal_boxes = np.asarray(
                [
                    [x, y, x + width, y + height]
                    for x, y, width, height in normal_rows
                ],
                dtype=np.float64,
            ).reshape((-1, 4))
            crowd_boxes = np.asarray(
                [
                    [x, y, x + width, y + height]
                    for x, y, width, height in crowd_rows
                ],
                dtype=np.float64,
            ).reshape((-1, 4))
            gt_counts[category][unit] += len(normal_boxes)
            rows = by_image_category.get((image_id, category), [])
            if not rows:
                continue
            rows = sorted(rows, key=lambda row: float(row["score"]), reverse=True)
            rows = rows[:300]
            det_boxes = np.asarray(
                [
                    [
                        float(row["bbox"][0]),
                        float(row["bbox"][1]),
                        float(row["bbox"][0] + row["bbox"][2]),
                        float(row["bbox"][1] + row["bbox"][3]),
                    ]
                    for row in rows
                ],
                dtype=np.float64,
            )
            normal_iou = iou_matrix(normal_boxes, det_boxes, crowd=False)
            crowd_iou = iou_matrix(crowd_boxes, det_boxes, crowd=True)
            matched = np.zeros(len(normal_boxes), dtype=bool)
            for det_index, row in enumerate(rows):
                if len(normal_boxes):
                    candidates = np.where(~matched)[0]
                    best = (
                        candidates[np.argmax(normal_iou[det_index, candidates])]
                        if candidates.size
                        else None
                    )
                    if (
                        best is not None
                        and normal_iou[det_index, best] >= 0.5
                    ):
                        matched[best] = True
                        tp, fp = 1.0, 0.0
                    elif (
                        len(crowd_boxes)
                        and crowd_iou[det_index].max(initial=0.0) >= 0.5
                    ):
                        continue
                    else:
                        tp, fp = 0.0, 1.0
                elif (
                    len(crowd_boxes)
                    and crowd_iou[det_index].max(initial=0.0) >= 0.5
                ):
                    continue
                else:
                    tp, fp = 0.0, 1.0
                events = per_category_events[category]
                events["score"].append(float(row["score"]))
                events["tp"].append(tp)
                events["fp"].append(fp)
                events["block"].append(unit)

    output = {}
    for category, events in per_category_events.items():
        score = np.asarray(events["score"], dtype=np.float64)
        tp = np.asarray(events["tp"], dtype=np.float64)
        fp = np.asarray(events["fp"], dtype=np.float64)
        block = np.asarray(events["block"], dtype=np.int64)
        order = np.argsort(-score, kind="mergesort")
        output[category] = {
            "score": score[order],
            "tp": tp[order],
            "fp": fp[order],
            "block": block[order],
            "gt_by_block": gt_counts[category],
        }
    return {
        "n_units": n_units,
        "image_count": len(image_ids),
        "categories": output,
    }


def ap50(events: dict, weights: np.ndarray) -> float:
    aps = []
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    for event_data in events["categories"].values():
        gt_count = float(np.dot(weights, event_data["gt_by_block"]))
        if gt_count <= 0:
            continue
        event_weights = weights[event_data["block"]]
        keep = event_weights > 0
        if not np.any(keep):
            aps.append(0.0)
            continue
        tp = event_data["tp"][keep] * event_weights[keep]
        fp = event_data["fp"][keep] * event_weights[keep]
        tpc = np.cumsum(tp)
        fpc = np.cumsum(fp)
        if tpc[-1] <= 0:
            aps.append(0.0)
            continue
        recall = tpc / gt_count
        precision = tpc / np.maximum(tpc + fpc, 1e-12)
        precision_suffix = np.maximum.accumulate(precision[::-1])[::-1]
        indices = np.searchsorted(recall, recall_thresholds, side="left")
        interpolated = np.zeros(len(recall_thresholds), dtype=np.float64)
        valid = indices < len(recall)
        interpolated[valid] = precision_suffix[indices[valid]]
        aps.append(float(interpolated.mean()))
    return float(np.mean(aps)) if aps else 0.0


def ranks(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    result = np.empty(len(array), dtype=np.float64)
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and array[order[end]] == array[order[index]]:
            end += 1
        result[order[index:end]] = (index + 1 + end) / 2.0
        index = end
    return result


def spearman(left: list[float], right: list[float]) -> float:

    rx = ranks(left)
    ry = ranks(right)
    rx -= rx.mean()
    ry -= ry.mean()
    denominator = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denominator) if denominator else 0.0


def spearman_permutation_p(
    left: list[float],
    right: list[float],
    *,
    draws: int = 100_000,
    seed: int = 20261112,
) -> float:
    rx = ranks(left)
    ry = ranks(right)
    rx -= rx.mean()
    ry -= ry.mean()
    observed = abs(float(np.dot(rx, ry)))
    denominator = math.sqrt(
        float(np.dot(rx, rx) * np.dot(ry, ry))
    )
    if denominator == 0:
        return 1.0
    observed_rho = observed / denominator
    rng = np.random.default_rng(seed)
    permutations = rng.random((draws, len(ry))).argsort(axis=1)
    permuted = ry[permutations]
    null = np.abs(permuted @ rx) / denominator
    extreme = int(np.count_nonzero(null >= observed_rho - 1e-15))
    return (1.0 + extreme) / (draws + 1.0)


def build_block_map(dataset: str, gt_data: dict) -> dict[int, int]:
    manifest = json.loads(
        (EXTERNAL / dataset / "dataset_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    records = manifest["records"]
    if dataset == "UAVDT":
        sequence_map = {
            int(record["image_id"]): str(record["sequence"])
            for record in records
        }
        ordered_blocks = sorted(set(sequence_map.values()))
        block_index = {
            block: index for index, block in enumerate(ordered_blocks)
        }
        return {
            image_id: block_index[block]
            for image_id, block in sequence_map.items()
        }

    ordered = sorted(records, key=lambda record: int(record["stem"]))
    result = {}
    run = -1
    previous = None
    for record in ordered:
        value = int(record["stem"])
        if previous is None or value - previous > 10:
            run += 1
        result[int(record["image_id"])] = run
        previous = value
    return result


def rd(clean: float, value: float) -> float:
    return (clean - value) / clean if clean > 0 else math.nan


def evaluate_task(
    dataset: str,
    model: str,
    draws_count: int,
    seed: int,
    block_scheme: str,
    condition_scope: str = "rank29",
) -> dict:
    np.random.seed(seed)
    gt_data = json.loads(
        (EXTERNAL / dataset / "gt_coco.json").read_text(encoding="utf-8")
    )
    sorted_image_ids = sorted(
        int(image["id"]) for image in gt_data["images"]
    )
    if block_scheme == "image_iid":
        block_map = {
            image_id: index
            for index, image_id in enumerate(sorted_image_ids)
        }
    else:
        block_map = build_block_map(dataset, gt_data)
    blocks = {}
    for image_id, block in block_map.items():
        blocks.setdefault(block, []).append(image_id)
    n_blocks = len(blocks)
    if block_scheme == "two_stage_block_image":
        unit_map = {
            image_id: index
            for index, image_id in enumerate(sorted_image_ids)
        }
        n_units = len(sorted_image_ids)
        image_index = unit_map
        block_image_indices = {
            block: np.asarray(
                [image_index[image_id] for image_id in image_ids],
                dtype=np.int64,
            )
            for block, image_ids in blocks.items()
        }
    else:
        unit_map = None
        n_units = n_blocks
        image_index = {}
        block_image_indices = {}

    pycoco_rows = json.loads(
        (MET / dataset / "all_metrics.json").read_text(encoding="utf-8")
    )
    pycoco = {
        (row["model"], row["condition"]): float(
            row["max_det_300"]["mAP50"]
        )
        for row in pycoco_rows
    }
    if condition_scope == "rank29":
        condition_names = CONDITIONS
    elif condition_scope == "all54":
        condition_names = tuple(
            sorted({str(row["condition"]) for row in pycoco_rows})
        )
    else:
        raise ValueError(f"Unknown condition scope: {condition_scope}")
    reference_rows = json.loads(REFERENCE.read_text(encoding="utf-8"))
    prefix = "vehicle3" if dataset == "UAVDT" else "vehicle4"
    reference = {
        (row["model"], row["condition"]): float(
            row[f"{prefix}_mAP50"]
        )
        for row in reference_rows
    }

    caches = {}
    full_custom = {}
    validation_diff = {}
    for condition in condition_names:
        caches[condition] = build_events(
            dataset,
            model,
            condition,
            gt_data,
            block_map,
            unit_map=unit_map,
        )
        full_custom[condition] = ap50(
            caches[condition],
            np.ones(n_units, dtype=np.int64),
        )
        validation_diff[condition] = abs(
            full_custom[condition] - pycoco[(model, condition)]
        )
    max_validation_diff = max(validation_diff.values())
    if max_validation_diff > 2e-4:
        raise RuntimeError(
            f"{dataset}/{model}: AP50 surrogate mismatch "
            f"{max_validation_diff:.6g}"
        )

    rng = np.random.RandomState(seed)
    block_sizes = np.asarray(
        [len(blocks[index]) for index in range(n_blocks)],
        dtype=np.float64,
    )
    probabilities = block_sizes / block_sizes.sum()
    condition_maps = np.empty(
        (draws_count, len(condition_names)),
        dtype=np.float64,
    )
    for draw in range(draws_count):
        if block_scheme in ("equal_block", "image_iid"):
            sampled = rng.randint(0, n_blocks, size=n_blocks)
            weights = np.bincount(
                sampled, minlength=n_blocks
            ).astype(np.int64)
        elif block_scheme == "size_weighted_block":
            sampled = rng.choice(
                n_blocks,
                size=n_blocks,
                replace=True,
                p=probabilities,
            )
            weights = np.bincount(
                sampled, minlength=n_blocks
            ).astype(np.int64)
        elif block_scheme == "two_stage_block_image":
            sampled_blocks = rng.randint(0, n_blocks, size=n_blocks)
            weights = np.zeros(n_units, dtype=np.int64)
            for block in sampled_blocks:
                candidates = block_image_indices[int(block)]
                selected = rng.choice(
                    candidates,
                    size=len(candidates),
                    replace=True,
                )
                np.add.at(weights, selected, 1)
        else:
            raise ValueError(f"Unknown block scheme: {block_scheme}")
        for condition_index, condition in enumerate(condition_names):
            value = ap50(caches[condition], weights)
            value += pycoco[(model, condition)] - full_custom[condition]
            condition_maps[draw, condition_index] = value

    condition_index = {
        condition: index for index, condition in enumerate(condition_names)
    }
    ref_clean = reference[(model, "clean")]
    condition_intervals = {}
    clean_draws = condition_maps[:, condition_index["clean"]]
    clean_point = pycoco[(model, "clean")]
    for condition in condition_names:
        draws = condition_maps[:, condition_index[condition]]
        point = pycoco[(model, condition)]
        finite_draws = draws[np.isfinite(draws)]
        if finite_draws.size:
            ci95 = [
                float(np.percentile(finite_draws, 2.5)),
                float(np.percentile(finite_draws, 97.5)),
            ]
        else:
            ci95 = [math.nan, math.nan]
        if condition == "clean":
            rd_point = 0.0
            rd_ci95 = [0.0, 0.0]
        elif clean_point > 0:
            rd_point = rd(clean_point, point)
            rd_draws = (clean_draws - draws) / clean_draws
            rd_draws = rd_draws[np.isfinite(rd_draws)]
            rd_ci95 = (
                [
                    float(np.percentile(rd_draws, 2.5)),
                    float(np.percentile(rd_draws, 97.5)),
                ]
                if rd_draws.size
                else [math.nan, math.nan]
            )
        else:
            rd_point = math.nan
            rd_ci95 = [math.nan, math.nan]
        condition_intervals[condition] = {
            "mAP50_point": point,
            "mAP50_ci95": ci95,
            "RD_point": rd_point,
            "RD_ci95": rd_ci95,
        }
    results = {}
    for level in (2, 4):
        internal_curve = []
        external_curve_points = []
        external_draw_curve = []
        for family in SINGLE_FAMILIES:
            condition = f"{family}_L{level}"
            internal_curve.append(
                rd(
                    ref_clean,
                    reference[(model, condition)],
                )
            )
            external_curve_points.append(
                rd(
                    pycoco[(model, "clean")],
                    pycoco[(model, condition)],
                )
            )
        for draw in range(draws_count):
            clean_value = condition_maps[draw, condition_index["clean"]]
            external_curve = [
                rd(
                    clean_value,
                    condition_maps[draw, condition_index[f"{family}_L{level}"]],
                )
                for family in SINGLE_FAMILIES
            ]
            external_draw_curve.append(
                spearman(internal_curve, external_curve)
            )
        rho = np.asarray(external_draw_curve, dtype=np.float64)
        results[f"L{level}"] = {
            "spearman_point": spearman(
                internal_curve,
                external_curve_points,
            ),
            "spearman_permutation_p_100k": spearman_permutation_p(
                internal_curve,
                external_curve_points,
            ),
            "spearman_ci95": [
                float(np.percentile(rho, 2.5)),
                float(np.percentile(rho, 97.5)),
            ],
            "p_one_sided_boot": float(
                (1.0 + np.sum(rho <= 0)) / (draws_count + 1.0)
            ),
            "rho_draws": rho,
        }

    return dataset, model, {
        "dataset": dataset,
        "model": model,
        "n_blocks": n_blocks,
        "draws": draws_count,
        "seed": seed,
        "block_scheme": block_scheme,
        "condition_interval_scope": condition_scope,
        "n_units": n_units,
        "max_full_sample_ap50_surrogate_diff": max_validation_diff,
        "condition_intervals_mAP50": condition_intervals,
        "results": results,
    }


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=p_values.__getitem__)
    output = [1.0] * count
    running = 1.0
    for reverse_index in range(count - 1, -1, -1):
        index = order[reverse_index]
        value = min(1.0, p_values[index] * count / (reverse_index + 1))
        running = min(running, value)
        output[index] = running
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="UAVDT,DroneVehicle")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--block-scheme",
        choices=(
            "equal_block",
            "size_weighted_block",
            "image_iid",
            "two_stage_block_image",
        ),
        default="equal_block",
    )
    parser.add_argument(
        "--condition-scope",
        choices=("rank29", "all54"),
        default="rank29",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUT / "external_rank_bootstrap_preflight.json",
    )
    args = parser.parse_args()
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    models = [item.strip() for item in args.models.split(",") if item.strip()]
    tasks = [
        (
            dataset,
            model,
            args.draws,
            args.seed,
            args.block_scheme,
            args.condition_scope,
        )
        for dataset in datasets
        for model in models
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_task, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            dataset, model, result = future.result()
            rows.append(result)
            print(
                f"{index}/{len(tasks)} {dataset} {model} "
                f"rhoL2={result['results']['L2']['spearman_point']:.4f} "
                f"rhoL4={result['results']['L4']['spearman_point']:.4f}",
                flush=True,
            )
    rows.sort(key=lambda row: (row["dataset"], row["model"]))
    tests = []
    for row in rows:
        for level in ("L2", "L4"):
            tests.append((row, level))
    adjusted = benjamini_hochberg(
        [
            row["results"][level]["spearman_permutation_p_100k"]
            for row, level in tests
        ]
    )
    for (row, level), q_value in zip(tests, adjusted):
        row["results"][level]["q_BH_16_permutation"] = q_value
    for row in rows:
        for level in ("L2", "L4"):
            row["results"][level].pop("rho_draws", None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(
        f".{args.output.name}.{os.getpid()}.tmp"
    )
    temporary.write_text(
        json.dumps(
            {
                "status": "complete",
                "estimator": (
                    "pycocotools point estimate with validated block-" 
                    "bootstrap AP50 surrogate"
                ),
                "draws": args.draws,
                "seed": args.seed,
                "block_scheme": args.block_scheme,
                "condition_interval_scope": args.condition_scope,
                "multiplicity": (
                    "Benjamini-Hochberg over 16 model x dataset x "
                    "severity rank tests"
                ),
                "rows": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.replace(temporary, args.output)
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
