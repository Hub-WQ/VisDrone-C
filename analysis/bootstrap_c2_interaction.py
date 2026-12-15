#!/usr/bin/env python3
"""Re-evaluate and bootstrap the C2 low-light x rain interaction."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "order_cases"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    DETECTIONS_ROOT,
    V3_OUTPUT_ROOT,
)

from cached_boot import FastEval, block_sample, fast_selfcheck, make_cache  # noqa: E402
from evaluate_visdrone_reference import evaluate_task  # noqa: E402
from utils.detection_store import (  # noqa: E402
    load_detections,
    load_legacy_npz_detections,
)

ROOTS = (
    DETECTIONS_ROOT,
    V3_OUTPUT_ROOT / "new_model_detections",
)
MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "yolo11s_seed123",
    "yolo11s_seed456",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
    "faster_rcnn_r50_fpn_seed123",
    "faster_rcnn_r50_fpn_seed456",
    "yolo11n_seed123",
    "yolo11n_seed456",
    "rtdetr_l_seed123",
    "rtdetr_l_seed456",
)
CONDITIONS = ("clean", "low_light_L2", "rain_L2", "C2_L2")
B = 10_000
SEED = 42
DEFAULT_OUTPUT = Path(
    f"{V3_OUTPUT_ROOT}/"
    "c2_interaction_bootstrap_12.json"
)


def find_detection(model: str, condition: str) -> Path:
    for root in ROOTS:
        for suffix in (".json", ".npz"):
            path = root / f"{model}_{condition}{suffix}"
            if path.is_file() and path.stat().st_size > 0:
                return path
    raise FileNotFoundError(f"No detection file for {model}/{condition}")


def ground_truth_source(detection_path: Path, condition: str) -> str | None:
    if detection_path.suffix != ".npz":
        return None
    source = ROOTS[0] / f"yolo11n_{condition}.json"
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing ground-truth source for {detection_path}: {source}"
        )
    return str(source)


def load_detection_bundle(detection_path: Path, condition: str):
    if detection_path.suffix != ".npz":
        return load_detections(str(detection_path))
    source = ground_truth_source(detection_path, condition)
    image_ids, detections = load_legacy_npz_detections(
        str(detection_path)
    )
    reference = json.loads(Path(source).read_text(encoding="utf-8"))
    reference_ids = [str(value) for value in reference["image_ids"]]
    if image_ids != reference_ids:
        raise RuntimeError(
            f"NPZ image order differs from GT source: {detection_path}"
        )
    ground_truths = {
        str(key): (
            np.asarray(value, dtype=np.float64)
            if value
            else np.zeros((0, 5), dtype=np.float64)
        )
        for key, value in reference["ground_truths"].items()
    }
    if set(ground_truths) != {str(value) for value in image_ids}:
        raise RuntimeError(
            f"NPZ GT key set differs from image IDs: {detection_path}"
        )
    return image_ids, detections, ground_truths


def build_blocks(ids: list[str]) -> list[list[int]]:
    order = {}
    blocks: list[list[int]] = []
    for index, image_id in enumerate(ids):
        video = image_id.split("_")[0]
        if video not in order:
            order[video] = len(blocks)
            blocks.append([])
        blocks[order[video]].append(index)
    return blocks


def empirical_two_sided_p(draws: np.ndarray) -> float:
    return float(
        min(
            1.0,
            2.0
            * min(
                (1.0 + np.sum(draws <= 0)) / (len(draws) + 1.0),
                (1.0 + np.sum(draws >= 0)) / (len(draws) + 1.0),
            ),
        )
    )


def bh_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=p_values.__getitem__)
    adjusted = [1.0] * count
    running = 1.0
    for reverse_index in range(count - 1, -1, -1):
        index = order[reverse_index]
        value = min(1.0, p_values[index] * count / (reverse_index + 1))
        running = min(running, value)
        adjusted[index] = running
    return adjusted


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=p_values.__getitem__)
    adjusted = [1.0] * count
    running = 0.0
    for rank, index in enumerate(order, start=1):
        value = min(1.0, p_values[index] * (count - rank + 1))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def bootstrap_model(
    metrics_path_text: str,
    model: str,
    draws_count: int,
    seed: int,
) -> dict:
    metrics_rows = json.loads(
        Path(metrics_path_text).read_text(encoding="utf-8")
    )
    pycoco = {
        (row["model"], row["condition"]): float(row["mAP50"])
        for row in metrics_rows
    }

    ids_ref = None
    blocks = None
    full = None
    evaluators = {}
    biases = {}
    selfchecks = {}
    for condition in CONDITIONS:
        path = find_detection(model, condition)
        ids, detections, ground_truths = load_detection_bundle(
            path, condition
        )
        if ids_ref is None:
            ids_ref = ids
            blocks = build_blocks(ids)
            full = np.arange(len(ids), dtype=np.int64)
        elif ids != ids_ref:
            raise RuntimeError(f"Image order mismatch: {model}/{condition}")
        evaluator = FastEval(
            make_cache(ids, detections, ground_truths, blocks),
            ids,
            ground_truths,
        )
        evaluators[condition] = evaluator
        biases[condition] = pycoco[(model, condition)] - evaluator.eval(full)
        selfchecks[condition] = fast_selfcheck(
            evaluator,
            ids,
            detections,
            ground_truths,
            tol=5e-4,
        )

    assert blocks is not None
    rng = np.random.RandomState(seed)
    draws = {
        condition: np.empty(draws_count, dtype=np.float64)
        for condition in CONDITIONS
    }
    for draw in range(draws_count):
        sample = block_sample(rng, blocks)
        for condition in CONDITIONS:
            draws[condition][draw] = (
                evaluators[condition].eval(sample) + biases[condition]
            )

    clean_draws = draws["clean"]
    if np.any(clean_draws <= 0):
        raise RuntimeError(f"Non-positive bootstrap clean mAP for {model}")
    delta_rain_draws = draws["C2_L2"] - draws["rain_L2"]
    delta_lowlight_draws = draws["C2_L2"] - draws["low_light_L2"]
    rd_extra_draws = (
        (draws["rain_L2"] - draws["C2_L2"]) / clean_draws
    )

    clean_point = pycoco[(model, "clean")]
    delta_rain_point = (
        pycoco[(model, "C2_L2")] - pycoco[(model, "rain_L2")]
    )
    delta_lowlight_point = (
        pycoco[(model, "C2_L2")] - pycoco[(model, "low_light_L2")]
    )
    rd_extra_point = (
        pycoco[(model, "rain_L2")] - pycoco[(model, "C2_L2")]
    ) / clean_point

    return {
        "model": model,
        "n_images": len(ids_ref),
        "n_blocks": len(blocks),
        "draws": draws_count,
        "seed": seed,
        "metrics": {
            condition: pycoco[(model, condition)]
            for condition in CONDITIONS
        },
        "bias_pycocotools_minus_fast": {
            condition: float(biases[condition])
            for condition in CONDITIONS
        },
        "fast_selfcheck_maxdiff": float(max(selfchecks.values())),
        "C2_minus_rain_mAP50": float(delta_rain_point),
        "C2_minus_rain_mAP50_ci95": [
            float(value) for value in np.percentile(delta_rain_draws, [2.5, 97.5])
        ],
        "C2_minus_rain_mAP50_p_two_sided_empirical": empirical_two_sided_p(
            delta_rain_draws
        ),
        "C2_minus_low_light_mAP50": float(delta_lowlight_point),
        "C2_minus_low_light_mAP50_ci95": [
            float(value)
            for value in np.percentile(delta_lowlight_draws, [2.5, 97.5])
        ],
        "extra_RD_of_C2_over_rain": float(rd_extra_point),
        "extra_RD_of_C2_over_rain_ci95": [
            float(value) for value in np.percentile(rd_extra_draws, [2.5, 97.5])
        ],
        "_delta_rain_draws": delta_rain_draws,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "c2_interaction_metrics_12"
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--draws", type=int, default=B)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--eval-workers", type=int, default=6)
    parser.add_argument("--bootstrap-workers", type=int, default=8)
    args = parser.parse_args()

    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for model in MODELS:
        for condition in CONDITIONS:
            detection = find_detection(model, condition)
            tasks.append(
                (
                    model,
                    condition,
                    str(detection),
                    str(args.metrics_dir),
                    ground_truth_source(detection, condition),
                )
            )
    rows = []
    with ProcessPoolExecutor(max_workers=args.eval_workers) as pool:
        futures = [pool.submit(evaluate_task, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            print(
                f"EVAL {index}/{len(futures)} {row['model']} "
                f"{row['condition']} mAP50={row['mAP50']:.6f}",
                flush=True,
            )
    rows.sort(key=lambda row: (row["model"], row["condition"]))
    metrics_path = args.metrics_dir / "all_metrics.json"
    temporary = metrics_path.with_name(f".{metrics_path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, metrics_path)

    boot_rows = []
    bootstrap_tasks = [
        (str(metrics_path), model, args.draws, args.seed)
        for model in MODELS
    ]
    with ProcessPoolExecutor(max_workers=args.bootstrap_workers) as pool:
        futures = [pool.submit(bootstrap_model, *task) for task in bootstrap_tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            boot_rows.append(row)
            print(
                f"BOOT {index}/{len(futures)} {row['model']} "
                f"C2-rain={row['C2_minus_rain_mAP50']:+.6f} "
                f"CI=[{row['C2_minus_rain_mAP50_ci95'][0]:+.6f},"
                f"{row['C2_minus_rain_mAP50_ci95'][1]:+.6f}]",
                flush=True,
            )
    boot_rows.sort(key=lambda row: row["model"])

    p_values = [
        float(row["C2_minus_rain_mAP50_p_two_sided_empirical"])
        for row in boot_rows
    ]
    q_values = bh_adjust(p_values)
    holm_values = holm_adjust(p_values)
    for row, q_value, holm_value in zip(boot_rows, q_values, holm_values):
        row["q_BH_model_family"] = q_value
        row["p_holm_model_family"] = holm_value

    pooled_draws = np.mean(
        np.stack([row.pop("_delta_rain_draws") for row in boot_rows]),
        axis=0,
    )
    pooled_point = float(
        np.mean([row["C2_minus_rain_mAP50"] for row in boot_rows])
    )
    result = {
        "status": "complete",
        "estimator": (
            "pycocotools point estimate with paired video-block FastEval "
            "intervals centered by a full-sample pycocotools bias correction"
        ),
        "draws": args.draws,
        "seed": args.seed,
        "models": len(boot_rows),
        "conditions": list(CONDITIONS),
        "multiplicity": (
            f"BH and Holm over {len(boot_rows)} fixed model instances"
        ),
        "pooled_C2_minus_rain_mAP50": pooled_point,
        "pooled_C2_minus_rain_mAP50_ci95": [
            float(value) for value in np.percentile(pooled_draws, [2.5, 97.5])
        ],
        "pooled_C2_minus_rain_mAP50_p_two_sided_empirical": (
            empirical_two_sided_p(pooled_draws)
        ),
        "rows": boot_rows,
        "interpretation_constraints": [
            "The pooled estimand is the mean over the fixed 12 model "
            "instances, not a random-effects population of architectures.",
            "The interval targets the 76-video block population under "
            "equal-block resampling; it is not an image-weighted population CI.",
            "The analysis conditions on one frozen rendering realization of "
            "C2 and rain.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, args.output)
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
