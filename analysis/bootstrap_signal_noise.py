#!/usr/bin/env python3
"""Paired video-block bootstrap for the low-light signal-noise controls."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "order_cases"))
from utils.paths import (
    V3_OUTPUT_ROOT,
)

from cached_boot import FastEval, block_sample, fast_selfcheck, make_cache  # noqa: E402
from utils.detection_store import load_detections  # noqa: E402

BASE_MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "yolo11s_seed123",
    "yolo11s_seed456",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
    "faster_rcnn_r50_fpn_seed123",
    "faster_rcnn_r50_fpn_seed456",
)
NEW_MODELS = (
    "yolo11n_seed123",
    "yolo11n_seed456",
    "rtdetr_l_seed123",
    "rtdetr_l_seed456",
)
MODELS = BASE_MODELS + NEW_MODELS
CONDITIONS = ("lowlightn_L2", "C2n_L2", "revn_L2")
B = 10000
SEED = 42
DEFAULT_ROOT = Path(
    f"{V3_OUTPUT_ROOT}/"
    "signal_noise_detections"
)
DEFAULT_METRICS = Path(
    f"{V3_OUTPUT_ROOT}/"
    "signal_noise_metrics/all_metrics.json"
)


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


def benjamini_hochberg(p_values: list[float]) -> list[float]:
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
    for rank, index in enumerate(order, 1):
        value = min(1.0, p_values[index] * (count - rank + 1))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def evaluate_task(
    detection_root_text: str,
    metrics_path_text: str,
    model: str,
    draws_count: int,
    seed: int,
) -> tuple[str, dict]:
    root = Path(detection_root_text)
    metrics_rows = json.loads(
        Path(metrics_path_text).read_text(encoding="utf-8")
    )
    pycoco = {
        (row["model"], row["condition"]): float(row["mAP50"])
        for row in metrics_rows
    }

    ids_ref = None
    blocks = None
    fast = {}
    pycoco_condition = {}
    bias = {}
    selfcheck = {}
    full = None
    for condition in CONDITIONS:
        path = root / f"{model}_{condition}.json"
        ids, detections, ground_truths = load_detections(str(path))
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
        selfcheck[condition] = fast_selfcheck(
            evaluator,
            ids,
            detections,
            ground_truths,
            tol=5e-4,
        )
        fast[condition] = evaluator
        pycoco_condition[condition] = pycoco[(model, condition)]
        bias[condition] = (
            pycoco_condition[condition] - evaluator.eval(full)
        )

    assert blocks is not None
    rng = np.random.RandomState(seed)
    draws = {
        condition: np.empty(draws_count, dtype=np.float64)
        for condition in CONDITIONS
    }
    for index in range(draws_count):
        sample = block_sample(rng, blocks)
        for condition in CONDITIONS:
            draws[condition][index] = (
                fast[condition].eval(sample) + bias[condition]
            )

    effect = draws["C2n_L2"] - draws["revn_L2"]
    point = pycoco_condition["C2n_L2"] - pycoco_condition["revn_L2"]
    ci = np.percentile(effect, [2.5, 97.5])
    return model, {
        "model": model,
        "n_images": len(ids_ref),
        "n_blocks": len(blocks),
        "draws": draws_count,
        "seed": seed,
        "point_C2n_minus_reverse_mAP50": float(point),
        "ci95": [float(ci[0]), float(ci[1])],
        "p_two_sided_empirical": empirical_two_sided_p(effect),
        "effect_draws": effect,
        "bias_pycoco_minus_fast": {
            condition: float(bias[condition])
            for condition in CONDITIONS
        },
        "fast_selfcheck_maxdiff": float(max(selfcheck.values())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ROOT.parent / "signal_noise_bootstrap.json",
    )
    parser.add_argument("--models", default=",".join(BASE_MODELS))
    parser.add_argument("--draws", type=int, default=B)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    models = [
        item.strip()
        for item in args.models.split(",")
        if item.strip()
    ]
    unknown = [model for model in models if model not in MODELS]
    if unknown:
        raise SystemExit(f"Unknown models: {unknown}")
    tasks = [
        (str(args.detections), str(args.metrics), model, args.draws, args.seed)
        for model in models
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_task, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            model, row = future.result()
            rows.append(row)
            print(
                f"{index}/{len(tasks)} {model} "
                f"effect={row['point_C2n_minus_reverse_mAP50']:+.4f} "
                f"CI=[{row['ci95'][0]:+.4f},{row['ci95'][1]:+.4f}]",
                flush=True,
            )
    rows.sort(key=lambda row: row["model"])

    p_values = [float(row["p_two_sided_empirical"]) for row in rows]
    q_bh = benjamini_hochberg(p_values)
    p_holm = holm_adjust(p_values)
    for row, q, holm in zip(rows, q_bh, p_holm):
        # Keep the family dynamic because the cumulative rerun contains 12
        # model instances rather than the original eight.
        row["q_BH_model_family"] = q
        row["p_holm_model_family"] = holm

    pooled_draws = np.mean(
        np.stack([row.pop("effect_draws") for row in rows]),
        axis=0,
    )
    pooled_ci = np.percentile(pooled_draws, [2.5, 97.5])
    pooled_point = float(
        np.mean(
            [
                row["point_C2n_minus_reverse_mAP50"]
                for row in rows
            ]
        )
    )
    result = {
        "status": "complete",
        "estimator": "pycocotools point + paired video-block FastEval intervals",
        "resampling": "same video-block draws across lowlightn/C2n/revn",
        "draws": args.draws,
        "seed": args.seed,
        "multiplicity": (
            f"BH and Holm over {len(rows)} model tests in the requested family"
        ),
        "pooled_model_mean_effect_mAP50": pooled_point,
        "pooled_ci95": [float(pooled_ci[0]), float(pooled_ci[1])],
        "pooled_p_two_sided_empirical": empirical_two_sided_p(pooled_draws),
        "models": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(
        f".{args.output.name}.{os.getpid()}.tmp"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, args.output)
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
