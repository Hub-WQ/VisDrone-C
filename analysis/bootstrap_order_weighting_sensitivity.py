#!/usr/bin/env python3
"""Sensitivity of L2 order intervals to unequal video-block sizes."""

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
from utils.paths import (
    V3_OUTPUT_ROOT,
)

from cached_boot import FastEval, fast_selfcheck, make_cache  # noqa: E402
from utils.detection_store import load_detections  # noqa: E402

CASES = tuple(f"C{case}" for case in range(1, 8))
LEVEL = 2
DEFAULT_MODELS = (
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


def build_blocks(ids: list[str]) -> list[np.ndarray]:
    order = {}
    blocks: list[list[int]] = []
    for index, image_id in enumerate(ids):
        video = image_id.split("_")[0]
        if video not in order:
            order[video] = len(blocks)
            blocks.append([])
        blocks[order[video]].append(index)
    return [np.asarray(block, dtype=np.int64) for block in blocks]


def concatenate(blocks: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.int64)


def equal_block_sample(
    rng: np.random.RandomState,
    blocks: list[np.ndarray],
) -> np.ndarray:
    chosen = rng.randint(0, len(blocks), size=len(blocks))
    return concatenate([blocks[index] for index in chosen])


def size_weighted_block_sample(
    rng: np.random.RandomState,
    blocks: list[np.ndarray],
) -> np.ndarray:
    sizes = np.asarray([len(block) for block in blocks], dtype=np.float64)
    probabilities = sizes / sizes.sum()
    chosen = rng.choice(len(blocks), size=len(blocks), replace=True, p=probabilities)
    return concatenate([blocks[index] for index in chosen])


def two_stage_equal_sample(
    rng: np.random.RandomState,
    blocks: list[np.ndarray],
) -> np.ndarray:
    chosen = rng.randint(0, len(blocks), size=len(blocks))
    pieces = []
    for index in chosen:
        block = blocks[index]
        within = rng.randint(0, len(block), size=len(block))
        pieces.append(block[within])
    return concatenate(pieces)


def two_stage_weighted_sample(
    rng: np.random.RandomState,
    blocks: list[np.ndarray],
) -> np.ndarray:
    sizes = np.asarray([len(block) for block in blocks], dtype=np.float64)
    probabilities = sizes / sizes.sum()
    chosen = rng.choice(len(blocks), size=len(blocks), replace=True, p=probabilities)
    pieces = []
    for index in chosen:
        block = blocks[index]
        within = rng.randint(0, len(block), size=len(block))
        pieces.append(block[within])
    return concatenate(pieces)


SCHEMES = {
    "equal_block": equal_block_sample,
    "size_weighted_block": size_weighted_block_sample,
    "two_stage_equal": two_stage_equal_sample,
    "two_stage_weighted": two_stage_weighted_sample,
}


def evaluate_model(
    detections_text: str,
    metrics_text: str,
    model: str,
    draws: int,
    seed: int,
) -> dict:
    detections_root = Path(detections_text)
    metrics_rows = json.loads(Path(metrics_text).read_text(encoding="utf-8"))
    pycoco = {
        (row["model"], row["condition"]): float(row["mAP50"])
        for row in metrics_rows
    }

    caches = {}
    blocks = None
    ids_ref = None
    selfchecks = []
    for case in CASES:
        for direction in ("", "R"):
            condition = f"{case}{direction}_L{LEVEL}"
            path = detections_root / f"{model}_{condition}.json"
            ids, detections, ground_truths = load_detections(str(path))
            if ids_ref is None:
                ids_ref = ids
                blocks = build_blocks(ids)
            elif ids != ids_ref:
                raise RuntimeError(f"Image order mismatch for {model}/{condition}")
            evaluator = FastEval(
                make_cache(ids, detections, ground_truths, blocks),
                ids,
                ground_truths,
            )
            selfchecks.append(
                fast_selfcheck(
                    evaluator,
                    ids,
                    detections,
                    ground_truths,
                    tol=5e-4,
                )
            )
            caches[condition] = evaluator

    assert blocks is not None
    full = np.arange(len(ids_ref), dtype=np.int64)
    case_points = {}
    case_biases = {}
    case_draws = {}
    for case in CASES:
        forward = f"{case}_L{LEVEL}"
        reverse = f"{case}R_L{LEVEL}"
        point_fast = (
            caches[reverse].eval(full) - caches[forward].eval(full)
        )
        point_pycoco = pycoco[(model, reverse)] - pycoco[(model, forward)]
        bias = point_pycoco - point_fast
        case_points[case] = point_pycoco
        case_biases[case] = bias
        case_draws[case] = {
            scheme: np.empty(draws, dtype=np.float64)
            for scheme in SCHEMES
        }

    for scheme_index, (scheme, sampler) in enumerate(SCHEMES.items()):
        rng = np.random.RandomState(seed + scheme_index)
        for draw in range(draws):
            sample = sampler(rng, blocks)
            for case in CASES:
                forward = f"{case}_L{LEVEL}"
                reverse = f"{case}R_L{LEVEL}"
                fast_delta = (
                    caches[reverse].eval(sample)
                    - caches[forward].eval(sample)
                )
                case_draws[case][scheme][draw] = (
                    fast_delta + case_biases[case]
                )

    return {
        "model": model,
        "n_blocks": len(blocks),
        "block_sizes": {
            "min": int(min(len(block) for block in blocks)),
            "median": float(np.median([len(block) for block in blocks])),
            "max": int(max(len(block) for block in blocks)),
            "total_images": int(sum(len(block) for block in blocks)),
        },
        "fast_selfcheck_maxdiff": float(max(selfchecks)),
        "case_points": case_points,
        "case_draws": case_draws,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--detections",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "order_detections"
        ),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "order_metrics12/all_metrics.json"
        ),
    )
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "order_weighting_sensitivity_L2.json"
        ),
    )
    args = parser.parse_args()

    models = [
        item.strip() for item in args.models.split(",") if item.strip()
    ]
    tasks = [
        (
            str(args.detections),
            str(args.metrics),
            model,
            args.draws,
            args.seed,
        )
        for model in models
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_model, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(f"WEIGHTING {index}/{len(futures)} {row['model']}", flush=True)
    rows.sort(key=lambda row: row["model"])
    by_model = {row["model"]: row for row in rows}

    endpoint_rows = []
    for case in CASES:
        for scheme in SCHEMES:
            pooled_draws = np.mean(
                np.stack(
                    [by_model[model]["case_draws"][case][scheme] for model in models]
                ),
                axis=0,
            )
            pooled_point = float(
                np.mean(
                    [by_model[model]["case_points"][case] for model in models]
                )
            )
            endpoint_rows.append(
                {
                    "case": case,
                    "level": LEVEL,
                    "scheme": scheme,
                    "pooled_reverse_minus_forward_mAP50": pooled_point,
                    "ci95_low": float(np.percentile(pooled_draws, 2.5)),
                    "ci95_high": float(np.percentile(pooled_draws, 97.5)),
                    "positive_models": sum(
                        by_model[model]["case_points"][case] > 0
                        for model in models
                    ),
                    "negative_models": sum(
                        by_model[model]["case_points"][case] < 0
                        for model in models
                    ),
                }
            )
    for row in rows:
        row.pop("case_draws")
    result = {
        "status": "complete",
        "analysis_status": "post_hoc_sensitivity",
        "confirmatory_role": "none",
        "draws": args.draws,
        "seed": args.seed,
        "models": models,
        "level": LEVEL,
        "primary_scheme": "equal_block",
        "sensitivity_schemes": list(SCHEMES),
        "purpose": (
            "Diagnose whether L2 conclusions depend on equal video-block "
            "weights or within-block image resampling."
        ),
        "endpoints": endpoint_rows,
        "models_detail": rows,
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
