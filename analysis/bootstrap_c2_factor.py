#!/usr/bin/env python3
"""Paired video-block intervals for the C2 renderer factorial."""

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

from cached_boot import FastEval, block_sample, fast_selfcheck, make_cache  # noqa: E402
from utils.detection_store import load_detections  # noqa: E402

MODELS = (
    "yolo11n",
    "yolo11s_seed42",
    "rtdetr_l",
    "faster_rcnn_r50_fpn_seed42",
)
PAIRS = tuple(
    (
        renderer,
        level,
        f"CF_{renderer}_L{level}_LLN"
        if renderer == "near"
        else f"CF_{renderer}_L{level}_LLR",
        f"CF_{renderer}_L{level}_NLL"
        if renderer == "near"
        else f"CF_{renderer}_L{level}_RLL",
    )
    for renderer in ("painted", "additive", "near")
    for level in (1, 2, 3)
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


def evaluate_model(
    detection_root_text: str,
    metrics_path_text: str,
    model: str,
    draws: int,
    seed: int,
) -> dict:
    root = Path(detection_root_text)
    metrics_rows = json.loads(Path(metrics_path_text).read_text(encoding="utf-8"))
    pycoco = {
        (row["model"], row["condition"]): float(row["mAP50"])
        for row in metrics_rows
    }

    blocks = None
    ids_ref = None
    evaluators = {}
    biases = {}
    selfchecks = []
    for renderer, level, forward, reverse in PAIRS:
        for condition in (forward, reverse):
            path = root / f"{model}_{condition}.json"
            ids, detections, ground_truths = load_detections(str(path))
            if ids_ref is None:
                ids_ref = ids
                blocks = build_blocks(ids)
            elif ids != ids_ref:
                raise RuntimeError(f"Image order mismatch: {model}/{condition}")
            evaluator = FastEval(
                make_cache(ids, detections, ground_truths, blocks),
                ids,
                ground_truths,
            )
            evaluators[condition] = evaluator
            selfchecks.append(
                fast_selfcheck(
                    evaluator,
                    ids,
                    detections,
                    ground_truths,
                    tol=5e-4,
                )
            )
    assert blocks is not None
    full = np.arange(len(ids_ref), dtype=np.int64)
    points = {}
    for renderer, level, forward, reverse in PAIRS:
        key = f"{renderer}_L{level}"
        points[key] = pycoco[(model, reverse)] - pycoco[(model, forward)]
        fast_point = (
            evaluators[reverse].eval(full) - evaluators[forward].eval(full)
        )
        biases[key] = points[key] - fast_point

    rng = np.random.RandomState(seed)
    draw_map = {
        f"{renderer}_L{level}": np.empty(draws, dtype=np.float64)
        for renderer, level, _, _ in PAIRS
    }
    for draw in range(draws):
        sample = block_sample(rng, blocks)
        for renderer, level, forward, reverse in PAIRS:
            key = f"{renderer}_L{level}"
            draw_map[key][draw] = (
                evaluators[reverse].eval(sample)
                - evaluators[forward].eval(sample)
                + biases[key]
            )
    rows = {}
    for renderer, level, forward, reverse in PAIRS:
        key = f"{renderer}_L{level}"
        values = draw_map[key]
        rows[key] = {
            "renderer": renderer,
            "level": level,
            "forward": forward,
            "reverse": reverse,
            "reverse_minus_forward_mAP50": points[key],
            "ci95": [
                float(np.percentile(values, 2.5)),
                float(np.percentile(values, 97.5)),
            ],
            "p_two_sided_empirical": empirical_two_sided_p(values),
            "_draws": values,
        }
    return {
        "model": model,
        "n_images": len(ids_ref),
        "n_blocks": len(blocks),
        "fast_selfcheck_maxdiff": float(max(selfchecks)),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--detections",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "audit_grid_detections/C2Factor"
        ),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "audit_grid_metrics/C2Factor/all_metrics.json"
        ),
    )
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "c2_factor_bootstrap.json"
        ),
    )
    args = parser.parse_args()

    models = [
        item.strip() for item in args.models.split(",") if item.strip()
    ]
    if not models:
        raise SystemExit("--models cannot be empty")
    tasks = [
        (str(args.detections), str(args.metrics), model, args.draws, args.seed)
        for model in models
    ]
    model_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_model, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            model_rows.append(row)
            print(f"FACTOR_BOOT {index}/{len(futures)} {row['model']}", flush=True)
    model_rows.sort(key=lambda row: row["model"])
    by_model = {row["model"]: row for row in model_rows}

    pooled = []
    for renderer, level, _, _ in PAIRS:
        key = f"{renderer}_L{level}"
        draws = np.mean(
            np.stack([by_model[model]["rows"][key]["_draws"] for model in models]),
            axis=0,
        )
        pooled.append(
            {
                "renderer": renderer,
                "level": level,
                "pooled_reverse_minus_forward_mAP50": float(
                    np.mean(
                        [
                            by_model[model]["rows"][key][
                                "reverse_minus_forward_mAP50"
                            ]
                            for model in models
                        ]
                    )
                ),
                "ci95": [
                    float(np.percentile(draws, 2.5)),
                    float(np.percentile(draws, 97.5)),
                ],
                "p_two_sided_empirical": empirical_two_sided_p(draws),
            }
        )
    q_values = bh_adjust([row["p_two_sided_empirical"] for row in pooled])
    for row, q_value in zip(pooled, q_values):
        row["q_BH_pooled_9"] = q_value

    for row in model_rows:
        for detail in row["rows"].values():
            detail.pop("_draws")
    result = {
        "status": "complete",
        "analysis_status": "post_hoc_interval_audit",
        "confirmatory_role": "supports_pre_specified_factor_comparison",
        "draws": args.draws,
        "seed": args.seed,
        "models": models,
        "primary_family": "9 renderer-by-level pooled order contrasts",
        "pooled": pooled,
        "models_detail": model_rows,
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
