#!/usr/bin/env python3
"""Component-shared order bootstrap with a separate full-sample point estimate."""

from __future__ import annotations

import argparse
import csv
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
CASES = ("C1", "C2", "C3", "C4", "C5", "C6", "C7")
LEVELS = (1, 2, 3)
B = 10000
SEED = 42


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
    detection_dir: str,
    model: str,
    case: str,
    level: int,
    pycoco_metrics_path: str,
) -> dict:
    root = Path(detection_dir)
    forward = f"{case}_L{level}"
    reverse = f"{case}R_L{level}"
    ids_f, dets_f, gts_f = load_detections(
        str(root / f"{model}_{forward}.json")
    )
    ids_r, dets_r, gts_r = load_detections(
        str(root / f"{model}_{reverse}.json")
    )
    if ids_f != ids_r:
        raise RuntimeError(f"Image order mismatch for {model} {case} L{level}")
    blocks = build_blocks(ids_f)
    fast_f = FastEval(make_cache(ids_f, dets_f, gts_f, blocks), ids_f, gts_f)
    fast_r = FastEval(make_cache(ids_r, dets_r, gts_r, blocks), ids_r, gts_r)
    # Repeated image draws can reorder confidence ties relative to the naive
    # concatenation. The observed tie-only discrepancy on real data is
    # A full 168-task selfcheck pass observed a maximum of 2.62e-4 from
    # confidence-tie reordering. 5e-4 remains far below order effects and
    # every task's actual maxdiff is exported below.
    check_f = fast_selfcheck(
        fast_f, ids_f, dets_f, gts_f, tol=5e-4
    )
    check_r = fast_selfcheck(
        fast_r, ids_r, dets_r, gts_r, tol=5e-4
    )

    full = np.arange(len(ids_f), dtype=np.int64)
    # Keep the surrogate point estimate aligned with point_pycoco and with
    # the reported endpoint: reverse minus forward.
    point = float(fast_r.eval(full) - fast_f.eval(full))
    rng = np.random.RandomState(SEED)
    draws = np.empty(B, dtype=np.float64)
    for index in range(B):
        sample = block_sample(rng, blocks)
        draws[index] = fast_r.eval(sample) - fast_f.eval(sample)

    pycoco_delta = None
    path = Path(pycoco_metrics_path)
    if path.is_file():
        metrics = {
            (row["model"], row["condition"]): float(row["mAP50"])
            for row in json.loads(path.read_text(encoding="utf-8"))
        }
        if (model, forward) in metrics and (model, reverse) in metrics:
            pycoco_delta = metrics[(model, reverse)] - metrics[(model, forward)]
    bootstrap_bias = 0.0
    if pycoco_delta is not None:
        # Shift the surrogate bootstrap distribution so its center agrees
        # with the primary pycocotools point estimate while retaining the
        # paired block-resampling covariance structure.
        bootstrap_bias = pycoco_delta - point
        draws = draws + bootstrap_bias
    ci = np.percentile(draws, [2.5, 97.5])

    return {
        "model": model,
        "case": case,
        "level": level,
        "forward": forward,
        "reverse": reverse,
        "n_images": len(ids_f),
        "n_blocks": len(blocks),
        "point_custom": point,
        "point_pycoco": pycoco_delta,
        "bootstrap_bias_pycoco_minus_fast": bootstrap_bias,
        "ci95": [float(ci[0]), float(ci[1])],
        "draws": draws,
        "p_two_sided_empirical": empirical_two_sided_p(draws),
        "fast_selfcheck_maxdiff": max(check_f, check_r),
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
        "--pycoco-metrics",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "order_metrics/all_metrics.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "order_shared_bootstrap.json"
        ),
    )
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    model_names = [
        item.strip()
        for item in args.models.split(",")
        if item.strip()
    ]
    if not model_names:
        raise SystemExit("--models cannot be empty")
    tasks = [
        (
            str(args.detections),
            model,
            case,
            level,
            str(args.pycoco_metrics),
        )
        for case in CASES
        for level in LEVELS
        for model in model_names
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_task, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(
                f"{index}/{len(tasks)} {result['model']} {result['case']} "
                f"L{result['level']} point={result['point_custom']:+.4f} "
                f"CI=[{result['ci95'][0]:+.4f},{result['ci95'][1]:+.4f}]",
                flush=True,
            )
    results.sort(key=lambda row: (row["case"], row["level"], row["model"]))

    model_p_values = [
        float(row["p_two_sided_empirical"])
        for row in results
    ]
    model_q_bh = benjamini_hochberg(model_p_values)
    model_p_holm = holm_adjust(model_p_values)
    for row, q_bh, p_holm in zip(results, model_q_bh, model_p_holm):
        row["q_BH_model_level"] = q_bh
        row["p_holm_model_level"] = p_holm
        row["BH_significant_model_level"] = q_bh <= 0.05
        row["Holm_significant_model_level"] = p_holm <= 0.05

    summary = {"B": B, "seed": SEED, "cases": {}}
    pooled_tests = []
    for case in CASES:
        case_rows = {}
        for level in LEVELS:
            model_rows = [
                row for row in results
                if row["case"] == case and row["level"] == level
            ]
            pooled = np.mean(
                np.stack([row["draws"] for row in model_rows]),
                axis=0,
            )
            pooled_ci = np.percentile(pooled, [2.5, 97.5])
            pycoco_points = [
                row["point_pycoco"]
                for row in model_rows
                if row["point_pycoco"] is not None
            ]
            if len(pycoco_points) != len(model_rows):
                raise RuntimeError(
                    f"Missing pycocotools point metrics for {case} L{level}"
                )
            pooled_test = {
                "models": [
                    {key: value for key, value in row.items() if key != "draws"}
                    for row in model_rows
                ],
                "pooled_point_custom": float(
                    np.mean([row["point_custom"] for row in model_rows])
                ),
                "pooled_point_pycoco": float(
                    np.mean(pycoco_points)
                ),
                "pooled_ci95": [
                    float(pooled_ci[0]),
                    float(pooled_ci[1]),
                ],
                "p_two_sided_empirical": empirical_two_sided_p(pooled),
            }
            case_rows[str(level)] = pooled_test
            pooled_tests.append((case, level, pooled_test))
        summary["cases"][case] = case_rows

    pooled_p_values = [
        float(endpoint["p_two_sided_empirical"])
        for _, _, endpoint in pooled_tests
    ]
    pooled_q_bh = benjamini_hochberg(pooled_p_values)
    pooled_p_holm = holm_adjust(pooled_p_values)
    for (_, _, endpoint), q_bh, p_holm in zip(
        pooled_tests,
        pooled_q_bh,
        pooled_p_holm,
    ):
        endpoint["q_BH_pooled_21"] = q_bh
        endpoint["p_holm_pooled_21"] = p_holm
        endpoint["BH_significant_pooled_21"] = q_bh <= 0.05
        endpoint["Holm_significant_pooled_21"] = p_holm <= 0.05

    summary["multiplicity"] = {
        "primary_family": "21 pooled case-by-level order contrasts",
        "primary_method": "Benjamini-Hochberg FDR",
        "primary_q_threshold": 0.05,
        "holm_family": "same 21 pooled case-by-level order contrasts",
        "model_level_family": (
            f"{len(results)} model-case-level contrasts (reported separately)"
        ),
    }
    summary["estimator"] = {
        "point_estimate": "pycocotools mAP50 difference",
        "interval": (
            "block-bootstrap interval using FastEval; FastEval is checked "
            "against the project's naive AP implementation in every task"
        ),
        "fast_selfcheck_maxdiff_over_all_tasks": float(
            max(row["fast_selfcheck_maxdiff"] for row in results)
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_name(
        f".{args.output.name}.{os.getpid()}.tmp"
    )
    with temporary_output.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_output, args.output)
    pooled_csv = args.output.with_name(
        f"{args.output.stem}_pooled.csv"
    )
    with pooled_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case",
                "level",
                "pooled_point_custom",
                "pooled_point_pycoco",
                "pooled_ci95_low",
                "pooled_ci95_high",
                "p_two_sided_empirical",
                "q_BH_pooled_21",
                "p_holm_pooled_21",
                "BH_significant_pooled_21",
                "Holm_significant_pooled_21",
            ],
        )
        writer.writeheader()
        for case, level, endpoint in pooled_tests:
            writer.writerow(
                {
                    "case": case,
                    "level": level,
                    "pooled_point_custom": endpoint["pooled_point_custom"],
                    "pooled_point_pycoco": endpoint["pooled_point_pycoco"],
                    "pooled_ci95_low": endpoint["pooled_ci95"][0],
                    "pooled_ci95_high": endpoint["pooled_ci95"][1],
                    "p_two_sided_empirical": endpoint[
                        "p_two_sided_empirical"
                    ],
                    "q_BH_pooled_21": endpoint["q_BH_pooled_21"],
                    "p_holm_pooled_21": endpoint["p_holm_pooled_21"],
                    "BH_significant_pooled_21": endpoint[
                        "BH_significant_pooled_21"
                    ],
                    "Holm_significant_pooled_21": endpoint[
                        "Holm_significant_pooled_21"
                    ],
                }
            )
    model_csv = args.output.with_name(
        f"{args.output.stem}_models.csv"
    )
    with model_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model",
                "case",
                "level",
                "point_custom",
                "point_pycoco",
                "ci95_low",
                "ci95_high",
                "p_two_sided_empirical",
                "q_BH_model_level",
                "p_holm_model_level",
                "BH_significant_model_level",
                "Holm_significant_model_level",
                "bootstrap_bias_pycoco_minus_fast",
                "fast_selfcheck_maxdiff",
            ],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    "model": row["model"],
                    "case": row["case"],
                    "level": row["level"],
                    "point_custom": row["point_custom"],
                    "point_pycoco": row["point_pycoco"],
                    "ci95_low": row["ci95"][0],
                    "ci95_high": row["ci95"][1],
                    "p_two_sided_empirical": row[
                        "p_two_sided_empirical"
                    ],
                    "q_BH_model_level": row["q_BH_model_level"],
                    "p_holm_model_level": row["p_holm_model_level"],
                    "BH_significant_model_level": row[
                        "BH_significant_model_level"
                    ],
                    "Holm_significant_model_level": row[
                        "Holm_significant_model_level"
                    ],
                    "bootstrap_bias_pycoco_minus_fast": row[
                        "bootstrap_bias_pycoco_minus_fast"
                    ],
                    "fast_selfcheck_maxdiff": row[
                        "fast_selfcheck_maxdiff"
                    ],
                }
            )
    print(f"WROTE {args.output}")
    print(f"WROTE {pooled_csv}")
    print(f"WROTE {model_csv}")


if __name__ == "__main__":
    main()
