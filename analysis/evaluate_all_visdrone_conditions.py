#!/usr/bin/env python3
"""Evaluate every VisDrone-C base condition with pycocotools."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    DETECTIONS_ROOT,
    V3_OUTPUT_ROOT,
    VISDRONE_C_ROOT,
)

from evaluate_visdrone_reference import MODEL_FILES, evaluate_task  # noqa: E402

EXCLUDED = {"previews", "C2n_L2", "lowlightn_L2", "revn_L2"}


def detection_path(
    detections: list[Path],
    prefix: str,
    condition: str,
) -> Path | None:
    for suffix in (".json", ".npz"):
        for root in detections:
            path = root / f"{prefix}_{condition}{suffix}"
            if path.is_file() and path.stat().st_size > 0:
                return path
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--detections",
        type=Path,
        default=DETECTIONS_ROOT,
    )
    parser.add_argument(
        "--fallback-detections",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "new_model_detections"
        ),
    )
    parser.add_argument("--models", default="")
    parser.add_argument(
        "--condition-root",
        type=Path,
        default=VISDRONE_C_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "reference_metrics_all124"
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conditions = sorted(
        path.name
        for path in args.condition_root.iterdir()
        if path.is_dir()
        and (path / "images").is_dir()
        and path.name not in EXCLUDED
    )
    if len(conditions) != 124:
        raise RuntimeError(
            f"Expected 124 base conditions, found {len(conditions)}"
        )

    if args.models.strip():
        model_files = {
            model.strip(): model.strip()
            for model in args.models.split(",")
            if model.strip()
        }
    else:
        model_files = dict(MODEL_FILES)
    if not model_files:
        raise RuntimeError("No models requested")
    detection_roots = [args.detections, args.fallback_detections]

    tasks = []
    missing = []
    for model, prefix in model_files.items():
        for condition in conditions:
            path = detection_path(detection_roots, prefix, condition)
            if path is None:
                missing.append(f"{model}/{condition}")
                continue
            ground_truth_path = None
            if path.suffix == ".npz":
                ground_truth_path = (
                    args.detections / f"yolo11n_{condition}.json"
                )
                if (
                    not ground_truth_path.is_file()
                    or ground_truth_path.stat().st_size == 0
                ):
                    missing.append(
                        f"{model}/{condition}/ground_truth_json"
                    )
                    continue
            tasks.append(
                (
                    model,
                    condition,
                    str(path),
                    str(args.output_dir),
                    str(ground_truth_path) if ground_truth_path else None,
                )
            )
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} detection files; examples: {missing[:10]}"
        )
    expected = len(model_files) * len(conditions)
    if len(tasks) != expected:
        raise RuntimeError(f"Expected {expected} tasks, built {len(tasks)}")
    if args.dry_run:
        print(
            f"ALL124_DRY_RUN_OK conditions={len(conditions)} "
            f"models={len(model_files)} tasks={len(tasks)}"
        )
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(evaluate_task, *task): task
            for task in tasks
        }
        for index, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            try:
                row = future.result()
            except Exception as error:
                print(
                    "TASK_FAILED_RETRY "
                    f"model={task[0]} condition={task[1]} "
                    f"detection={task[2]} error={type(error).__name__}: "
                    f"{error}",
                    flush=True,
                )
                time.sleep(2)
                try:
                    row = evaluate_task(*task)
                except Exception as retry_error:
                    print(
                        "TASK_FAILED_FINAL "
                        f"model={task[0]} condition={task[1]} "
                        f"detection={task[2]} "
                        f"error={type(retry_error).__name__}: {retry_error}",
                        flush=True,
                    )
                    raise
            rows.append(row)
            if index % 10 == 0 or index == len(futures):
                print(
                    f"{index}/{len(futures)} {row['model']} "
                    f"{row['condition']} mAP50={row['mAP50']}",
                    flush=True,
                )

    rows.sort(key=lambda row: (row["model"], row["condition"]))
    output_json = args.output_dir / "all_metrics.json"
    temporary = output_json.with_name(
        f".{output_json.name}.{os.getpid()}.tmp"
    )
    temporary.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, output_json)

    output_csv = args.output_dir / "all_metrics.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "status",
                "model",
                "condition",
                "mAP50",
                "mAP50_95",
                "mAP75",
                "n_images",
                "n_gt",
                "n_det",
                "max_det",
                "vehicle3_mAP50",
                "vehicle3_mAP50_95",
                "vehicle4_mAP50",
                "vehicle4_mAP50_95",
                "detection_sha256",
                "detection_path",
                "ground_truth_sha256",
                "ground_truth_path",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    condition_means = {}
    for model in model_files:
        values = [
            float(row["mAP50"])
            for row in rows
            if row["model"] == model
        ]
        condition_means[model] = {
            "mean_mAP50_over_124_conditions": statistics.fmean(values),
        }
    (args.output_dir / "suite_summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "conditions": len(conditions),
                "models": list(model_files),
                "n_rows": len(rows),
                "elapsed_seconds": time.time() - started,
                "condition_means": condition_means,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"VISDRONE_ALL124_COMPLETE rows={len(rows)} "
        f"elapsed={time.time() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
