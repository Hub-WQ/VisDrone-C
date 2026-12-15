#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    V3_OUTPUT_ROOT,
)

from evaluate_visdrone_reference import evaluate_task  # noqa: E402

MODELS = {
    "yolo11n_seed123",
    "yolo11n_seed456",
    "rtdetr_l_seed123",
    "rtdetr_l_seed456",
}


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "new_model_metrics/all_metrics.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            f"{V3_OUTPUT_ROOT}/"
            "new_model_metrics_vehicle"
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    source_rows = json.loads(args.metrics.read_text(encoding="utf-8"))
    if len(source_rows) != 496:
        raise SystemExit(f"Expected 496 source rows, got {len(source_rows)}")
    if {row["model"] for row in source_rows} != MODELS:
        raise SystemExit("Unexpected new-model set")
    keys = {(row["model"], row["condition"]) for row in source_rows}
    if len(keys) != 496:
        raise SystemExit("Duplicate source keys")

    tasks = []
    for row in source_rows:
        detection = Path(str(row["detection_path"]))
        if not detection.is_file() or detection.stat().st_size <= 0:
            raise SystemExit(f"Missing detection: {detection}")
        tasks.append(
            (
                row["model"],
                row["condition"],
                str(detection),
                str(args.output_dir),
                None,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_task, *task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            try:
                result = future.result()
            except Exception as first_error:
                print(
                    "VEHICLE_RETRY "
                    f"{task[0]}/{task[1]} {type(first_error).__name__}: "
                    f"{first_error}",
                    flush=True,
                )
                result = evaluate_task(*task)
            results.append(result)
            if index % 10 == 0 or index == len(futures):
                print(
                    f"VEHICLE {index}/{len(futures)} {task[0]} "
                    f"{task[1]}",
                    flush=True,
                )

    results.sort(key=lambda row: (row["model"], row["condition"]))
    if len(results) != 496:
        raise SystemExit(f"Expected 496 results, got {len(results)}")
    if {(row["model"], row["condition"]) for row in results} != keys:
        raise SystemExit("Result key set differs from source")
    for row in results:
        for field in (
            "vehicle3_mAP50",
            "vehicle3_mAP50_95",
            "vehicle4_mAP50",
            "vehicle4_mAP50_95",
        ):
            value = row.get(field)
            if not isinstance(value, (int, float)):
                raise SystemExit(f"Invalid {field}: {row['model']}/{row['condition']}")

    atomic_json(args.output_dir / "all_metrics.json", results)
    with (args.output_dir / "all_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "status",
                "model",
                "condition",
                "mAP50",
                "mAP50_95",
                "mAP75",
                "vehicle3_mAP50",
                "vehicle3_mAP50_95",
                "vehicle3_mAP75",
                "vehicle4_mAP50",
                "vehicle4_mAP50_95",
                "vehicle4_mAP75",
                "n_images",
                "n_gt",
                "n_det",
                "max_det",
                "detection_sha256",
                "detection_path",
                "ground_truth_sha256",
                "ground_truth_path",
                "elapsed_seconds",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(results)
    print("NEW_MODEL_VEHICLE_SUBSETS_COMPLETE rows=496")


if __name__ == "__main__":
    main()
