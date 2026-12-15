#!/usr/bin/env python3
"""Compare b1 control and b5 full augmentation for missing seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import V3_OUTPUT_ROOT

ARCHES = ("yolo11n", "rtdetr_l")
SEEDS = (123, 456)
CONDITIONS = ("clean", "rain_L2", "C2_L2", "LL2_R2", "C2_L3")


def load_branch(root: Path, name: str) -> dict[str, dict]:
    rows = json.loads((root / f"{name}_results.json").read_text(encoding="utf-8"))
    if len(rows) != len(CONDITIONS):
        raise RuntimeError(f"{name}: expected 5 rows, got {len(rows)}")
    index = {str(row["condition"]): row for row in rows}
    if set(index) != set(CONDITIONS):
        raise RuntimeError(f"{name}: wrong condition set")
    for condition, row in index.items():
        if row.get("status") != "complete":
            raise RuntimeError(f"{name}/{condition}: status is not complete")
        if int(row.get("n_images", -1)) != 548:
            raise RuntimeError(f"{name}/{condition}: unexpected image count")
        if int(row.get("n_gt", -1)) != 38759:
            raise RuntimeError(f"{name}/{condition}: unexpected GT count")
        for metric in ("mAP50", "mAP50_95"):
            value = row.get(metric)
            if (
                not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise RuntimeError(f"{name}/{condition}: invalid {metric}")
        if not row.get("detection_sha256"):
            raise RuntimeError(f"{name}/{condition}: missing detection SHA")
        detection_path = Path(str(row.get("detection_path", "")))
        if not detection_path.is_file() or detection_path.stat().st_size <= 0:
            raise RuntimeError(
                f"{name}/{condition}: detection file missing: {detection_path}"
            )
    return index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=V3_OUTPUT_ROOT / "branch_pycoco",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    detail = []
    for arch in ARCHES:
        for seed in SEEDS:
            control = load_branch(args.results, f"{arch}_seed{seed}_b1_cont")
            full = load_branch(args.results, f"{arch}_seed{seed}_b5_rain_dim")
            for condition in CONDITIONS:
                for metric in ("mAP50", "mAP50_95"):
                    detail.append(
                        {
                            "arch": arch,
                            "seed": seed,
                            "condition": condition,
                            "metric": metric,
                            "b1_control": float(control[condition][metric]),
                            "b5_full": float(full[condition][metric]),
                            "b5_minus_b1": (
                                float(full[condition][metric])
                                - float(control[condition][metric])
                            ),
                        }
                    )

    family = []
    for arch in ARCHES:
        for condition in CONDITIONS:
            for metric in ("mAP50", "mAP50_95"):
                values = [
                    row["b5_minus_b1"]
                    for row in detail
                    if row["arch"] == arch
                    and row["condition"] == condition
                    and row["metric"] == metric
                ]
                family.append(
                    {
                        "arch": arch,
                        "condition": condition,
                        "metric": metric,
                        "n_seeds": len(values),
                        "mean_b5_minus_b1": statistics.mean(values),
                        "sample_sd": statistics.stdev(values),
                        "positive_seeds": sum(value > 0 for value in values),
                        "negative_seeds": sum(value < 0 for value in values),
                        "min": min(values),
                        "max": max(values),
                    }
                )

    result = {
        "status": "complete",
        "analysis_status": "post_hoc_application_validation",
        "confirmatory_role": "none",
        "scope": (
            "Two missing seeds for b1 continuation control and b5 full "
            "corruption-order augmentation; 20-epoch fine-tuning."
        ),
        "detail": detail,
        "family": family,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporary = args.output_dir / f".multiseed_branches.{os.getpid()}.tmp"
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, args.output_dir / "multiseed_branches_summary.json")

    csv_path = args.output_dir / "multiseed_branches_summary.csv"
    temporary_csv = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_csv, csv_path)
    print("MULTISEED_BRANCH_SUMMARY_COMPLETE")


if __name__ == "__main__":
    main()
