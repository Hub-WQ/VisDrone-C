#!/usr/bin/env python3
"""Summarize measured brightness/contrast dose for external conditions."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

FAMILIES = (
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    conditions = [
        row["condition"]
        for row in csv.DictReader(args.core.open(encoding="utf-8-sig"))
    ]

    result = {}
    rows = []
    for dataset in ("UAVDT", "DroneVehicle"):
        metadata = {}
        root = args.predictions / dataset / "condition_metadata"
        for condition in conditions:
            rows_meta = json.loads(
                (root / f"{condition}.json").read_text(encoding="utf-8")
            )
            metadata[condition] = rows_meta
        clean = metadata["clean"]
        dataset_rows = []
        for condition in conditions:
            row = metadata[condition]
            dataset_rows.append(
                {
                    "dataset": dataset,
                    "condition": condition,
                    "role": row["role"],
                    "brightness_mean": row["brightness_mean"],
                    "brightness_delta_from_clean": (
                        row["brightness_mean"] - clean["brightness_mean"]
                    ),
                    "contrast_mean": row["contrast_mean"],
                    "contrast_delta_from_clean": (
                        row["contrast_mean"] - clean["contrast_mean"]
                    ),
                }
            )
        rows.extend(dataset_rows)
        family_dose = {}
        for family in FAMILIES:
            family_dose[family] = {}
            for level in (2, 4):
                condition = f"{family}_L{level}"
                row = metadata[condition]
                family_dose[family][f"L{level}"] = {
                    "brightness_mean": row["brightness_mean"],
                    "brightness_delta_vs_clean": (
                        row["brightness_mean"] - clean["brightness_mean"]
                    ),
                    "contrast_mean": row["contrast_mean"],
                    "contrast_delta_vs_clean": (
                        row["contrast_mean"] - clean["contrast_mean"]
                    ),
                }
        result[dataset] = {
            "clean": {
                "brightness_mean": clean["brightness_mean"],
                "contrast_mean": clean["contrast_mean"],
            },
            "family_dose": family_dose,
        }
    payload = {"status": "complete", "datasets": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, args.output)
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
