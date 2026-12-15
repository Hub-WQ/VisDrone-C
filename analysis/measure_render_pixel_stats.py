#!/usr/bin/env python3
"""Measure grayscale brightness/contrast for every controlled audit render."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    GENERATED_ROOT,
)
DRIVE = GENERATED_ROOT

import render_audit_grids as grids  # noqa: E402
import render_c2_alpha_grid as alpha  # noqa: E402
import render_c2_factor as factor  # noqa: E402
from utils.corruptions import load_config  # noqa: E402


def measure(task: tuple[str, str, str]) -> dict[str, float | str]:
    tag, condition, path_text = task
    image = cv2.imread(path_text, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unreadable image: {path_text}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float64)
    return {
        "tag": tag,
        "condition": condition,
        "image_id": Path(path_text).stem,
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
    }


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "p05": float(np.percentile(array, 5)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        default=DRIVE
        / "antiuav_outputs"
        / "v3_order_shared"
        / "render_pixel_stats.json",
    )
    args = parser.parse_args()
    config = load_config(str(PROJECT / "configs" / "corruptions.yaml"))
    roots = {
        "C1": DRIVE / "VisDrone-C-AuditGrids-v1" / "C1",
        "C3": DRIVE / "VisDrone-C-AuditGrids-v1" / "C3",
        "C6": DRIVE / "VisDrone-C-AuditGrids-v1" / "C6",
        "C2Factor": DRIVE / "VisDrone-C-C2Factor-v1",
        "C2Alpha": DRIVE / "VisDrone-C-C2Alpha-v1",
    }
    specs = {
        "C1": grids.condition_specs("C1", config),
        "C3": grids.condition_specs("C3", config),
        "C6": grids.condition_specs("C6", config),
        "C2Factor": factor.specs(),
        "C2Alpha": alpha.specs(),
    }

    tasks = []
    metadata = {}
    for tag, tag_specs in specs.items():
        for spec in tag_specs:
            condition = spec["condition"]
            image_dir = roots[tag] / condition / "images"
            images = sorted(image_dir.glob("*.jpg"))
            if len(images) != 548:
                raise RuntimeError(
                    f"{tag}/{condition}: expected 548 images, found {len(images)}"
                )
            metadata[(tag, condition)] = spec
            tasks.extend((tag, condition, str(path)) for path in images)

    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(measure, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if index % 5000 == 0 or index == len(tasks):
                print(f"measured {index}/{len(tasks)}", flush=True)
    records.sort(key=lambda row: (str(row["tag"]), str(row["condition"]), str(row["image_id"])))

    grouped = defaultdict(list)
    for row in records:
        grouped[(str(row["tag"]), str(row["condition"]))].append(row)
    condition_rows = []
    for key, rows in sorted(grouped.items()):
        spec = metadata[key]
        condition_rows.append(
            {
                "tag": key[0],
                "condition": key[1],
                "spec": spec,
                "n_images": len(rows),
                "brightness": summarize([float(row["brightness"]) for row in rows]),
                "contrast": summarize([float(row["contrast"]) for row in rows]),
            }
        )

    order_pair_rows = []
    canonical_order = {
        "C1": ("low_light", "fog"),
        "C3": ("motion_blur", "gaussian_noise"),
        "C6": ("rain", "motion_blur"),
    }
    for tag in ("C1", "C3", "C6"):
        groups = defaultdict(list)
        for spec in specs[tag]:
            if spec["role"] == "pair":
                key = tuple(sorted(zip(spec["components"], spec["levels"])))
                groups[key].append(spec)
        for key, group in sorted(groups.items()):
            forward = next(
                spec for spec in group
                if tuple(spec["components"]) == canonical_order[tag]
            )
            reverse = next(spec for spec in group if spec is not forward)
            frows = {
                str(row["image_id"]): row
                for row in grouped[(tag, forward["condition"])]
            }
            rrows = {
                str(row["image_id"]): row
                for row in grouped[(tag, reverse["condition"])]
            }
            ids = sorted(set(frows) & set(rrows))
            brightness_delta = [
                float(rrows[image_id]["brightness"])
                - float(frows[image_id]["brightness"])
                for image_id in ids
            ]
            contrast_delta = [
                float(rrows[image_id]["contrast"])
                - float(frows[image_id]["contrast"])
                for image_id in ids
            ]
            order_pair_rows.append(
                {
                    "tag": tag,
                    "components": list(forward["components"]),
                    "levels": list(forward["levels"]),
                    "forward": forward["condition"],
                    "reverse": reverse["condition"],
                    "n_images": len(ids),
                    "reverse_minus_forward_brightness": summarize(
                        brightness_delta
                    ),
                    "reverse_minus_forward_contrast": summarize(
                        contrast_delta
                    ),
                }
            )

    result = {
        "status": "complete",
        "n_conditions": len(condition_rows),
        "n_images": len(records),
        "conditions": condition_rows,
        "order_pairs": order_pair_rows,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
