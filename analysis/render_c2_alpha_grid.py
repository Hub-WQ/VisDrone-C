#!/usr/bin/env python3
"""Render one-dimensional and two-dimensional C2 near-rain parameter scans."""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "e1_phys_pack"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    GENERATED_ROOT,
    VISDRONE_C_ROOT,
)

import e1_render as R  # noqa: E402
from order_shared_render import atomic_write_jpeg, sha256_file  # noqa: E402

SOURCE = VISDRONE_C_ROOT
DEFAULT_OUTPUT = GENERATED_ROOT / "VisDrone-C-C2Alpha-v1"
GAMMA = 1.55
DROP_LENGTH = 17


@dataclass(frozen=True)
class AlphaTask:
    source: str
    output: str
    alpha: float
    streak: float
    seed: int


def render(task: AlphaTask) -> dict[str, Any]:
    image = cv2.imread(task.source, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unreadable image: {task.source}")
    background = R.gamma_u8(image, GAMMA).astype(np.float64)
    cover = R.rain_cover(
        image,
        DROP_LENGTH,
        np.random.RandomState(task.seed),
    )
    weight = task.alpha * cover
    output = np.clip(
        background * (1.0 - weight) + task.streak * weight,
        0,
        255,
    ).astype("uint8")
    output_path = Path(task.output)
    atomic_write_jpeg(output_path, output)
    mask = cover.max(axis=2) > 0
    streak_values = output[mask]
    return {
        "image_id": Path(task.source).stem,
        "sha256": sha256_file(output_path),
        "mean_brightness": float(output.mean()),
        "mean_contrast": float(output.std()),
        "coverage": float(mask.mean()),
        "streak_brightness": (
            float(streak_values.mean()) if streak_values.size else None
        ),
        "seed": task.seed,
    }


def parameter_pairs() -> list[tuple[float, float, str]]:
    pairs = []
    for alpha in np.round(np.arange(0.1, 1.01, 0.1), 1):
        pairs.append((float(alpha), 190.0, "alpha_axis"))
    for streak in (100.0, 130.0, 160.0, 190.0, 220.0, 255.0):
        pairs.append((0.6, streak, "streak_axis"))
    for alpha in (0.25, 0.5, 0.75, 1.0):
        for streak in (120.0, 160.0, 200.0, 240.0):
            pairs.append((float(alpha), float(streak), "grid"))
    # Keep the first occurrence of every (alpha, streak) point.
    unique = {}
    for pair in pairs:
        unique.setdefault((pair[0], pair[1]), pair)
    return list(unique.values())


def specs() -> list[dict[str, Any]]:
    rows = [
        {"condition": "clean", "kind": "clean", "alpha": None, "streak": None},
        {
            "condition": "CF_ll_L2",
            "kind": "low_light",
            "alpha": None,
            "streak": None,
        },
    ]
    for alpha, streak, axis in parameter_pairs():
        rows.append(
            {
                "condition": (
                    f"ALPHA_a{int(round(alpha * 100)):03d}_"
                    f"s{int(streak):03d}"
                ),
                "kind": "near",
                "axis": axis,
                "alpha": alpha,
                "streak": streak,
            }
        )
    return rows


def ensure_labels(condition_dir: Path, labels: Path) -> None:
    condition_dir.mkdir(parents=True, exist_ok=True)
    link = condition_dir / "labels"
    if link.is_symlink():
        if link.resolve() != labels.resolve():
            raise RuntimeError(f"Unexpected labels target: {link}")
    elif link.exists():
        raise RuntimeError(f"Labels path exists but is not a symlink: {link}")
    else:
        os.symlink(str(labels), str(link), target_is_directory=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    images = sorted((SOURCE / "clean" / "images").glob("*.jpg"))
    labels = SOURCE / "clean" / "labels"
    if len(images) != 548:
        raise RuntimeError(f"Expected 548 images, got {len(images)}")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "gamma": GAMMA,
        "drop_length": DROP_LENGTH,
        "source_images": len(images),
        "conditions": [],
    }
    base_seed = 42 + (
        zlib.crc32(b"rain_L2") & 0xFFFFFFFF
    ) % 100000
    for spec in specs():
        name = spec["condition"]
        condition_dir = args.output / name
        image_dir = condition_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        ensure_labels(condition_dir, labels)
        complete = len(list(image_dir.glob("*.jpg"))) == len(images)
        if complete and not args.force:
            print(f"SKIP {name}", flush=True)
            continue
        if args.force:
            for path in image_dir.glob("*.jpg"):
                path.unlink()
        records = []
        if spec["kind"] == "clean":
            for image in images:
                array = cv2.imread(str(image), cv2.IMREAD_COLOR)
                output_path = image_dir / image.name
                atomic_write_jpeg(output_path, array)
                records.append(
                    {
                        "image_id": image.stem,
                        "sha256": sha256_file(output_path),
                        "mean_brightness": float(array.mean()),
                        "mean_contrast": float(array.std()),
                        "coverage": 0.0,
                        "streak_brightness": None,
                        "seed": None,
                    }
                )
        elif spec["kind"] == "low_light":
            for image in images:
                array = cv2.imread(str(image), cv2.IMREAD_COLOR)
                output = R.gamma_u8(array, GAMMA)
                output_path = image_dir / image.name
                atomic_write_jpeg(output_path, output)
                records.append(
                    {
                        "image_id": image.stem,
                        "sha256": sha256_file(output_path),
                        "mean_brightness": float(output.mean()),
                        "mean_contrast": float(output.std()),
                        "coverage": 0.0,
                        "streak_brightness": None,
                        "seed": None,
                    }
                )
        else:
            tasks = [
                AlphaTask(
                    source=str(image),
                    output=str(image_dir / image.name),
                    alpha=float(spec["alpha"]),
                    streak=float(spec["streak"]),
                    seed=base_seed + index,
                )
                for index, image in enumerate(images)
            ]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(render, task) for task in tasks]
                for index, future in enumerate(as_completed(futures), 1):
                    records.append(future.result())
                    if index % 100 == 0 or index == len(tasks):
                        print(f"{name} {index}/{len(tasks)}", flush=True)
            records.sort(key=lambda row: row["image_id"])

        condition_record = {**spec, "n_images": len(images)}
        if records:
            for key in (
                "mean_brightness",
                "mean_contrast",
                "coverage",
                "streak_brightness",
            ):
                values = [
                    row[key] for row in records
                    if row[key] is not None
                ]
                condition_record[f"{key}_mean"] = float(np.mean(values))
        condition_record["records"] = records
        manifest["conditions"].append(condition_record)
        manifest_path = args.output / "alpha_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    manifest["status"] = "complete"
    manifest_path = args.output / "alpha_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (args.output / "alpha_manifest.sha256").write_text(
        f"{sha256_file(manifest_path)}  alpha_manifest.json\n",
        encoding="utf-8",
    )
    print(
        f"C2_ALPHA_RENDER_COMPLETE conditions={len(manifest['conditions'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
