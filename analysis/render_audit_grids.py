#!/usr/bin/env python3
"""Render C1/C3/C6 controlled audit grids with shared component fields."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    GENERATED_ROOT,
    VISDRONE_C_ROOT,
)

from order_shared_render import (  # noqa: E402
    atomic_write_jpeg,
    seed_for_component,
    sha256_file,
)
from utils.corruptions import apply_single_corruption, load_config  # noqa: E402

SOURCE = VISDRONE_C_ROOT
OUTPUT_ROOT = GENERATED_ROOT / "VisDrone-C-AuditGrids-v1"


@dataclass(frozen=True)
class GridTask:
    source: str
    output: str
    components: tuple[str, ...]
    levels: tuple[int, ...]
    image_index: int
    config: dict[str, Any]


def render_task(task: GridTask) -> dict[str, Any]:
    source = Path(task.source)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unreadable image: {source}")
    result = image
    trace = []
    for component, level in zip(task.components, task.levels):
        seed = seed_for_component(component, level, task.image_index)
        result = apply_single_corruption(
            result,
            component,
            level,
            task.config,
            seed=seed,
        )
        trace.append(
            {
                "component": component,
                "level": level,
                "seed": seed,
            }
        )
    output = Path(task.output)
    atomic_write_jpeg(output, result)
    return {
        "image_id": source.stem,
        "output_sha256": sha256_file(output),
        "trace": trace,
    }


def condition_specs(grid: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    specs = [
        {
            "condition": "clean",
            "role": "clean",
            "components": (),
            "levels": (),
            "order": (),
        }
    ]
    if grid == "C1":
        fog_levels = (1, 2, 3)
        low_levels = (1, 2, 3)
        for fog_level in fog_levels:
            for low_level in low_levels:
                specs.append(
                    {
                        "condition": f"C1G_fogL{fog_level}_llL{low_level}_LLF",
                        "role": "pair",
                        "components": ("low_light", "fog"),
                        "levels": (low_level, fog_level),
                        "order": ("low_light", "fog"),
                    }
                )
                specs.append(
                    {
                        "condition": f"C1G_fogL{fog_level}_llL{low_level}_FLL",
                        "role": "pair",
                        "components": ("fog", "low_light"),
                        "levels": (fog_level, low_level),
                        "order": ("fog", "low_light"),
                    }
                )
        for level in (1, 2, 3):
            specs.append(
                {
                    "condition": f"G_low_light_L{level}",
                    "role": "single",
                    "components": ("low_light",),
                    "levels": (level,),
                    "order": ("low_light",),
                }
            )
            specs.append(
                {
                    "condition": f"G_fog_L{level}",
                    "role": "single",
                    "components": ("fog",),
                    "levels": (level,),
                    "order": ("fog",),
                }
            )
    elif grid == "C3":
        blur_levels = (0, 2, 4)
        noise_levels = (0, 2, 4)
        for blur_level in blur_levels:
            for noise_level in noise_levels:
                specs.append(
                    {
                        "condition": f"C3G_blurL{blur_level}_noiseL{noise_level}_BN",
                        "role": "pair",
                        "components": ("motion_blur", "gaussian_noise"),
                        "levels": (blur_level, noise_level),
                        "order": ("motion_blur", "gaussian_noise"),
                    }
                )
                specs.append(
                    {
                        "condition": f"C3G_blurL{blur_level}_noiseL{noise_level}_NB",
                        "role": "pair",
                        "components": ("gaussian_noise", "motion_blur"),
                        "levels": (noise_level, blur_level),
                        "order": ("gaussian_noise", "motion_blur"),
                    }
                )
        for level in blur_levels:
            specs.append(
                {
                    "condition": f"G_motion_blur_L{level}",
                    "role": "single",
                    "components": ("motion_blur",),
                    "levels": (level,),
                    "order": ("motion_blur",),
                }
            )
        for level in noise_levels:
            specs.append(
                {
                    "condition": f"G_gaussian_noise_L{level}",
                    "role": "single",
                    "components": ("gaussian_noise",),
                    "levels": (level,),
                    "order": ("gaussian_noise",),
                }
            )
    elif grid == "C6":
        rain_levels = (1, 2, 3)
        blur_levels = (0, 2, 4)
        for rain_level in rain_levels:
            for blur_level in blur_levels:
                specs.append(
                    {
                        "condition": f"C6G_rainL{rain_level}_blurL{blur_level}_RB",
                        "role": "pair",
                        "components": ("rain", "motion_blur"),
                        "levels": (rain_level, blur_level),
                        "order": ("rain", "motion_blur"),
                    }
                )
                specs.append(
                    {
                        "condition": f"C6G_rainL{rain_level}_blurL{blur_level}_BR",
                        "role": "pair",
                        "components": ("motion_blur", "rain"),
                        "levels": (blur_level, rain_level),
                        "order": ("motion_blur", "rain"),
                    }
                )
        for level in rain_levels:
            specs.append(
                {
                    "condition": f"G_rain_L{level}",
                    "role": "single",
                    "components": ("rain",),
                    "levels": (level,),
                    "order": ("rain",),
                }
            )
        for level in blur_levels:
            specs.append(
                {
                    "condition": f"G_motion_blur_L{level}",
                    "role": "single",
                    "components": ("motion_blur",),
                    "levels": (level,),
                    "order": ("motion_blur",),
                }
            )
    else:
        raise ValueError(grid)
    if len(specs) != 25:
        raise AssertionError(f"{grid}: expected 25 conditions, got {len(specs)}")
    return specs


def ensure_label_link(condition_dir: Path, labels: Path) -> None:
    condition_dir.mkdir(parents=True, exist_ok=True)
    link = condition_dir / "labels"
    if link.is_symlink():
        if link.resolve() != labels.resolve():
            raise RuntimeError(f"Unexpected label target: {link}")
    elif link.exists():
        raise RuntimeError(f"Label path exists but is not a symlink: {link}")
    else:
        os.symlink(str(labels), str(link), target_is_directory=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", choices=["C1", "C3", "C6"], required=True)
    parser.add_argument("--root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config_path = PROJECT / "configs" / "corruptions.yaml"
    config = load_config(str(config_path))
    source_images = sorted((SOURCE / "clean" / "images").glob("*.jpg"))
    source_labels = SOURCE / "clean" / "labels"
    if len(source_images) != 548:
        raise RuntimeError(f"Expected 548 source images, got {len(source_images)}")
    specs = condition_specs(args.grid, config)
    output = args.root / args.grid
    output.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "grid": args.grid,
        "source_images": str(SOURCE / "clean" / "images"),
        "source_image_count": len(source_images),
        "source_labels": str(source_labels),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "renderer_path": str(Path(__file__).resolve()),
        "renderer_sha256": sha256_file(Path(__file__).resolve()),
        "seed_policy": (
            "component seed = 42 + crc32(component + '_L' + level) "
            "mod 100000 + zero-based image index"
        ),
        "conditions": [],
    }
    started = time.time()
    for condition_index, spec in enumerate(specs, 1):
        name = spec["condition"]
        condition_dir = output / name
        image_dir = condition_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        ensure_label_link(condition_dir, source_labels)
        complete = len(list(image_dir.glob("*.jpg"))) == len(source_images)
        if complete and not args.force:
            print(f"SKIP {name}", flush=True)
            manifest["conditions"].append({**spec, "condition": name, "status": "skipped"})
            continue
        if args.force:
            for path in image_dir.glob("*.jpg"):
                path.unlink()
        tasks = [
            GridTask(
                source=str(source),
                output=str(image_dir / source.name),
                components=tuple(spec["components"]),
                levels=tuple(spec["levels"]),
                image_index=index,
                config=config,
            )
            for index, source in enumerate(source_images)
        ]
        records = []
        condition_started = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(render_task, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), 1):
                records.append(future.result())
                if index % 100 == 0 or index == len(tasks):
                    print(
                        f"{name} {index}/{len(tasks)} "
                        f"elapsed={time.time() - condition_started:.0f}s",
                        flush=True,
                    )
        records.sort(key=lambda row: row["image_id"])
        if len(records) != len(source_images):
            raise RuntimeError(f"Incomplete render: {name}")
        manifest["conditions"].append(
            {
                **spec,
                "condition": name,
                "status": "complete",
                "n_images": len(records),
                "elapsed_seconds": time.time() - condition_started,
                "records": records,
            }
        )
        manifest["elapsed_seconds"] = time.time() - started
        manifest_path = output / "grid_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    manifest["status"] = "complete"
    manifest["elapsed_seconds"] = time.time() - started
    manifest_path = output / "grid_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output / "grid_manifest.sha256").write_text(
        f"{sha256_file(manifest_path)}  grid_manifest.json\n",
        encoding="utf-8",
    )
    print(
        f"GRID_COMPLETE grid={args.grid} conditions={len(specs)} "
        f"elapsed={time.time() - started:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
