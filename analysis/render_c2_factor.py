#!/usr/bin/env python3
"""Render the C2 low-light x rain renderer/order factorial."""

from __future__ import annotations

import argparse
import json
import os
import sys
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
from utils.corruptions import load_config  # noqa: E402

SOURCE = VISDRONE_C_ROOT
DEFAULT_OUTPUT = GENERATED_ROOT / "VisDrone-C-C2Factor-v1"
LEVELS = (1, 2, 3)
NEAR_ALPHA = 0.6
NEAR_STREAK = 190.0
ADDITIVE_A = 205.0


@dataclass(frozen=True)
class FactorTask:
    source: str
    output: str
    renderer: str
    order: str
    level: int
    gamma: float
    drop_length: int
    seed: int


def u8(array: np.ndarray) -> np.ndarray:
    return np.clip(array, 0, 255).astype("uint8")


def render(task: FactorTask) -> dict[str, Any]:
    image = cv2.imread(task.source, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unreadable image: {task.source}")
    rng = np.random.RandomState(task.seed)
    if task.renderer == "clean":
        output = image
    elif task.renderer == "low_light":
        output = R.gamma_u8(image, task.gamma)
    elif task.renderer == "painted_rain":
        output = R.draw_rain(image, task.drop_length, rng)
    elif task.renderer == "additive_rain":
        cover = R.rain_cover(image, task.drop_length, rng)
        output = u8(image.astype(np.float64) + ADDITIVE_A * cover)
    elif task.renderer == "near_rain":
        cover = R.rain_cover(image, task.drop_length, rng)
        weight = NEAR_ALPHA * cover
        output = u8(
            image.astype(np.float64) * (1.0 - weight)
            + NEAR_STREAK * weight
        )
    elif task.renderer == "painted":
        if task.order == "LL_RAIN":
            output = R.draw_rain(
                R.gamma_u8(image, task.gamma),
                task.drop_length,
                rng,
            )
        else:
            output = R.gamma_u8(
                R.draw_rain(image, task.drop_length, rng),
                task.gamma,
            )
    elif task.renderer == "additive":
        cover = R.rain_cover(image, task.drop_length, rng)
        if task.order == "LL_RAIN":
            output = u8(
                R.gamma_u8(image, task.gamma).astype(np.float64)
                + ADDITIVE_A * cover
            )
        else:
            output = R.gamma_u8(
                u8(image.astype(np.float64) + ADDITIVE_A * cover),
                task.gamma,
            )
    elif task.renderer == "near":
        cover = R.rain_cover(image, task.drop_length, rng)
        weight = NEAR_ALPHA * cover
        if task.order == "LL_NEAR":
            background = R.gamma_u8(image, task.gamma).astype(np.float64)
            output = u8(
                background * (1.0 - weight) + NEAR_STREAK * weight
            )
        else:
            near_clean = u8(
                image.astype(np.float64) * (1.0 - weight)
                + NEAR_STREAK * weight
            )
            output = R.gamma_u8(near_clean, task.gamma)
    else:
        raise ValueError(task.renderer)

    output_path = Path(task.output)
    atomic_write_jpeg(output_path, output)
    return {
        "image_id": Path(task.source).stem,
        "sha256": sha256_file(output_path),
        "mean": float(output.mean()),
        "std": float(output.std()),
        "seed": task.seed,
    }


def specs() -> list[dict[str, Any]]:
    rows = [
        {
            "condition": "clean",
            "renderer": "clean",
            "order": None,
            "level": 0,
        }
    ]
    for level in LEVELS:
        rows.append(
            {
                "condition": f"CF_ll_L{level}",
                "renderer": "low_light",
                "order": None,
                "level": level,
            }
        )
    for renderer in ("painted", "additive", "near"):
        for level in LEVELS:
            rows.append(
                {
                    "condition": f"CF_{renderer}_rain_L{level}",
                    "renderer": f"{renderer}_rain",
                    "order": None,
                    "level": level,
                }
            )
            for order, suffix in (
                ("LL_RAIN", "LLR"),
                ("RAIN_LL", "RLL"),
                ("LL_NEAR", "LLN"),
                ("NEAR_LL", "NLL"),
            ):
                valid = (
                    (renderer in ("painted", "additive")
                     and order in ("LL_RAIN", "RAIN_LL"))
                    or (
                        renderer == "near"
                        and order in ("LL_NEAR", "NEAR_LL")
                    )
                )
                if not valid:
                    continue
                rows.append(
                    {
                        "condition": (
                            f"CF_{renderer}_L{level}_{suffix}"
                        ),
                        "renderer": renderer,
                        "order": order,
                        "level": level,
                    }
                )
    if len(rows) != 31:
        raise AssertionError(f"Expected 31 C2 factor cells, got {len(rows)}")
    return rows


def ensure_labels(condition_dir: Path, labels: Path) -> None:
    link = condition_dir / "labels"
    condition_dir.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() != labels.resolve():
            raise RuntimeError(f"Unexpected labels link: {link}")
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

    config = load_config(str(PROJECT / "configs" / "corruptions.yaml"))
    lowlight = config["single_corruptions"]["low_light"]["params"]["brightness"]
    rain = config["single_corruptions"]["rain"]["params"]["drop_length"]
    gamma_by_level = {
        level: float(1.0 + abs(lowlight[level]))
        for level in LEVELS
    }
    drop_by_level = {
        level: int(rain[level])
        for level in LEVELS
    }
    images = sorted((SOURCE / "clean" / "images").glob("*.jpg"))
    labels = SOURCE / "clean" / "labels"
    if len(images) != 548:
        raise RuntimeError(f"Expected 548 images, got {len(images)}")

    args.output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "source_images": len(images),
        "renderer_parameters": {
            "near_alpha": NEAR_ALPHA,
            "near_streak": NEAR_STREAK,
            "additive_A": ADDITIVE_A,
            "gamma_by_level": gamma_by_level,
            "rain_drop_by_level": drop_by_level,
        },
        "seed_policy": (
            "same rain geometry seed for all renderers and orders: "
            "42 + crc32('rain_L' + level) mod 100000 + image index"
        ),
        "conditions": [],
    }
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
        level = spec["level"]
        tasks = []
        for index, image in enumerate(images):
            seed = 42 + (
                __import__("zlib").crc32(f"rain_L{level}".encode())
                & 0xFFFFFFFF
            ) % 100000 + index
            tasks.append(
                FactorTask(
                    source=str(image),
                    output=str(image_dir / image.name),
                    renderer=spec["renderer"],
                    order=spec["order"],
                    level=level,
                    gamma=gamma_by_level.get(level, 1.0),
                    drop_length=drop_by_level.get(level, 0),
                    seed=seed,
                )
            )
        records = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(render, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), 1):
                records.append(future.result())
                if index % 100 == 0 or index == len(tasks):
                    print(f"{name} {index}/{len(tasks)}", flush=True)
        records.sort(key=lambda row: row["image_id"])
        manifest["conditions"].append(
            {
                **spec,
                "n_images": len(records),
                "mean_brightness": float(np.mean([r["mean"] for r in records])),
                "mean_contrast": float(np.mean([r["std"] for r in records])),
                "records": records,
            }
        )
        (args.output / "c2_factor_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    manifest["status"] = "complete"
    manifest_path = args.output / "c2_factor_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (args.output / "c2_factor_manifest.sha256").write_text(
        f"{sha256_file(manifest_path)}  c2_factor_manifest.json\n",
        encoding="utf-8",
    )
    print("C2_FACTOR_RENDER_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
