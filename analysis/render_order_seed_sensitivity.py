#!/usr/bin/env python3
"""Render two additional component-shared realizations for C2/C3/C6 L2."""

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

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    GENERATED_ROOT,
    VISDRONE_C_ROOT,
)

from order_shared_render import atomic_write_jpeg, seed_for_component, sha256_file  # noqa: E402
from utils.corruptions import apply_single_corruption, load_config  # noqa: E402

SOURCE = VISDRONE_C_ROOT / "clean"
DEFAULT_OUTPUT = GENERATED_ROOT / "VisDrone-C-OrderSeedSensitivity-v1"
CASES = {
    "C2": ("low_light", "rain"),
    "C3": ("motion_blur", "gaussian_noise"),
    "C6": ("rain", "motion_blur"),
}
LEVEL_BY_CASE = {"C2": 2, "C3": 2, "C6": 1}
VARIANTS = (1, 2)
SEED_STRIDE = 100_000


@dataclass(frozen=True)
class RenderTask:
    source: str
    output: str
    components: tuple[str, str]
    component_seeds: tuple[int, int]
    level: int
    config: dict[str, Any]


def render(task: RenderTask) -> dict[str, Any]:
    image = cv2.imread(task.source, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unreadable image: {task.source}")
    result = image
    trace = []
    for component, seed in zip(task.components, task.component_seeds):
        result = apply_single_corruption(
            result,
            component,
            task.level,
            task.config,
            seed=seed,
        )
        trace.append({"component": component, "seed": seed})
    output_path = Path(task.output)
    atomic_write_jpeg(output_path, result)
    return {
        "image_id": Path(task.source).stem,
        "sha256": sha256_file(output_path),
        "trace": trace,
    }


def condition_specs() -> list[dict]:
    specs = []
    for case, components in CASES.items():
        level = LEVEL_BY_CASE[case]
        for variant in VARIANTS:
            specs.append(
                {
                    "condition": f"{case}S{variant}_L{level}",
                    "case": case,
                    "variant": variant,
                    "level": level,
                    "direction": "forward",
                    "components": list(components),
                }
            )
            specs.append(
                {
                    "condition": f"{case}S{variant}R_L{level}",
                    "case": case,
                    "variant": variant,
                    "level": level,
                    "direction": "reverse",
                    "components": list(reversed(components)),
                }
            )
    return specs


def ensure_labels(condition_dir: Path, labels: Path) -> None:
    condition_dir.mkdir(parents=True, exist_ok=True)
    link = condition_dir / "labels"
    if link.is_symlink():
        if link.resolve() != labels.resolve():
            raise RuntimeError(f"Unexpected label target: {link}")
    elif link.exists():
        raise RuntimeError(f"Label path is not a symlink: {link}")
    else:
        os.symlink(str(labels), str(link), target_is_directory=True)


def atomic_json(path: Path, value) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    images = sorted((SOURCE / "images").glob("*.jpg"))
    labels = SOURCE / "labels"
    if len(images) != 548:
        raise RuntimeError(f"Expected 548 source images, got {len(images)}")
    args.output.mkdir(parents=True, exist_ok=True)
    config = load_config(str(PROJECT / "configs" / "corruptions.yaml"))
    manifest_path = args.output / "component_shared_manifest.json"
    existing_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"conditions": []}
    )
    existing_by_name = {
        row["condition"]: row for row in existing_manifest.get("conditions", [])
    }
    manifest = {
        "schema_version": 1,
        "status": "running",
        "source_images": str(SOURCE / "images"),
        "source_image_count": len(images),
        "levels": LEVEL_BY_CASE,
        "variants": list(VARIANTS),
        "seed_policy": (
            "base component seed plus variant*100000; both directions "
            "use identical component seeds"
        ),
        "conditions": [],
    }
    for spec in condition_specs():
        name = spec["condition"]
        condition_dir = args.output / name
        image_dir = condition_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        ensure_labels(condition_dir, labels)
        complete = len(list(image_dir.glob("*.jpg"))) == len(images)
        existing = existing_by_name.get(name)
        evidence_complete = bool(
            existing
            and existing.get("status") in {"complete", "skipped"}
            and existing.get("n_images") == len(images)
            and len(existing.get("records", [])) == len(images)
        )
        if complete and evidence_complete and not args.force:
            manifest["conditions"].append({**existing, "status": "skipped"})
            print(f"SKIP {name}", flush=True)
            continue
        if args.force or (complete and not evidence_complete):
            for path in image_dir.glob("*.jpg"):
                path.unlink()

        seed_by_base = {
            component: (
                seed_for_component(component, spec["level"], 0)
                + spec["variant"] * SEED_STRIDE
            )
            for component in CASES[spec["case"]]
        }

        tasks = []
        for image_index, image in enumerate(images):
            tasks.append(
                RenderTask(
                    source=str(image),
                    output=str(image_dir / image.name),
                    components=tuple(spec["components"]),
                    component_seeds=tuple(
                        seed_by_base[component] + image_index
                        for component in spec["components"]
                    ),
                    level=spec["level"],
                    config=config,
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
                "status": "complete",
                "n_images": len(records),
                "records": records,
            }
        )
        atomic_json(manifest_path, manifest)

    manifest["status"] = "complete"
    atomic_json(manifest_path, manifest)
    (args.output / "component_shared_manifest.sha256").write_text(
        f"{sha256_file(manifest_path)}  component_shared_manifest.json\n",
        encoding="utf-8",
    )
    print(f"ORDER_SEED_RENDER_COMPLETE conditions={len(manifest['conditions'])}")


if __name__ == "__main__":
    main()
