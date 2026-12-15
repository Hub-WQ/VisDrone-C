#!/usr/bin/env python3
"""Render paired composite orders with component-shared stochastic fields.

The legacy order experiments derived the random seed from the *condition
name*. Forward and reverse composites therefore used different rain fields,
noise fields, and so on. This renderer instead derives one seed per component,
severity, and source image. The only difference between a forward and reverse
pair is consequently the order in which the same operators are applied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from utils.paths import (
    GENERATED_ROOT,
    VISDRONE_C_ROOT,
)

from utils.corruptions import apply_single_corruption, load_config  # noqa: E402

DEFAULT_SOURCE = VISDRONE_C_ROOT
DEFAULT_ROOT = GENERATED_ROOT / "VisDrone-C-OrderShared-v1"
DEFAULT_CASES = ("C1", "C2", "C3", "C4", "C5", "C6", "C7")
DEFAULT_LEVELS = (1, 2, 3)
MARKER = ".component_shared_v1"
JPEG_QUALITY = 95
SEED_BASE = 42


@dataclass(frozen=True)
class RenderTask:
    source: str
    forward_out: str
    reverse_out: str
    components: tuple[str, ...]
    level: int
    image_index: int
    config: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_ids(names: list[str]) -> str:
    payload = "\n".join(names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def seed_for_component(component: str, level: int, image_index: int) -> int:
    """Mirror the legacy single-condition seed while sharing it across orders."""
    name = f"{component}_L{level}"
    base = SEED_BASE + (zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF) % 100000
    return base + image_index


def render_in_order(
    image: np.ndarray,
    components: tuple[str, ...],
    level: int,
    image_index: int,
    config: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    result = image.copy()
    trace: list[dict[str, Any]] = []
    for component in components:
        seed = seed_for_component(component, level, image_index)
        result = apply_single_corruption(
            result,
            component,
            level,
            config,
            seed=seed,
        )
        trace.append({"component": component, "seed": seed})
    return result, trace


def atomic_write_jpeg(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.jpg")
    ok = cv2.imwrite(
        str(tmp),
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
    )
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed: {tmp}")
    os.replace(tmp, path)


def render_task(task: RenderTask) -> dict[str, Any]:
    source = Path(task.source)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read source image: {source}")

    forward, forward_trace = render_in_order(
        image,
        task.components,
        task.level,
        task.image_index,
        task.config,
    )
    reverse, reverse_trace = render_in_order(
        image,
        tuple(reversed(task.components)),
        task.level,
        task.image_index,
        task.config,
    )

    forward_path = Path(task.forward_out)
    reverse_path = Path(task.reverse_out)
    atomic_write_jpeg(forward_path, forward)
    atomic_write_jpeg(reverse_path, reverse)

    f32 = forward.astype(np.float32)
    r32 = reverse.astype(np.float32)
    abs_diff = np.abs(f32 - r32)
    return {
        "image_id": source.stem,
        "source_sha256": sha256_file(source),
        "forward_sha256": sha256_file(forward_path),
        "reverse_sha256": sha256_file(reverse_path),
        "forward_trace": forward_trace,
        "reverse_trace": reverse_trace,
        "pair_mae": float(abs_diff.mean()),
        "pair_maxdiff": int(abs_diff.max()) if abs_diff.size else 0,
        "pair_changed_fraction": float(np.count_nonzero(abs_diff) / abs_diff.size),
    }


def ensure_marker(root: Path) -> None:
    marker = root / MARKER
    root.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        existing = [path for path in root.iterdir() if path.name != MARKER]
        if existing:
            raise SystemExit(
                "Refusing to use a non-empty root without the v1 marker: "
                f"{root}"
            )
        marker.write_text(
            "VisDrone-C component-shared order renderer v1\n",
            encoding="utf-8",
        )


def ensure_label_link(condition_dir: Path, label_source: Path) -> None:
    condition_dir.mkdir(parents=True, exist_ok=True)
    link = condition_dir / "labels"
    if link.is_symlink():
        if link.resolve() != label_source.resolve():
            raise RuntimeError(
                f"Unexpected label symlink target: {link} -> {link.resolve()}"
            )
        return
    if link.exists():
        raise RuntimeError(f"Labels path exists but is not a symlink: {link}")
    os.symlink(str(label_source), str(link), target_is_directory=True)


def condition_dirs(
    root: Path,
    case: str,
    level: int,
) -> tuple[Path, Path]:
    return root / f"{case}_L{level}" / "images", root / f"{case}R_L{level}" / "images"


def count_jpegs(directory: Path) -> int:
    return sum(1 for _ in directory.glob("*.jpg")) if directory.is_dir() else 0


def run_self_test(config: dict[str, Any]) -> None:
    rng = np.random.default_rng(20261112)
    image = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
    for case in DEFAULT_CASES:
        components = tuple(config["composite_corruptions"][case]["components"])
        for level in DEFAULT_LEVELS:
            forward_a, trace_fa = render_in_order(
                image, components, level, 7, config
            )
            forward_b, trace_fb = render_in_order(
                image, components, level, 7, config
            )
            reverse_a, trace_ra = render_in_order(
                image, tuple(reversed(components)), level, 7, config
            )
            reverse_b, trace_rb = render_in_order(
                image, tuple(reversed(components)), level, 7, config
            )
            if not np.array_equal(forward_a, forward_b):
                raise AssertionError(f"Non-deterministic forward render: {case} L{level}")
            if not np.array_equal(reverse_a, reverse_b):
                raise AssertionError(f"Non-deterministic reverse render: {case} L{level}")
            if trace_fa != trace_fb or trace_ra != trace_rb:
                raise AssertionError(f"Non-deterministic seed trace: {case} L{level}")
            seed_f = {
                row["component"]: row["seed"] for row in trace_fa
            }
            seed_r = {
                row["component"]: row["seed"] for row in trace_ra
            }
            if seed_f != seed_r:
                raise AssertionError(
                    f"Component seeds are not shared: {case} L{level}"
                )
            if forward_a.shape != image.shape or reverse_a.shape != image.shape:
                raise AssertionError(f"Shape changed: {case} L{level}")
            if forward_a.dtype != np.uint8 or reverse_a.dtype != np.uint8:
                raise AssertionError(f"Dtype changed: {case} L{level}")
    print("SELF_TEST_OK: deterministic and component seeds shared for C1-C7 L1-L3")


def parse_csv(value: str, cast: Any) -> list[Any]:
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--cases", default=",".join(DEFAULT_CASES))
    parser.add_argument("--levels", default="1,2,3")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test limit; 0 means all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    config_path = PROJECT / "configs" / "corruptions.yaml"
    config = load_config(str(config_path))
    if args.self_test:
        run_self_test(config)
        return

    cases = parse_csv(args.cases, str)
    levels = parse_csv(args.levels, int)
    unknown = [case for case in cases if case not in config["composite_corruptions"]]
    if unknown:
        raise SystemExit(f"Unknown composite cases: {unknown}")
    if any(level not in range(5) for level in levels):
        raise SystemExit(f"Severity levels must be in 0..4: {levels}")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

    source_images = args.source / "clean" / "images"
    source_labels = args.source / "clean" / "labels"
    if not source_images.is_dir() or not source_labels.is_dir():
        raise SystemExit(
            f"Source clean images/labels not found under {args.source}"
        )
    files = sorted(source_images.glob("*.jpg"))
    if not files:
        raise SystemExit(f"No source JPEGs found: {source_images}")
    if args.limit:
        files = files[: args.limit]
    names = [path.name for path in files]

    plan: list[dict[str, Any]] = []
    for case in cases:
        components = tuple(config["composite_corruptions"][case]["components"])
        for level in levels:
            forward_dir, reverse_dir = condition_dirs(args.root, case, level)
            plan.append(
                {
                    "case": case,
                    "level": level,
                    "components_forward": list(components),
                    "components_reverse": list(reversed(components)),
                    "forward_dir": str(forward_dir),
                    "reverse_dir": str(reverse_dir),
                }
            )
    print(json.dumps({"plan": plan, "n_source_images": len(files)}, indent=2))
    if args.dry_run:
        print("DRY_RUN_OK")
        return

    if args.root.resolve() == args.source.resolve():
        raise SystemExit("Output root must differ from source root")
    ensure_marker(args.root)

    started = time.time()
    manifest_path = args.root / "component_shared_manifest.json"
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_root": str(args.source.resolve()),
        "output_root": str(args.root.resolve()),
        "source_image_count": len(files),
        "source_ids_sha256": sha256_ids(names),
        "source_labels": str(source_labels.resolve()),
        "jpeg_quality": JPEG_QUALITY,
        "seed_policy": {
            "base": SEED_BASE,
            "formula": (
                "base + crc32(component + '_L' + severity) % 100000 "
                "+ zero_based_image_index"
            ),
            "guarantee": (
                "Both orders use identical operator parameters and identical "
                "component seeds; only application order differs."
            ),
        },
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "renderer_path": str(Path(__file__).resolve()),
        "renderer_sha256": sha256_file(Path(__file__).resolve()),
        "runtime": {
            "python": sys.version,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "conditions": [],
    }

    for item in plan:
        case = item["case"]
        level = item["level"]
        forward_dir = Path(item["forward_dir"])
        reverse_dir = Path(item["reverse_dir"])
        ensure_label_link(forward_dir.parent, source_labels)
        ensure_label_link(reverse_dir.parent, source_labels)

        complete = (
            count_jpegs(forward_dir) == len(files)
            and count_jpegs(reverse_dir) == len(files)
        )
        if complete and not args.force:
            print(f"SKIP {case} L{level}: complete", flush=True)
            manifest["conditions"].append(
                {
                    **item,
                    "status": "skipped_complete",
                    "n_images": len(files),
                    "records": [],
                }
            )
            continue

        if args.force:
            for directory in (forward_dir, reverse_dir):
                directory.mkdir(parents=True, exist_ok=True)
                for path in directory.glob("*.jpg"):
                    path.unlink()

        tasks: list[RenderTask] = []
        for index, source in enumerate(files):
            tasks.append(
                RenderTask(
                    source=str(source),
                    forward_out=str(forward_dir / source.name),
                    reverse_out=str(reverse_dir / source.name),
                    components=tuple(item["components_forward"]),
                    level=level,
                    image_index=index,
                    config=config,
                )
            )

        records: list[dict[str, Any]] = []
        condition_started = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(render_task, task): task for task in tasks}
            completed = 0
            for future in as_completed(futures):
                records.append(future.result())
                completed += 1
                if completed % 25 == 0 or completed == len(tasks):
                    print(
                        f"{case} L{level}: {completed}/{len(tasks)} pairs "
                        f"({time.time() - condition_started:.0f}s)",
                        flush=True,
                    )
        records.sort(key=lambda row: row["image_id"])
        if len(records) != len(files):
            raise RuntimeError(
                f"Incomplete render for {case} L{level}: "
                f"{len(records)} != {len(files)}"
            )
        pair_mae = np.asarray([row["pair_mae"] for row in records], dtype=np.float64)
        changed = np.asarray(
            [row["pair_changed_fraction"] for row in records],
            dtype=np.float64,
        )
        manifest["conditions"].append(
            {
                **item,
                "status": "complete",
                "n_images": len(records),
                "pair_mae_mean": float(pair_mae.mean()),
                "pair_mae_median": float(np.median(pair_mae)),
                "pair_mae_max": float(pair_mae.max()),
                "pair_changed_fraction_mean": float(changed.mean()),
                "records": records,
            }
        )
        manifest["elapsed_seconds"] = time.time() - started
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    manifest["status"] = "complete"
    manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest["elapsed_seconds"] = time.time() - started
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest_sha = sha256_file(manifest_path)
    (args.root / "component_shared_manifest.sha256").write_text(
        f"{manifest_sha}  component_shared_manifest.json\n",
        encoding="utf-8",
    )
    print(
        f"RENDER_COMPLETE conditions={len(plan)} elapsed={time.time() - started:.0f}s "
        f"manifest_sha256={manifest_sha}",
        flush=True,
    )


if __name__ == "__main__":
    main()
