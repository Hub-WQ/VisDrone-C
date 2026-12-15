#!/usr/bin/env python3
"""Hash and decode every rendered audit image and verify condition inventories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.paths import (
    GENERATED_ROOT,
    V3_OUTPUT_ROOT,
    VISDRONE_C_ROOT,
)

import render_audit_grids as grids  # noqa: E402
import render_c2_alpha_grid as alpha  # noqa: E402
import render_c2_factor as factor  # noqa: E402
from utils.corruptions import load_config  # noqa: E402

SOURCE = VISDRONE_C_ROOT / "clean" / "images"
DRIVE = GENERATED_ROOT
OUTPUT = Path(
    f"{V3_OUTPUT_ROOT}/"
    "render_verification.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_output(task: tuple[str, str, str, str]) -> dict:
    source_text, output_text, source_sha, renderer = task
    source = Path(source_text)
    output = Path(output_text)
    image = cv2.imread(str(output), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unreadable rendered image: {output}")
    source_image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if source_image is None:
        raise RuntimeError(f"Unreadable source image: {source}")
    if image.shape != source_image.shape:
        raise RuntimeError(
            f"Shape mismatch: {output} {image.shape} vs {source.shape}"
        )
    return {
        "renderer": renderer,
        "image_id": source.stem,
        "source_sha256": source_sha,
        "output_sha256": sha256_file(output),
        "output_bytes": output.stat().st_size,
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    source_files = sorted(SOURCE.glob("*.jpg"))
    if len(source_files) != 548:
        raise RuntimeError(f"Expected 548 source images, got {len(source_files)}")
    source_names = {path.name for path in source_files}
    source_hashes = {
        path.stem: sha256_file(path)
        for path in source_files
    }
    config = load_config(str(PROJECT / "configs" / "corruptions.yaml"))

    roots: dict[str, list[Path]] = {
        "C1_grid": [DRIVE / "VisDrone-C-AuditGrids-v1" / "C1"],
        "C3_grid": [DRIVE / "VisDrone-C-AuditGrids-v1" / "C3"],
        "C6_grid": [DRIVE / "VisDrone-C-AuditGrids-v1" / "C6"],
        "C2_factor": [DRIVE / "VisDrone-C-C2Factor-v1"],
        "C2_alpha": [DRIVE / "VisDrone-C-C2Alpha-v1"],
    }
    expected: dict[str, list[str]] = {
        "C1_grid": [row["condition"] for row in grids.condition_specs("C1", config)],
        "C3_grid": [row["condition"] for row in grids.condition_specs("C3", config)],
        "C6_grid": [row["condition"] for row in grids.condition_specs("C6", config)],
        "C2_factor": [row["condition"] for row in factor.specs()],
        "C2_alpha": [row["condition"] for row in alpha.specs()],
    }

    tasks = []
    condition_rows = []
    expected_pairs = set()
    for renderer, root_list in roots.items():
        root = root_list[0]
        for condition in expected[renderer]:
            image_dir = root / condition / "images"
            all_files = sorted(image_dir.glob("*.jpg")) if image_dir.is_dir() else []
            temporary_files = [
                path for path in all_files
                if path.name.startswith(".")
            ]
            files = [
                path for path in all_files
                if not path.name.startswith(".")
            ]
            names = {path.name for path in files}
            missing = sorted(source_names - names)
            extra = sorted(names - source_names)
            label_link = root / condition / "labels"
            label_ok = (
                label_link.is_symlink()
                and label_link.resolve()
                == (DRIVE / "VisDrone-C" / "clean" / "labels").resolve()
            )
            status = (
                "complete"
                if (
                    len(files) == len(source_files)
                    and not missing
                    and not extra
                    and not temporary_files
                    and label_ok
                )
                else "error"
            )
            condition_rows.append(
                {
                    "renderer": renderer,
                    "condition": condition,
                    "n_images": len(files),
                    "missing": missing[:20],
                    "extra": extra[:20],
                    "n_missing": len(missing),
                    "n_extra": len(extra),
                    "temporary_files": [path.name for path in temporary_files],
                    "n_temporary_files": len(temporary_files),
                    "labels_ok": label_ok,
                    "status": status,
                }
            )
            for path in files:
                source = SOURCE / path.name
                expected_pairs.add((renderer, condition, path.name))
                tasks.append(
                    (
                        str(source),
                        str(path),
                        source_hashes[path.stem],
                        f"{renderer}/{condition}",
                    )
                )

    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(verify_output, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            if index % 2000 == 0 or index == len(tasks):
                print(f"verified {index}/{len(tasks)}", flush=True)
    records.sort(key=lambda row: (row["renderer"], row["image_id"]))
    errors = [row for row in condition_rows if row["status"] != "complete"]
    result = {
        "status": "complete" if not errors else "error",
        "n_conditions": len(condition_rows),
        "n_images_verified": len(records),
        "condition_errors": errors,
        "conditions": condition_rows,
        "records": records,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "n_conditions": result["n_conditions"],
                "n_images_verified": result["n_images_verified"],
                "condition_errors": errors,
                "sha256": sha256_file(OUTPUT),
            },
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
