#!/usr/bin/env python3
"""Extract the official DroneVehicle test daylight RGB subset via HTTP ranges.

Official split:
- UA-CMDet filename_test.txt contains 8,980 DroneVehicle test image IDs.
- DroneVehicle-Night test contains 6,013 of those IDs.
- The pre-registered daylight/non-night subset is the exact complement
  (2,967 IDs), never a brightness threshold selected on evaluation outcomes.

Only RGB images and RGB XML annotations are downloaded. The remote Kaggle
archive is never saved in full.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import requests

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "vendor"))
from utils.paths import (
    DATA_ROOT,
    DRONEVEHICLE_DAY_ROOT,
)

from remotezip import RemoteZip

KAGGLE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "brendanalvey/visdrone-dronevehicle"
)
URL = KAGGLE_URL
ARCHIVE_PREFIX = "VisDrone-DroneVehicle/test"
DEFAULT_LIST = (
    DATA_ROOT
    / "manifests"
    / "external"
    / "DroneVehicle_day_test_filenames.txt"
)
DEFAULT_OUTPUT = DRONEVEHICLE_DAY_ROOT
MARKER = ".official_test_day_v1"
PRINT_LOCK = threading.Lock()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def extract_one(
    archive: RemoteZip,
    stem: str,
    image_dir: Path,
    annotation_dir: Path,
    force: bool,
) -> dict[str, object]:
    image_path = image_dir / f"{stem}.jpg"
    annotation_path = annotation_dir / f"{stem}.xml"
    if image_path.is_file() and annotation_path.is_file() and not force:
        image_data = image_path.read_bytes()
        annotation_data = annotation_path.read_bytes()
    else:
        image_entry = f"{ARCHIVE_PREFIX}/testimg/{stem}.jpg"
        annotation_entry = f"{ARCHIVE_PREFIX}/testlabel/{stem}.xml"
        with archive.open(image_entry) as handle:
            image_data = handle.read()
        with archive.open(annotation_entry) as handle:
            annotation_data = handle.read()
        atomic_write_bytes(image_path, image_data)
        atomic_write_bytes(annotation_path, annotation_data)

    image = cv2.imdecode(
        __import__("numpy").frombuffer(image_data, dtype="uint8"),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise RuntimeError(f"Unreadable JPEG: {stem}")
    root = ET.fromstring(annotation_data)
    if root.tag.lower() != "annotation":
        raise RuntimeError(f"Unexpected XML root for {stem}: {root.tag}")
    return {
        "stem": stem,
        "image_entry": f"{ARCHIVE_PREFIX}/testimg/{stem}.jpg",
        "annotation_entry": f"{ARCHIVE_PREFIX}/testlabel/{stem}.xml",
        "image_bytes": len(image_data),
        "annotation_bytes": len(annotation_data),
        "image_sha256": sha256_bytes(image_data),
        "annotation_sha256": sha256_bytes(annotation_data),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
    }


def worker(
    worker_id: int,
    stems: list[str],
    image_dir: Path,
    annotation_dir: Path,
    force: bool,
) -> list[dict[str, object]]:
    last_error: Exception | None = None
    time.sleep(worker_id * 3.0 + random.uniform(0.0, 1.0))
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) "
                "VisDroneC-Reproducibility/1.0"
            )
        }
    )
    for attempt in range(1, 5):
        try:
            records: list[dict[str, object]] = []
            with RemoteZip(
                URL,
                session=session,
                support_suffix_range=True,
                timeout=(30, 180),
            ) as archive:
                for index, stem in enumerate(stems, 1):
                    records.append(
                        extract_one(archive, stem, image_dir, annotation_dir, force)
                    )
                    if index % 25 == 0 or index == len(stems):
                        with PRINT_LOCK:
                            print(
                                f"worker={worker_id} {index}/{len(stems)} "
                                f"last={stem}",
                                flush=True,
                            )
            session.close()
            return records
        except Exception as error:  # noqa: BLE001 - full worker retry is intentional
            last_error = error
            with PRINT_LOCK:
                print(
                    f"worker={worker_id} attempt={attempt} failed={error!r}",
                    flush=True,
                )
            time.sleep(15 * attempt + random.uniform(0.0, 5.0))
    session.close()
    raise RuntimeError(f"worker {worker_id} failed after retries: {last_error!r}")


def partition(items: list[str], count: int) -> list[list[str]]:
    return [items[index::count] for index in range(count) if items[index::count]]


def main() -> None:
    global URL
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", type=Path, default=DEFAULT_LIST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--url-file", type=Path)
    args = parser.parse_args()

    if args.url_file:
        URL = args.url_file.read_text(encoding="ascii").strip()
        if not URL.startswith("https://"):
            raise SystemExit("--url-file must contain an HTTPS URL")

    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    stems = [
        Path(line.strip()).stem
        for line in args.list.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(stems) != len(set(stems)):
        raise SystemExit("Duplicate stems in daylight list")
    if any(not stem.isdigit() for stem in stems):
        raise SystemExit("Every daylight filename must be a numeric stem")
    if args.limit:
        stems = stems[: args.limit]
    if not stems:
        raise SystemExit("Empty daylight list")

    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / MARKER
    if not marker.exists():
        existing = [path for path in args.output.iterdir() if path.name != MARKER]
        if existing:
            raise SystemExit(
                f"Output root is non-empty and lacks the v1 marker: {args.output}"
            )
        marker.write_text(
            "DroneVehicle official test daylight/non-night RGB subset v1\n",
            encoding="utf-8",
        )

    image_dir = args.output / "images"
    annotation_dir = args.output / "annotations_xml"
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    partitions = partition(stems, args.workers)
    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=len(partitions)) as pool:
        futures = {
            pool.submit(
                worker,
                worker_id,
                part,
                image_dir,
                annotation_dir,
                args.force,
            ): worker_id
            for worker_id, part in enumerate(partitions)
        }
        for future in as_completed(futures):
            records.extend(future.result())
    records.sort(key=lambda row: str(row["stem"]))
    if len(records) != len(stems):
        raise RuntimeError(f"Extracted {len(records)} records for {len(stems)} stems")

    output_ids = sorted(path.stem for path in image_dir.glob("*.jpg"))
    annotation_ids = sorted(path.stem for path in annotation_dir.glob("*.xml"))
    if output_ids != sorted(stems) or annotation_ids != sorted(stems):
        raise RuntimeError("Output image/annotation IDs do not match the frozen list")

    manifest = {
        "schema_version": 1,
        "status": "complete",
        "source_archive_url": KAGGLE_URL,
        "source_archive_sha256_note": (
            "Kaggle API archive MD5 and ETag are recorded separately; "
            "individual member hashes are authoritative for this subset."
        ),
        "official_test_list": str(args.list),
        "official_test_count": 8980,
        "night_subset_count": 6013,
        "daylight_complement_count": len(stems),
        "selection_rule": (
            "Official UA-CMDet filename_test.txt minus every filename in the "
            "DroneVehicle-Night official test subset; no model outcomes used."
        ),
        "archive_prefix": ARCHIVE_PREFIX,
        "workers": args.workers,
        "elapsed_seconds": time.time() - started,
        "records": records,
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (args.output / "manifest.sha256").write_text(
        f"{manifest_sha}  manifest.json\n",
        encoding="utf-8",
    )
    print(
        f"EXTRACTION_COMPLETE images={len(output_ids)} "
        f"annotations={len(annotation_ids)} elapsed={time.time() - started:.1f}s "
        f"manifest_sha256={manifest_sha}",
        flush=True,
    )


if __name__ == "__main__":
    main()
