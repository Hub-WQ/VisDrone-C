#!/usr/bin/env python3
"""Deterministically gzip external predictions after integrity verification."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def sha256_path(path: Path, *, decompress: bool = False) -> str:
    digest = hashlib.sha256()
    opener = gzip.open if decompress else open
    with opener(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def logical_name(path: Path) -> str:
    return path.name[:-3] if path.name.endswith(".gz") else path.name


def inspect_existing_gzip(path: Path) -> dict:
    with gzip.open(path, "rb") as handle:
        decompressed = handle.read()
    json.loads(decompressed)
    plain_sha = hashlib.sha256(decompressed).hexdigest()
    plain_bytes = len(decompressed)
    return {
        "plain_name": path.name[:-3],
        "gzip_name": path.name,
        "plain_sha256": plain_sha,
        "gzip_sha256": sha256_path(path),
        "plain_bytes": plain_bytes,
        "gzip_bytes": path.stat().st_size,
        "storage": "gzip-only-resumed",
    }


def compress_one(path: Path, *, keep_originals: bool) -> dict:
    compressed = path.with_name(f"{path.name}.gz")
    original_sha = sha256_path(path)
    original_bytes = path.stat().st_size
    if compressed.exists():
        compressed_sha = sha256_path(compressed)
        if sha256_path(compressed, decompress=True) != original_sha:
            raise RuntimeError(f"Existing gzip mismatch: {compressed}")
    else:
        temporary = compressed.with_name(f".{compressed.name}.{os.getpid()}.tmp")
        with path.open("rb") as source:
            with temporary.open("wb") as raw_target:
                with gzip.GzipFile(
                    filename="",
                    mode="wb",
                    fileobj=raw_target,
                    mtime=0,
                ) as gzip_target:
                    shutil.copyfileobj(source, gzip_target, 1024 * 1024)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        if sha256_path(temporary, decompress=True) != original_sha:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Gzip round-trip mismatch: {path}")
        with gzip.open(temporary, "rt", encoding="utf-8") as handle:
            json.load(handle)
        os.replace(temporary, compressed)
        compressed_sha = sha256_path(compressed)
    if not keep_originals:
        path.unlink()
    return {
        "plain_name": path.name,
        "gzip_name": compressed.name,
        "plain_sha256": original_sha,
        "gzip_sha256": compressed_sha,
        "plain_bytes": original_bytes,
        "gzip_bytes": compressed.stat().st_size,
        "storage": "gzip",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--keep-originals", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    files_by_name: dict[str, dict[str, Path]] = {}
    for path in sorted(
        list(args.root.glob("*.json")) + list(args.root.glob("*.json.gz"))
    ):
        name = logical_name(path)
        slot = "gz" if path.name.endswith(".gz") else "plain"
        if slot in files_by_name.setdefault(name, {}):
            raise RuntimeError(f"Duplicate {slot} prediction for {name}")
        files_by_name[name][slot] = path

    plain_files = [
        item["plain"]
        for item in files_by_name.values()
        if "plain" in item
    ]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                compress_one,
                item["plain"],
                keep_originals=args.keep_originals,
            ): path
            for name, item in files_by_name.items()
            if "plain" in item
            for path in [item.get("plain")]
        }
        for index, future in enumerate(as_completed(futures), 1):
            records.append(future.result())
            path = futures[future]
            print(f"compressed {index}/{len(plain_files)} {path.name}", flush=True)
    for name, item in sorted(files_by_name.items()):
        if "plain" not in item and "gz" in item:
            records.append(inspect_existing_gzip(item["gz"]))
            print(f"verified existing gzip {name}.gz", flush=True)
    records.sort(key=lambda row: row["plain_name"])
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = args.manifest.with_name(
        f".{args.manifest.name}.{os.getpid()}.tmp"
    )
    with temporary_manifest.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
            {
                "status": "complete",
                "root": str(args.root),
                "n_files": len(records),
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
            )
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_manifest, args.manifest)
    print(f"WROTE {args.manifest}")


if __name__ == "__main__":
    main()
