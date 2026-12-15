#!/usr/bin/env python3
"""Verify repository files against SHA256SUMS.txt."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if not MANIFEST.is_file():
        print(f"Missing checksum manifest: {MANIFEST}", file=sys.stderr)
        return 1
    errors = []
    count = 0
    for raw_line in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        expected, relative = line.split("  ", 1)
        target = ROOT / relative
        if not target.is_file():
            errors.append(f"missing: {relative}")
            continue
        actual = sha256_file(target)
        count += 1
        if actual != expected:
            errors.append(
                f"mismatch: {relative} expected={expected} actual={actual}"
            )
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(f"FAILED: {len(errors)} errors across {count} checked files")
        return 1
    print(f"OK: {count} files verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
