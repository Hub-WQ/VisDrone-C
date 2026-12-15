#!/usr/bin/env python3
"""Compute per-frame dHash distances for RDDTS real-fog images."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import (
    ANALYSIS_OUTPUT_ROOT,
    HAZYDET_ROOT,
    VISDRONE_C_ROOT,
    VISDRONE_DATASET_ROOT,
)

import cv2
import numpy as np

VIS = VISDRONE_C_ROOT
HAZY = HAZYDET_ROOT
TRAIN = VISDRONE_DATASET_ROOT / "coco" / "train2017"
OUTPUT = Path(
    f"{ANALYSIS_OUTPUT_ROOT}/"
    "hazydet_real_leak_distances.json"
)


def dhash_bits(path: Path) -> np.ndarray | None:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    image = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    return (image[:, :8] > image[:, 1:]).astype(np.uint8).reshape(-1)


def collect(prefix: Path) -> dict[str, np.ndarray]:
    rows = {}
    for path in sorted(prefix.glob("*.jpg")):
        bits = dhash_bits(path)
        if bits is not None:
            rows[path.stem] = bits
    return rows


def min_hamming(
    query: np.ndarray,
    pool: np.ndarray,
) -> np.ndarray:
    output = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), 512):
        chunk = query[start : start + 512, None, :]
        output[start : start + 512] = (
            chunk != pool[None, :, :]
        ).sum(axis=2).min(axis=1)
    return output


def main() -> None:
    train = collect(TRAIN)
    val = collect(VIS / "clean" / "images")
    real = collect(HAZY / "RDDTS" / "images")
    frames = list(real)
    query = np.stack([real[frame] for frame in frames])
    train_pool = np.stack(list(train.values()))
    val_pool = np.stack(list(val.values()))
    d_train = min_hamming(query, train_pool)
    d_val = min_hamming(query, val_pool)
    rates = {}
    for threshold in (0, 1, 2, 4, 5, 10):
        rates[f"d_train_le{threshold}"] = int(
            np.sum(d_train <= threshold)
        )
        rates[f"d_val_le{threshold}"] = int(
            np.sum(d_val <= threshold)
        )
    result = {
        "status": "complete",
        "n_train": len(train),
        "n_val": len(val),
        "n_real": len(real),
        "rates": rates,
        "frames": frames,
        "d_train": d_train.tolist(),
        "d_val": d_val.tolist(),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(rates, indent=2))
    print(f"WROTE {OUTPUT}")


if __name__ == "__main__":
    main()
