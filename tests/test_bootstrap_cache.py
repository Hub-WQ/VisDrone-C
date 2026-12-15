#!/usr/bin/env python3
"""Verify that the published order bootstrap cache matches naive evaluation."""

from __future__ import annotations

import sys

import numpy as np

import _bootstrap  # noqa: F401

ORDER_CASES = _bootstrap.REPO_ROOT / "order_cases"
if str(ORDER_CASES) not in sys.path:
    sys.path.insert(0, str(ORDER_CASES))

from cached_boot import FastEval, fast_selfcheck, make_cache, selfcheck


def _synthetic_data():
    rng = np.random.RandomState(0)
    image_ids = [f"0000001_{index:03d}" for index in range(20)]
    blocks = [list(range(0, 10)), list(range(10, 20))]
    ground_truths = {}
    detections = {}
    for index, image_id in enumerate(image_ids):
        class_id = index % 10
        gt = np.array(
            [
                [10, 10, 50, 50, class_id],
                [60, 20, 95, 70, (class_id + 1) % 10],
            ],
            dtype=np.float64,
        )
        det = np.column_stack(
            [
                gt[:, :4],
                np.array([0.9, 0.5]) + rng.rand(2) * 0.05,
                np.array([class_id, (class_id + 1) % 10]),
            ]
        )
        if index % 4 == 0:
            det = np.vstack(
                [det, [[15, 15, 45, 45, 0.2, class_id]]]
            )
        ground_truths[image_id] = gt
        detections[image_id] = det
    return image_ids, blocks, detections, ground_truths


def test_bootstrap_cache_matches_naive() -> None:
    image_ids, blocks, detections, ground_truths = _synthetic_data()
    cache = make_cache(
        image_ids,
        detections,
        ground_truths,
        blocks,
    )
    assert selfcheck(
        cache,
        image_ids,
        detections,
        ground_truths,
        n_check=8,
    ) <= 1e-12
    fast = FastEval(cache, image_ids, ground_truths)
    assert fast_selfcheck(
        fast,
        image_ids,
        detections,
        ground_truths,
        n_check=8,
    ) <= 5e-6


if __name__ == "__main__":
    test_bootstrap_cache_matches_naive()
    print("BOOTSTRAP_CACHE_SELFCHECK_OK")
