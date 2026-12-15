#!/usr/bin/env python3
"""Structural test for block-size weighting sensitivity samplers."""

from __future__ import annotations

import numpy as np

import _bootstrap  # noqa: F401
import bootstrap_order_weighting_sensitivity as analysis


def main() -> None:
    blocks = [
        np.arange(0, 1, dtype=np.int64),
        np.arange(1, 5, dtype=np.int64),
        np.arange(5, 15, dtype=np.int64),
    ]
    allowed = set(range(15))
    for offset, (name, sampler) in enumerate(analysis.SCHEMES.items()):
        first = sampler(np.random.RandomState(42 + offset), blocks)
        second = sampler(np.random.RandomState(42 + offset), blocks)
        assert np.array_equal(first, second)
        assert first.size > 0
        assert set(first.tolist()).issubset(allowed)
        print(name, first.size)
    print("ORDER_WEIGHTING_SAMPLER_TEST_OK")


if __name__ == "__main__":
    main()
