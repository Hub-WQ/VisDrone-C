"""Deterministic rendering primitives used by the C2 renderer audit.

These functions reproduce the low-light LUT, opaque rain renderer, and
soft-rain-coverage mask used in the frozen VisDrone-C audit.
"""

from __future__ import annotations

import cv2
import numpy as np


def gamma_u8(img, gamma):
    """Apply the same gamma LUT as ``utils.corruptions.apply_low_light``."""
    table = np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)]
    ).astype("uint8")
    return cv2.LUT(img, table)


def draw_rain(base, drop_length, rng):
    """Draw opaque rain streaks using a caller-supplied ``RandomState``."""
    rainy = base.astype(np.float32).copy()
    height, width = base.shape[:2]
    n_drops = int(height * width * 0.003)
    length = int(drop_length)
    for _ in range(n_drops):
        x = rng.randint(0, width)
        y = rng.randint(0, height - length)
        x_end = x + rng.randint(-2, 3)
        cv2.line(
            rainy,
            (x, y),
            (x_end, y + length),
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
    return np.clip(rainy, 0, 255).astype("uint8")


def rain_cover(img, drop, rng):
    """Return the anti-aliased rain geometry mask in ``[0, 1]``."""
    black = np.zeros_like(img)
    layer = draw_rain(black, drop, rng).astype(np.float64)
    return np.clip(layer / 200.0, 0.0, 1.0)
