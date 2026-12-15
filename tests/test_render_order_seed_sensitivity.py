#!/usr/bin/env python3
"""Smoke-test deterministic component-shared renderer-seed replication."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

import _bootstrap  # noqa: F401
import render_order_seed_sensitivity as renderer
from utils.corruptions import load_config


def main() -> None:
    config = load_config(
        str(renderer.PROJECT / "configs" / "corruptions.yaml")
    )
    components = renderer.CASES["C6"]
    level = renderer.LEVEL_BY_CASE["C6"]
    seeds = [
        renderer.seed_for_component(component, level, 0)
        + renderer.SEED_STRIDE
        for component in components
    ]
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source_files = sorted((renderer.SOURCE / "images").glob("*.jpg"))
        if source_files:
            source = source_files[0]
        else:
            source = root / "synthetic.jpg"
            image = np.full((64, 64, 3), 120, dtype=np.uint8)
            image[20:44, 20:44] = 180
            if not cv2.imwrite(str(source), image):
                raise RuntimeError("failed to create synthetic source image")
        forward_path = root / "forward.jpg"
        reverse_path = root / "reverse.jpg"
        forward = renderer.render(
            renderer.RenderTask(
                source=str(source),
                output=str(forward_path),
                components=components,
                component_seeds=tuple(seeds),
                level=level,
                config=config,
            )
        )
        reverse = renderer.render(
            renderer.RenderTask(
                source=str(source),
                output=str(reverse_path),
                components=tuple(reversed(components)),
                component_seeds=tuple(reversed(seeds)),
                level=level,
                config=config,
            )
        )
        seed_f = {row["component"]: row["seed"] for row in forward["trace"]}
        seed_r = {row["component"]: row["seed"] for row in reverse["trace"]}
        assert seed_f == seed_r
        assert forward_path.is_file() and reverse_path.is_file()

        forward_again = renderer.render(
            renderer.RenderTask(
                source=str(source),
                output=str(forward_path),
                components=components,
                component_seeds=tuple(seeds),
                level=level,
                config=config,
            )
        )
        assert forward_again["sha256"] == forward["sha256"]
    print("ORDER_SEED_RENDER_SMOKE_OK")


if __name__ == "__main__":
    main()
