#!/usr/bin/env python3
"""Train the two missing YOLO11n seeds with the frozen seed42 protocol."""

from __future__ import annotations

import sys
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import (
    RUNS_ROOT,
)
DATA = PROJECT / "data" / "VisDrone" / "visdrone.yaml"
WEIGHTS = PROJECT / "yolo11n.pt"
PROJECT_OUTPUT = RUNS_ROOT

TRAIN_ARGS = {
    "data": str(DATA),
    "epochs": 80,
    "patience": 15,
    "batch": 16,
    "imgsz": 640,
    "save": True,
    "save_period": -1,
    "cache": False,
    "device": 0,
    "workers": 8,
    "pretrained": True,
    "optimizer": "SGD",
    "verbose": True,
    "deterministic": True,
    "single_cls": False,
    "rect": False,
    "cos_lr": False,
    "close_mosaic": 10,
    "amp": True,
    "fraction": 1.0,
    "profile": False,
    "multi_scale": False,
    "overlap_mask": True,
    "mask_ratio": 4,
    "dropout": 0.0,
    "val": True,
    "split": "val",
    "save_json": False,
    "conf": None,
    "iou": 0.7,
    "max_det": 300,
    "plots": True,
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "nbs": 64,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "bgr": 0.0,
    "mosaic": 1.0,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "copy_paste_mode": "flip",
    "auto_augment": "randaugment",
    "erasing": 0.4,
    "crop_fraction": 1.0,
}


def train_seed(seed: int) -> None:
    output = PROJECT_OUTPUT / f"yolo11n_seed{seed}"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output}")
    model = YOLO(str(WEIGHTS))
    print(f"TRAIN_START model=yolo11n seed={seed}", flush=True)
    model.train(
        **TRAIN_ARGS,
        seed=seed,
        project=str(PROJECT_OUTPUT),
        name=f"yolo11n_seed{seed}",
        exist_ok=False,
    )
    print(f"TRAIN_COMPLETE model=yolo11n seed={seed}", flush=True)


def main() -> None:
    for seed in (123, 456):
        train_seed(seed)


if __name__ == "__main__":
    main()
