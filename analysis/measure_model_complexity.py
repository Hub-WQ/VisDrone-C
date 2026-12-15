#!/usr/bin/env python3
"""Measure parameters and 640x640 forward complexity for the four models."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from mmdet.apis import init_detector
from mmdet.structures import DetDataSample
from ultralytics import RTDETR, YOLO
from ultralytics.utils.torch_utils import get_flops

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from utils.paths import (
    RUNS_ROOT,
    V3_OUTPUT_ROOT,
)
OUTPUT = Path(
    f"{V3_OUTPUT_ROOT}/"
    "model_complexity_640.json"
)


def main() -> None:
    result = {}
    for name, cls, weights in (
        (
            "yolo11n",
            YOLO,
            f"{RUNS_ROOT}/"
            "yolo11n_seed42/weights/best.pt",
        ),
        (
            "yolo11s_seed42",
            YOLO,
            f"{RUNS_ROOT}/"
            "yolo11s_seed42/weights/best.pt",
        ),
        (
            "rtdetr_l",
            RTDETR,
            f"{RUNS_ROOT}/"
            "rtdetr_l_seed42/weights/best.pt",
        ),
    ):
        model = cls(weights)
        model.fuse()
        layers = len(list(model.model.modules()))
        parameters = sum(parameter.numel() for parameter in model.model.parameters())
        gradients = sum(
            parameter.numel()
            for parameter in model.model.parameters()
            if parameter.requires_grad
        )
        gflops = float(get_flops(model.model, imgsz=640))
        result[name] = {
            "layers": int(layers),
            "parameters": int(parameters),
            "gradients": int(gradients),
            "gflops_640": float(gflops),
            "source": "Ultralytics model.info",
        }

    config = PROJECT / "frcnn" / "faster_rcnn_r50_fpn_visdrone.py"
    checkpoint = (
        f"{RUNS_ROOT}/faster_rcnn_r50_fpn_seed42_v2/"
        "best_coco_bbox_mAP_epoch_63.pth"
    )
    model = init_detector(str(config), checkpoint, device="cpu").eval()
    sample = DetDataSample()
    sample.set_metainfo(
        {
            "img_id": 0,
            "img_shape": (640, 640),
            "ori_shape": (640, 640),
            "scale_factor": (1.0, 1.0),
            "pad_shape": (640, 640),
        }
    )
    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=[ProfilerActivity.CPU],
        with_flops=True,
        profile_memory=False,
        record_shapes=False,
    ) as profiler:
        with torch.no_grad():
            model.test_step(
                {
                    "inputs": [torch.zeros((3, 640, 640), dtype=torch.float32)],
                    "data_samples": [sample],
                }
            )
    profiler_flops = sum(
        float(event.flops)
        for event in profiler.events()
        if getattr(event, "flops", 0.0)
    )
    result["faster_rcnn_r50_fpn_seed42"] = {
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "gflops_640": profiler_flops / 1e9,
        "source": (
            "torch.profiler with_flops=True on the full mmdet test_step; "
            "post-processing FLOPs not assigned by the profiler are excluded"
        ),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
