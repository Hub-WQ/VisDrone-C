#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train order-augmentation branches with controlled corruption ordering.

训练图以概率 0.5 施加退化、强度随机取 L1/L2，算子复用 utils.corruptions
（与基准同一套 LUT/雨纹）。5 支仅退化顺序不同：
  b1 只继续训练（无退化）；b2 只加雨；b3 只加暗化；b4 先暗化再加雨；b5 先加雨再暗化。
确定性设计：每图退化是否施加、取哪个强度、算子随机种子，均由图索引 i 决定（可复现，
即"固定 50% 子集被退化"；标准增强 mosaic/mixup 仍逐轮变化）。
验证（干净 val）仅在训练时监控；最终评测使用 scripts/06_eval_corruptions.py
在 clean/rain_L2/C2_L2/LL2_R2/C2_L3 上执行。
"""
import sys
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.corruptions import load_config, apply_single_corruption
from utils.paths import RUNS_ROOT, VISDRONE_DATASET_ROOT
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
import ultralytics.data.build as ub

CONFIG = load_config(str(ROOT / "configs/corruptions.yaml"))
DATA_YAML = str(VISDRONE_DATASET_ROOT / "visdrone.yaml")
CKPT = str(RUNS_ROOT / "yolo11n_seed42" / "weights" / "best.pt")

BRANCHES = {
    "b1_cont": None,
    "b2_rain": "rain",
    "b3_dim": "dim",
    "b4_dim_rain": "dim_rain",
    "b5_rain_dim": "rain_dim",
}

_CORRUPT_FN = None


def make_corrupt_fn(branch):
    if branch is None:
        return None

    def f(img, i):
        rng = np.random.RandomState(20260929 + i)
        if rng.rand() < 0.5:
            return img  # 50% 保持干净
        lvl = int(rng.randint(1, 3))  # L1 或 L2
        if branch == "rain":
            return apply_single_corruption(img, "rain", lvl, CONFIG, seed=i)
        if branch == "dim":
            return apply_single_corruption(img, "low_light", lvl, CONFIG, seed=i)
        if branch == "dim_rain":
            im = apply_single_corruption(img, "low_light", lvl, CONFIG, seed=i)
            return apply_single_corruption(im, "rain", lvl, CONFIG, seed=i + 1)
        if branch == "rain_dim":
            im = apply_single_corruption(img, "rain", lvl, CONFIG, seed=i)
            return apply_single_corruption(im, "low_light", lvl, CONFIG, seed=i + 1)
        return img

    return f


class CorruptDataset(YOLODataset):
    def load_image(self, i, rect_mode=True):
        im, f, fn = self.ims[i], self.im_files[i], self.npy_files[i]
        if im is None:
            if fn.exists():
                try:
                    im = np.load(fn)
                except Exception:
                    Path(fn).unlink(missing_ok=True)
                    im = cv2.imread(f)
            else:
                im = cv2.imread(f)
            if im is None:
                raise FileNotFoundError(f"Image Not Found {f}")
            if self.augment and _CORRUPT_FN is not None:
                im = _CORRUPT_FN(im, i)
            h0, w0 = im.shape[:2]
            if rect_mode:
                r = self.imgsz / max(h0, w0)
                if r != 1:
                    w, h = (min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz))
                    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
            elif not (h0 == w0 == self.imgsz):
                im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            if self.augment:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
                self.buffer.append(i)
                if 1 < len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    if self.cache != "ram":
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
            return im, (h0, w0), im.shape[:2]
        return self.ims[i], self.im_hw0[i], self.im_hw[i]


# 注入自定义 dataset 类（build_yolo_dataset 里引用的是模块级 YOLODataset 名）
ub.YOLODataset = CorruptDataset


def main():
    for branch, key in BRANCHES.items():
        global _CORRUPT_FN
        _CORRUPT_FN = make_corrupt_fn(key)
        print(f"\n===== 训练 {branch}（退化={key}）=====", flush=True)
        model = YOLO(CKPT)
        model.train(
            data=DATA_YAML,
            epochs=20,
            imgsz=640,
            batch=16,
            optimizer="SGD",
            lr0=0.001,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            patience=0,  # 禁早停，训满 20 epoch
            seed=42,
            project=str(RUNS_ROOT),
            name=f"yolo11n_seed42_{branch}",
            exist_ok=True,
            plots=False,
            val=True,
        )
        print(f"[DONE] {branch}", flush=True)


if __name__ == "__main__":
    main()
