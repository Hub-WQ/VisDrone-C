# -*- coding: utf-8 -*-
"""Fine-tune RT-DETR-L augmentation branches with the frozen protocol.

Training uses 20 epochs, input size 640, SGD lr0=0.001, batch size 4, seed 42,
and the same low-light/rain LUT renderer as the benchmark. Each training image
is corrupted with probability 0.5; corruption types and severity are controlled
by the selected branch.
"""
import os
import sys
import math
from pathlib import Path

import cv2
import numpy as np

# 显存碎片缓解：RT-DETR-L 在 24G 卡上 batch=8 时部分帧动态 query 尖峰会 OOM，
# 该环境变量必须在 CUDA 上下文建立前设置。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.corruptions import load_config, apply_single_corruption
from utils.paths import RUNS_ROOT, VISDRONE_DATASET_ROOT
from ultralytics import RTDETR
from ultralytics.data.dataset import YOLODataset
import ultralytics.data.build as ub

CONFIG = load_config(str(ROOT / "configs" / "corruptions.yaml"))
DATA_YAML = str(VISDRONE_DATASET_ROOT / "visdrone.yaml")
CKPT = str(RUNS_ROOT / "rtdetr_l_seed42" / "weights" / "best.pt")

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
            return img
        lvl = int(rng.randint(1, 3))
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
                    w, h = (min(math.ceil(w0 * r), self.imgsz),
                            min(math.ceil(h0 * r), self.imgsz))
                    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
            elif not (h0 == w0 == self.imgsz):
                im = cv2.resize(im, (self.imgsz, self.imgsz),
                                interpolation=cv2.INTER_LINEAR)
            if self.augment:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
                self.buffer.append(i)
                if 1 < len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    if self.cache != "ram":
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
            return im, (h0, w0), im.shape[:2]
        return self.ims[i], self.im_hw0[i], self.im_hw[i]


ub.YOLODataset = CorruptDataset


def main():
    for branch, key in BRANCHES.items():
        global _CORRUPT_FN
        _CORRUPT_FN = make_corrupt_fn(key)
        print(f"\n===== train {branch} (corrupt={key}) =====", flush=True)
        model = RTDETR(CKPT)
        model.train(
            data=DATA_YAML,
            epochs=20,
            imgsz=640,
            batch=4,
            optimizer="SGD",
            lr0=0.001,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            patience=0,
            seed=42,
            project=str(RUNS_ROOT),
            name=f"rtdetr_l_seed42_{branch}",
            exist_ok=True,
            plots=False,
            val=True,
        )
        print(f"[DONE] {branch}", flush=True)


if __name__ == "__main__":
    main()
