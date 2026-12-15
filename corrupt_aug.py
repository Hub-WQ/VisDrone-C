# -*- coding: utf-8 -*-
"""MMDetection corruption transform used for the training-augmentation branch.

Each image is kept clean with probability 0.5; otherwise L1 or L2 corruption is
applied with equally probability using ``configs/corruptions.yaml``.
"""
from pathlib import Path

import numpy as np

from mmdet.registry import TRANSFORMS
from mmcv.transforms import BaseTransform

from utils.corruptions import load_config, apply_single_corruption

CONFIG = load_config(
    str(Path(__file__).resolve().parent / "configs" / "corruptions.yaml")
)


@TRANSFORMS.register_module()
class CorruptRainDim(BaseTransform):
    def __init__(self, branch):
        self.branch = branch

    def transform(self, results):
        if self.branch is None:
            return results
        img = results["img"]
        if "img_id" in results:
            iid = int(results["img_id"])
        else:
            iid = abs(hash(results["img_path"])) % (2 ** 32)
        rng = np.random.RandomState(20260929 + iid)
        if rng.rand() < 0.5:
            return results
        lvl = int(rng.randint(1, 3))
        if self.branch == "rain":
            img = apply_single_corruption(img, "rain", lvl, CONFIG, seed=iid)
        elif self.branch == "dim":
            img = apply_single_corruption(img, "low_light", lvl, CONFIG, seed=iid)
        elif self.branch == "dim_rain":
            img = apply_single_corruption(img, "low_light", lvl, CONFIG, seed=iid)
            img = apply_single_corruption(img, "rain", lvl, CONFIG, seed=iid + 1)
        elif self.branch == "rain_dim":
            img = apply_single_corruption(img, "rain", lvl, CONFIG, seed=iid)
            img = apply_single_corruption(img, "low_light", lvl, CONFIG, seed=iid + 1)
        results["img"] = img
        return results
