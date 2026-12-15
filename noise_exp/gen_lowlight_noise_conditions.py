#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成低光加噪敏感性实验的 3 个新条件（rain_L2 复用既有套件）。

从仓库根目录运行：python noise_exp/gen_lowlight_noise_conditions.py
输出：data/VisDrone-C/{lowlightn_L2, C2n_L2, revn_L2}/

确定性保证：
  - 暗化步骤 = 既有 low_light_L2 的实现与逐图种子（与套件逐位一致）；
  - 雨步骤   = 既有 rain_L2 的实现与逐图种子（与套件逐位一致）；
  - 噪声     = NOISE_SEED + 图像索引，σ(p) = NOISE_LEVEL × p（p 为暗化后的像素值）。
"""
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.corruptions import apply_single_corruption, load_config
from utils.paths import (
    OUTPUT_ROOT,
    VISDRONE_C_ROOT,
    VISDRONE_DATASET_ROOT,
)

CONFIG_PATH = ROOT / "configs" / "corruptions.yaml"
VAL_IMG_DIR = VISDRONE_DATASET_ROOT / "VisDrone2019-DET-val" / "images"
OUT_DIR = VISDRONE_C_ROOT
# 与既有套件保持一致的标注位置（取 rain_L2/labels 的解析目标）
VAL_LABEL_DIR = (OUT_DIR / "rain_L2" / "labels").resolve()

NOISE_SEED = 20260924
NOISE_LEVEL = 0.06
RAIN_COND = "rain_L2"
LOWLIGHT_COND = "low_light_L2"
NEW_CONDS = ["lowlightn_L2", "C2n_L2", "revn_L2"]


def cond_seed(name: str, seed_base: int) -> int:
    return seed_base + (zlib.crc32(name.encode()) & 0xFFFFFFFF) % 100000


def main() -> None:
    config = load_config(str(CONFIG_PATH))
    seed_base = int(config.get("seed_base", 42))
    img_paths = sorted(VAL_IMG_DIR.glob("*.jpg"))
    assert img_paths, f"验证集目录为空: {VAL_IMG_DIR}"
    assert VAL_LABEL_DIR.is_dir(), f"标注目录不存在: {VAL_LABEL_DIR}"

    rain_seed = cond_seed(RAIN_COND, seed_base)
    dim_seed = cond_seed(LOWLIGHT_COND, seed_base)

    for cond in NEW_CONDS:
        cond_dir = OUT_DIR / cond
        (cond_dir / "images").mkdir(parents=True, exist_ok=True)
        link = cond_dir / "labels"
        if not link.exists() and VAL_LABEL_DIR.exists():
            link.symlink_to(VAL_LABEL_DIR, target_is_directory=True)

    n = 0
    for idx, img_path in enumerate(img_paths):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        def dim(x: np.ndarray) -> np.ndarray:
            return apply_single_corruption(x, "low_light", 2, config, seed=dim_seed + idx)

        def rain(x: np.ndarray) -> np.ndarray:
            return apply_single_corruption(x, "rain", 2, config, seed=rain_seed + idx)

        def add_noise(x: np.ndarray) -> np.ndarray:
            rng = np.random.RandomState(NOISE_SEED + idx)
            sigma = NOISE_LEVEL * x.astype(np.float32)
            noise = rng.normal(0.0, 1.0, size=x.shape).astype(np.float32) * sigma
            return np.clip(np.round(x.astype(np.float32) + noise), 0, 255).astype(np.uint8)

        lowlightn = add_noise(dim(img))      # 低光′
        c2n = rain(lowlightn)                # C2′：先暗化+噪声，再雨
        revn = add_noise(dim(rain(img)))     # 反序′：先雨，再暗化+噪声

        for cond, out in zip(NEW_CONDS, [lowlightn, c2n, revn]):
            cv2.imwrite(str(OUT_DIR / cond / "images" / img_path.name), out)
        n += 1

    log = {
        "noise_seed": NOISE_SEED,
        "noise_level": NOISE_LEVEL,
        "noise_spec": "sigma(p) = NOISE_LEVEL * p, 作用在暗化后的像素值上",
        "rain_cond": RAIN_COND,
        "dim_cond": LOWLIGHT_COND,
        "conditions": NEW_CONDS,
        "n_images": n,
        "seed_base": seed_base,
    }
    log_path = OUTPUT_ROOT / "logs" / "lowlight_noise_exp_gen.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print(f"生成完成: {n} 张/条件，日志 {log_path}")


if __name__ == "__main__":
    main()
