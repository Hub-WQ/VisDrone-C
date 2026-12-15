#!/usr/bin/env python3
"""Generate the 94 base single and composite VisDrone-C conditions.

The 548 VisDrone-DET validation images are rendered deterministically with
fixed per-image seeds.
"""
import os
import sys
import cv2
import yaml
import json
import zlib
import numpy as np
from pathlib import Path
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# 添加项目路径
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT.resolve()))
from utils.corruptions import (
    load_config, apply_single_corruption, apply_composite_corruption,
    get_all_condition_names
)
from utils.paths import DATA_ROOT, OUTPUT_ROOT, VISDRONE_C_ROOT

DATA_DIR = DATA_ROOT / "VisDrone"
OUT_DIR = VISDRONE_C_ROOT
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = ROOT / "configs" / "corruptions.yaml"


def generate_condition(args):
    """Render one condition with a deterministic CRC32-derived seed."""
    condition_name, img_paths, config, seed_base, val_label_dir = args
    cond_dir = OUT_DIR / condition_name
    cond_dir.mkdir(parents=True, exist_ok=True)

    # 为退化条件创建 labels 软链（退化不改变标注，直接复用原始 val 的 labels）
    cond_label_link = cond_dir / "labels"
    if not cond_label_link.exists():
        cond_label_link.symlink_to(val_label_dir, target_is_directory=True)

    # 判断是单一退化还是组合退化
    if "_L" in condition_name:
        parts = condition_name.rsplit("_L", 1)
        ckey = parts[0]
        level = int(parts[1])
    else:
        return condition_name, 0

    # 稳定种子：zlib.crc32 不受 PYTHONHASHSEED 影响
    condition_seed = seed_base + (zlib.crc32(condition_name.encode()) & 0xffffffff) % 100000

    generated = 0
    for img_idx, img_path in enumerate(img_paths):
        out_path = cond_dir / img_path.name
        if out_path.exists():
            generated += 1
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        # 每张图一个固定种子（条件种子 + 图像索引），可复现
        seed = condition_seed + img_idx
        if ckey in config["single_corruptions"]:
            corrupted = apply_single_corruption(img, ckey, level, config, seed=seed)
        elif ckey in config["composite_corruptions"]:
            comp = config["composite_corruptions"][ckey]
            level_idx = comp["levels"].index(level) if level in comp["levels"] else 0
            corrupted = apply_composite_corruption(img, ckey, level_idx, config, seed=seed)
        else:
            continue
        cv2.imwrite(str(out_path), corrupted)
        generated += 1
    return condition_name, generated


def main():
    print("=" * 60)
    print("生成 VisDrone-C 退化数据集")
    print("=" * 60)

    config = load_config(str(CONFIG_PATH))
    conditions = get_all_condition_names(config)
    print(f"退化条件数: {len(conditions)}")

    # 读取验证集图像
    val_img_dir = DATA_DIR / "VisDrone2019-DET-val" / "images"
    if not val_img_dir.exists():
        print(f"错误：验证集目录不存在 {val_img_dir}")
        print("请先运行 01_download_visdrone.py 下载数据")
        return

    img_paths = sorted(val_img_dir.glob("*.jpg"))
    val_label_dir = DATA_DIR / "VisDrone2019-DET-val" / "labels"
    print(f"验证集图像: {len(img_paths)} 张")
    print(f"预计生成: {len(conditions) * len(img_paths)} 张图像")
    print(f"预计存储: ~{len(conditions) * len(img_paths) * 0.4 / 1024:.1f} GB")

    # 先生成干净图的软链接 + labels 软链（方便统一评估）
    clean_dir = OUT_DIR / "clean"
    clean_dir.mkdir(exist_ok=True)
    for img_path in img_paths:
        link_path = clean_dir / img_path.name
        if not link_path.exists():
            link_path.symlink_to(img_path)
    clean_label_link = clean_dir / "labels"
    if not clean_label_link.exists() and val_label_dir.exists():
        clean_label_link.symlink_to(val_label_dir, target_is_directory=True)

    # 多进程生成
    seed_base = config.get("seed_base", 42)
    tasks = [(c, img_paths, config, seed_base, val_label_dir) for c in conditions]

    print("\n开始生成（多进程）...")
    n_workers = min(cpu_count(), 8)
    with Pool(n_workers) as pool:
        results = list(tqdm(
            pool.imap_unordered(generate_condition, tasks),
            total=len(conditions),
            desc="退化生成"
        ))

    # 统计
    total = sum(r[1] for r in results)
    print(f"\n生成完成: {total} 张图像")
    print(f"输出目录: {OUT_DIR}")

    # 保存生成日志
    log = {
        "n_conditions": len(conditions),
        "n_images": len(img_paths),
        "total_generated": total,
        "conditions": conditions,
        "seed_base": seed_base,
    }
    log_path = OUTPUT_ROOT / "logs" / "corruption_generation_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"日志: {log_path}")

    # 抽样验证：检查每个退化类型的视觉效果
    print("\n抽样验证（每个退化类型取 L2 强度）...")
    sample_img = cv2.imread(str(img_paths[0]))
    for ckey in list(config["single_corruptions"].keys())[:5]:
        out = apply_single_corruption(sample_img, ckey, 2, config, seed=42)
        sample_path = OUTPUT_ROOT / "samples" / f"{ckey}_L2.jpg"
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sample_path), out)
    print(f"样例图保存到: {ROOT / 'outputs' / 'samples'}")


if __name__ == "__main__":
    main()
