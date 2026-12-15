#!/usr/bin/env python3
"""Perceptual-hash deduplication and train/validation leakage audit."""
import os
import sys
import cv2
import json
import imagehash
from PIL import Image
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT.resolve()))
from utils.paths import DATA_ROOT, OUTPUT_ROOT

DATA_DIR = DATA_ROOT / "VisDrone"
LOG_DIR = OUTPUT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# pHash 汉明距离阈值：<= threshold 视为重复
PHASH_THRESHOLD = 5


def compute_phash(img_path):
    """计算图像的 pHash（感知哈希）"""
    try:
        img = Image.open(img_path)
        return imagehash.phash(img)
    except Exception:
        return None


def dedup_split(split, threshold=PHASH_THRESHOLD):
    """对一个 split 内的图像去重"""
    img_dir = DATA_DIR / f"VisDrone2019-DET-{split}" / "images"
    if not img_dir.exists():
        print(f"  {split}: 目录不存在")
        return [], []

    img_files = sorted(img_dir.glob("*.jpg"))
    print(f"  {split}: 共 {len(img_files)} 张图像，计算 pHash...")

    hashes = {}
    for img_path in tqdm(img_files, desc=f"  pHash {split}"):
        h = compute_phash(img_path)
        if h is not None:
            hashes[img_path.name] = h

    # 找重复对
    duplicates = set()
    names = list(hashes.keys())
    for i in range(len(names)):
        if names[i] in duplicates:
            continue
        for j in range(i + 1, len(names)):
            if names[j] in duplicates:
                continue
            if hashes[names[i]] - hashes[names[j]] <= threshold:
                duplicates.add(names[j])  # 保留第一个，标记后续为重复

    unique = [n for n in names if n not in duplicates]
    print(f"  {split}: 唯一 {len(unique)}，重复 {len(duplicates)}")
    return unique, list(duplicates)


def check_cross_split_leak(train_unique, val_unique, threshold=PHASH_THRESHOLD):
    """检查训练集和验证集之间是否有重复（数据泄漏）"""
    train_dir = DATA_DIR / "VisDrone2019-DET-train" / "images"
    val_dir = DATA_DIR / "VisDrone2019-DET-val" / "images"

    print("  检查训练-验证交叉泄漏...")
    train_hashes = {}
    for name in tqdm(train_unique, desc="  训练集hash"):
        h = compute_phash(train_dir / name)
        if h:
            train_hashes[name] = h

    leak = []
    for name in tqdm(val_unique, desc="  验证集比对"):
        h = compute_phash(val_dir / name)
        if h is None:
            continue
        for tname, th in train_hashes.items():
            if h - th <= threshold:
                leak.append((name, tname))
                break

    print(f"  交叉泄漏: {len(leak)} 对")
    return leak


def main():
    print("=" * 60)
    print("pHash 去重（阈值: 汉明距离 <=", PHASH_THRESHOLD, "）")
    print("=" * 60)

    # 训练集去重
    train_unique, train_dup = dedup_split("train")
    # 验证集去重
    val_unique, val_dup = dedup_split("val")

    # 交叉泄漏检查
    leak = check_cross_split_leak(train_unique, val_unique)

    # 记录日志
    log = {
        "phash_threshold": PHASH_THRESHOLD,
        "train": {"total": len(train_unique) + len(train_dup), "unique": len(train_unique), "duplicates": train_dup},
        "val": {"total": len(val_unique) + len(val_dup), "unique": len(val_unique), "duplicates": val_dup},
        "cross_split_leak": leak,
    }
    log_path = LOG_DIR / "dedup_log.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print(f"\n去重日志已保存: {log_path}")

    # 如果有重复，生成干净的图像列表供后续使用
    if train_dup or val_dup or leak:
        print("\n⚠️  检测到重复/泄漏，建议：")
        print("  - 训练集重复：删除重复图像或标注")
        print("  - 交叉泄漏：从验证集中移除泄漏图像")
        print("  具体剔除列表见 dedup_log.json")
    else:
        print("\n✅ 未检测到重复或泄漏")

    print(f"\n最终：train={len(train_unique)}, val={len(val_unique)}")


if __name__ == "__main__":
    main()
