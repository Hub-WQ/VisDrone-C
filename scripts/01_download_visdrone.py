#!/usr/bin/env python3
"""Convert a local VisDrone2019-DET download to YOLO format.

The official train and validation archives must be downloaded separately and
unpacked under ``data/VisDrone`` before running this script.
"""
import os
import sys
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# 项目根目录
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT.resolve()))
from utils.paths import DATA_ROOT

DATA_DIR = DATA_ROOT / "VisDrone"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# VisDrone2019-DET 官方类别编号（修正：原代码 7 个类别对错）
# 0=ignored, 1=pedestrian, 2=person, 3=bicycle, 4=car, 5=van,
# 6=truck, 7=tricycle, 8=awning-tricycle, 9=bus, 10=motor, 11=others
# 映射到 YOLO 的 0-9（排除 0=ignored 和 11=others）
VISDRONE_CLASSES = {
    1: "pedestrian",
    2: "person",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}
NUM_CLASSES = 10


def download_visdrone():
    """
    下载 VisDrone2019-DET
    官方渠道：https://github.com/VisDrone/VisDrone-Dataset
    国内推荐：百度网盘（GitHub README 中有链接）
    """
    print("=" * 60)
    print("VisDrone2019-DET 下载指南")
    print("=" * 60)
    print("""
请从以下渠道下载 VisDrone2019-DET（train + val）：

1. 官方 GitHub：https://github.com/VisDrone/VisDrone-Dataset
   - 找到 "VisDrone2019-DET" 部分
   - 下载 train 和 val 两个压缩包

2. 百度网盘（GitHub README 中有链接和提取码）

3. 直接链接（如可用）：
   - train: http://www.aiskyeye.com/ （需注册）

下载后解压到：
  data/VisDrone/VisDrone2019-DET-train/images/
  data/VisDrone/VisDrone2019-DET-train/annotations/
  data/VisDrone/VisDrone2019-DET-val/images/
  data/VisDrone/VisDrone2019-DET-val/annotations/
""")
    # 检查是否已下载
    train_img = DATA_DIR / "VisDrone2019-DET-train" / "images"
    val_img = DATA_DIR / "VisDrone2019-DET-val" / "images"
    if train_img.exists() and val_img.exists():
        n_train = len(list(train_img.glob("*.jpg")))
        n_val = len(list(val_img.glob("*.jpg")))
        print(f"检测到已下载：train={n_train}, val={n_val}")
        if n_train > 6000 and n_val > 500:
            print("数据完整，跳过下载")
            return True
    print("请手动下载后重新运行此脚本进行格式转换")
    return False


def convert_to_yolo(split):
    """将 VisDrone 标注转换为 YOLO 格式"""
    img_dir = DATA_DIR / f"VisDrone2019-DET-{split}" / "images"
    ann_dir = DATA_DIR / f"VisDrone2019-DET-{split}" / "annotations"
    yolo_label_dir = DATA_DIR / f"VisDrone2019-DET-{split}" / "labels"
    yolo_label_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        print(f"  {split}: 图像目录不存在，跳过")
        return 0

    img_files = sorted(img_dir.glob("*.jpg"))
    converted = 0
    for img_path in tqdm(img_files, desc=f"转换 {split}"):
        ann_path = ann_dir / (img_path.stem + ".txt")
        if not ann_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        yolo_lines = []
        with open(ann_path, "r") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                x, y, bw, bh = map(int, parts[:4])
                cat = int(parts[5])
                if cat == 0 or cat == 11:  # 忽略 ignored 和 others
                    continue
                if bw <= 0 or bh <= 0:
                    continue
                # 映射类别 1-10 -> 0-9
                cls = cat - 1
                cx = (x + bw / 2) / w
                cy = (y + bh / 2) / h
                wn = bw / w
                hn = bh / h
                yolo_lines.append(f"{cls} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}")

        with open(yolo_label_dir / (img_path.stem + ".txt"), "w") as f:
            f.write("\n".join(yolo_lines))
        converted += 1
    return converted


def create_yaml():
    """创建 YOLO 训练用的 data.yaml"""
    yaml_path = DATA_DIR / "visdrone.yaml"
    content = f"""path: {DATA_DIR.absolute()}
train: VisDrone2019-DET-train/images
val: VisDrone2019-DET-val/images

nc: {NUM_CLASSES}
names: {list(VISDRONE_CLASSES.values())}
"""
    with open(yaml_path, "w") as f:
        f.write(content)
    print(f"已创建: {yaml_path}")
    return yaml_path


def main():
    print("步骤1：下载 VisDrone2019-DET")
    if not download_visdrone():
        print("\n下载完成后重新运行此脚本")
        return

    print("\n步骤2：转换为 YOLO 格式")
    n_train = convert_to_yolo("train")
    n_val = convert_to_yolo("val")
    print(f"转换完成：train={n_train}, val={n_val}")

    print("\n步骤3：创建 data.yaml")
    create_yaml()

    print("\n=== 数据准备完成 ===")
    print(f"训练集图像: {len(list((DATA_DIR/'VisDrone2019-DET-train'/'images').glob('*.jpg')))}")
    print(f"验证集图像: {len(list((DATA_DIR/'VisDrone2019-DET-val'/'images').glob('*.jpg')))}")
    print(f"类别数: {NUM_CLASSES}")


if __name__ == "__main__":
    main()
