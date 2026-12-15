#!/usr/bin/env python3
"""Train YOLO11n and YOLO11s instances used by VisDrone-C.

The protocol uses SGD with lr0=0.01, 80 epochs, batch size 16, input size 640,
patience 15, and COCO-pretrained initialization.
"""
import os
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT.resolve()))

from ultralytics import YOLO
from utils.paths import RUNS_ROOT, VISDRONE_DATASET_ROOT

DATA_YAML = VISDRONE_DATASET_ROOT / "visdrone.yaml"
RUNS_DIR = RUNS_ROOT


def train_yolo(model_size="n", seed=42, epochs=80):
    """
    训练 YOLOv11
    model_size: 'n' or 's'
    seed: 随机种子
    """
    model_name = f"yolo11{model_size}"
    print(f"\n{'='*60}")
    print(f"训练 {model_name} (seed={seed}, epochs={epochs})")
    print(f"{'='*60}")

    # 加载 COCO 预训练权重
    model = YOLO(f"{model_name}.pt")

    # 训练
    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=640,
        batch=16,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,  # 余弦退火最终学习率 = lr0 * lrf
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        patience=15,
        seed=seed,
        project=str(RUNS_DIR),
        name=f"{model_name}_seed{seed}",
        exist_ok=True,
        plots=True,
        save=True,
        val=True,
    )

    # 输出最终指标
    print(f"\n{model_name} seed={seed} 训练完成")
    print(f"Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"Best mAP50:95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
    return results


def main():
    parser = argparse.ArgumentParser(description="YOLOv11 训练")
    parser.add_argument("--model", type=str, default="n", choices=["n", "s"],
                        help="模型大小 n/s")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--epochs", type=int, default=80, help="训练轮数")
    parser.add_argument("--all-seeds", action="store_true",
                        help="YOLOv11s 训练3个种子 (42, 123, 456)")
    args = parser.parse_args()

    if not DATA_YAML.exists():
        print(f"错误：数据配置不存在 {DATA_YAML}")
        print("请先运行 01_download_visdrone.py")
        return

    if args.all_seeds and args.model == "s":
        # YOLOv11s 主力模型：3个种子
        for seed in [42, 123, 456]:
            train_yolo("s", seed=seed, epochs=args.epochs)
    else:
        train_yolo(args.model, seed=args.seed, epochs=args.epochs)

    print("\n=== 训练完成 ===")
    print(f"模型保存在: {RUNS_DIR}")


if __name__ == "__main__":
    main()
