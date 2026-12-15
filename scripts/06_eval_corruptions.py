#!/usr/bin/env python3
"""Evaluate YOLO/RT-DETR instances on VisDrone-C conditions.

For each condition, the script saves pycocotools-style results and per-image
detections. Completed conditions are skipped so interrupted runs can resume.
"""
import os
import sys
import json
import shutil
import argparse
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT.resolve()))

from ultralytics import RTDETR, YOLO
from ultralytics.nn.tasks import RTDETRDetectionModel
from utils.corruptions import load_config, get_all_condition_names
from utils.detection_store import save_detections
from utils.paths import DATA_ROOT, OUTPUT_ROOT, VISDRONE_C_ROOT

DATA_DIR = DATA_ROOT / "VisDrone"
CORRUPTION_DIR = VISDRONE_C_ROOT
OUTPUT_DIR = OUTPUT_ROOT / "results"
DETECTION_DIR = OUTPUT_DIR / "detections"
VAL_OUTPUT_DIR = OUTPUT_ROOT / "val_labels"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DETECTION_DIR.mkdir(parents=True, exist_ok=True)
VAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = ROOT / "configs" / "corruptions.yaml"

CLASS_NAMES = ['pedestrian', 'person', 'bicycle', 'car', 'van',
               'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']


def load_gt_yolo(label_path, img_w, img_h):
    """加载YOLO格式标注，转为像素坐标的[x1,y1,x2,y2,cls]"""
    boxes = []
    if not os.path.exists(label_path):
        return np.zeros((0, 5))
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            boxes.append([x1, y1, x2, y2, cls])
    return np.array(boxes) if boxes else np.zeros((0, 5))


def load_val_predictions(pred_dir, img_dir):
    """
    从 val 的 save_txt 输出读取检测框
    pred_dir: outputs/val_labels/<name>/labels/
    每行格式: cls cx cy w h conf（归一化坐标）
    返回: {image_id: [[x1,y1,x2,y2,score,class], ...]}
    """
    pred_dir = Path(pred_dir)
    img_dir = Path(img_dir)
    detections = {}

    img_files = sorted(img_dir.glob("*.jpg"))
    for img_path in img_files:
        img_id = img_path.stem
        pred_file = pred_dir / f"{img_id}.txt"

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        dets = []
        if pred_file.exists():
            with open(pred_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 6:
                        continue
                    cls = int(parts[0])
                    cx, cy, bw, bh, conf = map(float, parts[1:6])
                    x1 = (cx - bw / 2) * w
                    y1 = (cy - bh / 2) * h
                    x2 = (cx + bw / 2) * w
                    y2 = (cy + bh / 2) * h
                    dets.append([x1, y1, x2, y2, conf, cls])
        detections[img_id] = dets

    return detections


def evaluate_all_conditions(model_path, model_name, conditions=None, imgsz=640,
                             skip_detections=False, batch=16):
    """
    评估所有退化条件
    每个条件跑一次 val(save_txt=True)，同时得到 mAP 和检测框
    """
    print(f"\n加载模型: {model_path}")
    model = YOLO(str(model_path))
    model = RTDETR(str(model_path)) if isinstance(model.model, RTDETRDetectionModel) else model

    config = load_config(str(CONFIG_PATH))
    if conditions is None:
        conditions = ["clean"] + get_all_condition_names(config)

    # 断点续跑：加载已完成的整体结果
    out_path = OUTPUT_DIR / f"{model_name}_results.json"
    all_results = {}
    if out_path.exists():
        with open(out_path) as f:
            all_results = json.load(f)
        print(f"已加载 {len(all_results)} 个已完成条件（整体 mAP）")

    for cond in tqdm(conditions, desc=f"评估 {model_name}"):
        cond_dir = CORRUPTION_DIR / cond
        if not cond_dir.exists():
            print(f"  跳过 {cond}: 目录不存在")
            continue

        # 断点续跑检查
        overall_done = cond in all_results and "mAP50" in all_results[cond]
        det_path = DETECTION_DIR / f"{model_name}_{cond}.json"
        detections_done = det_path.exists()

        if overall_done and (detections_done or skip_detections):
            continue

        # 临时 yaml
        temp_yaml = DATA_DIR / f"temp_{cond}.yaml"
        yaml_content = f"""path: {CORRUPTION_DIR}
train: clean/images
val: {cond}/images
nc: 10
names: {CLASS_NAMES}
"""
        with open(temp_yaml, "w") as f:
            f.write(yaml_content)

        # val 输出目录（save_txt 的标签会写到 <project>/<name>/labels/）
        val_name = f"{model_name}_{cond}"
        val_output = VAL_OUTPUT_DIR / val_name
        val_pred_dir = val_output / "labels"

        # save_txt 是追加模式：若上次运行被强杀残留了旧标签文件，续跑时会把新旧标签
        # 混进同一个文件，污染检测框（mAP 不受影响，但 bootstrap 会用错数据）。
        # 因此每次 val 前先彻底清空该条件的输出目录，保证同源标签一定是本次生成的。
        if val_output.exists():
            shutil.rmtree(val_output, ignore_errors=True)

        try:
            # 一次 val 同时得到 mAP 和检测框（save_txt）
            results = model.val(
                data=str(temp_yaml),
                imgsz=imgsz,
                batch=batch,
                split="val",
                verbose=False,
                plots=False,
                workers=0,
                save_txt=True,
                save_conf=True,
                project=str(VAL_OUTPUT_DIR),
                name=val_name,
                exist_ok=True,
            )

            # 保存整体 mAP
            all_results[cond] = {
                "mAP50": float(results.box.map50),
                "mAP50_95": float(results.box.map),
                "precision": float(results.box.mp),
                "recall": float(results.box.mr),
            }
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=2)

            # 从 val 的 save_txt 输出收集检测框
            if not skip_detections and not detections_done:
                img_dir = cond_dir / "images"
                label_dir = cond_dir / "labels"

                if img_dir.exists() and label_dir.exists() and val_pred_dir.exists():
                    # 读取 val 预测的检测框（与 mAP 完全同源）
                    detections = load_val_predictions(val_pred_dir, img_dir)

                    # 读取 GT
                    image_ids = []
                    ground_truths = {}
                    for img_path in sorted(img_dir.glob("*.jpg")):
                        img = cv2.imread(str(img_path))
                        if img is None:
                            continue
                        h, w = img.shape[:2]
                        img_id = img_path.stem
                        image_ids.append(img_id)
                        gt = load_gt_yolo(label_dir / f"{img_id}.txt", w, h)
                        ground_truths[img_id] = gt.tolist()

                    # 确保 image_ids 和 detections 的 key 一致
                    detections = {k: detections.get(k, []) for k in image_ids}

                    save_detections(det_path, image_ids, detections, ground_truths)

        except Exception as e:
            print(f"  错误 {cond}: {e}")
            import traceback
            traceback.print_exc()
            if cond not in all_results:
                all_results[cond] = {"error": str(e)}
            # 把失败标记持久化，避免进程中断后丢失、下次续跑时无法识别
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=2)
        finally:
            if temp_yaml.exists():
                temp_yaml.unlink()
            # 清理 val 输出目录（检测框已保存到 JSON，不需要保留 txt）
            if val_output.exists():
                shutil.rmtree(val_output, ignore_errors=True)

    return all_results


def main():
    parser = argparse.ArgumentParser(description="退化条件评估（val save_txt 同源收集 v2.1）")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--name", type=str, default="yolo11n")
    parser.add_argument("--conditions", type=str, nargs="*", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--skip-detections", action="store_true",
                        help="只评估整体mAP，不保存原始检测框")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"错误：模型不存在 {model_path}")
        return

    results = evaluate_all_conditions(
        str(model_path), args.name,
        conditions=args.conditions,
        imgsz=args.imgsz,
        skip_detections=args.skip_detections,
        batch=args.batch,
    )

    if "clean" in results and "mAP50" in results["clean"]:
        clean_map = results["clean"]["mAP50"]
        print(f"\n=== {args.name} 摘要 ===")
        print(f"Clean mAP50: {clean_map:.4f}")
        deg_results = {k: v for k, v in results.items() if k != "clean" and "mAP50" in v}
        worst = sorted(deg_results.items(), key=lambda x: x[1]["mAP50"])[:5]
        print("最差5个退化:")
        for cond, m in worst:
            drop = (clean_map - m["mAP50"]) / clean_map * 100
            print(f"  {cond}: mAP50={m['mAP50']:.4f}, 下降={drop:.1f}%")

    print(f"\n整体结果: {OUTPUT_DIR / f'{args.name}_results.json'}")
    print(f"原始检测框: {DETECTION_DIR}/")


if __name__ == "__main__":
    main()
