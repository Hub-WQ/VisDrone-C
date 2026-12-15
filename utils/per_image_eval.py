#!/usr/bin/env python3
"""
Per-image AP 计算与保存
用于 bootstrap 同步重采样：保存每张图的 AP，重采样时按图像索引重新计算 mAP

不依赖 ultralytics 内部 API，用 model.predict() + 自实现 AP 计算，可控可复现。
"""
import os
import cv2
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm


def load_gt_yolo(label_path, img_w, img_h):
    """加载 YOLO 格式标注，转为像素坐标的 [x1,y1,x2,y2,cls]"""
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


def iou(box1, box2):
    """计算两个框的 IoU，box=[x1,y1,x2,y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def calculate_ap_per_class(dets, gts, iou_thresh=0.5):
    """
    计算单类 AP（全点积分，COCO 风格）
    dets: [[x1,y1,x2,y2,conf], ...]
    gts: [[x1,y1,x2,y2], ...]
    返回: AP 值
    """
    if len(gts) == 0:
        return 0.0 if len(dets) > 0 else 1.0  # 无GT且无检测=1.0，无GT有检测=0.0
    if len(dets) == 0:
        return 0.0

    # 按 confidence 降序
    dets = dets[np.argsort(-dets[:, 4])]
    n_gt = len(gts)
    matched = np.zeros(n_gt, dtype=bool)
    tp = np.zeros(len(dets))
    fp = np.zeros(len(dets))

    for i, det in enumerate(dets):
        best_iou = 0
        best_j = -1
        for j, gt in enumerate(gts):
            if matched[j]:
                continue
            iou_val = iou(det[:4], gt)
            if iou_val > best_iou:
                best_iou = iou_val
                best_j = j
        if best_iou >= iou_thresh and best_j >= 0:
            tp[i] = 1
            matched[best_j] = True
        else:
            fp[i] = 1

    # 累积 TP/FP
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / n_gt
    precision = cum_tp / (cum_tp + cum_fp)

    # 全点积分 AP（COCO style：先做 precision 包络，再积分）
    # 从后往前取最大值
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])

    # 计算 AP：recall 变化点处的 precision 乘以 recall 增量
    ap = 0
    prev_recall = 0
    for i in range(len(recall)):
        if recall[i] > prev_recall:
            ap += precision[i] * (recall[i] - prev_recall)
            prev_recall = recall[i]
    return ap


def evaluate_per_image(model, img_dir, label_dir, imgsz=640, num_classes=10, conf=0.001):
    """
    逐图推理，计算每张图的 mAP@0.5（10类平均）
    返回: list of per-image mAP，以及 per-image per-class AP
    """
    img_dir = Path(img_dir)
    label_dir = Path(label_dir)
    img_files = sorted(img_dir.glob("*.jpg"))

    per_image_map = []
    per_image_class_ap = []  # 每张图的各类 AP

    for img_path in tqdm(img_files, desc="per-image eval", leave=False):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        # 推理
        results = model.predict(str(img_path), imgsz=imgsz, conf=conf, verbose=False)[0]
        dets = []
        if results.boxes is not None and len(results.boxes) > 0:
            boxes_xyxy = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            clses = results.boxes.cls.cpu().numpy().astype(int)
            for i in range(len(boxes_xyxy)):
                dets.append([*boxes_xyxy[i], confs[i], clses[i]])
        dets = np.array(dets) if dets else np.zeros((0, 6))

        # 加载 GT
        gt = load_gt_yolo(label_dir / (img_path.stem + ".txt"), w, h)

        # 逐类计算 AP
        class_aps = []
        for c in range(num_classes):
            dets_c = dets[dets[:, 5] == c][:, :5] if len(dets) > 0 else np.zeros((0, 5))
            gts_c = gt[gt[:, 4] == c][:, :4] if len(gt) > 0 else np.zeros((0, 4))
            ap = calculate_ap_per_class(dets_c, gts_c, iou_thresh=0.5)
            class_aps.append(ap)

        mean_ap = np.mean(class_aps)
        per_image_map.append(mean_ap)
        per_image_class_ap.append(class_aps)

    return np.array(per_image_map), np.array(per_image_class_ap)


def save_per_image(per_image_map, per_image_class_ap, output_path):
    """保存 per-image AP 到 JSON"""
    data = {
        "per_image_mAP50": per_image_map.tolist(),
        "per_image_class_AP50": per_image_class_ap.tolist(),
        "n_images": len(per_image_map),
        "mean_mAP50": float(np.mean(per_image_map)),
    }
    with open(output_path, "w") as f:
        json.dump(data, f)


def load_per_image(input_path):
    """加载 per-image AP"""
    with open(input_path) as f:
        data = json.load(f)
    return np.array(data["per_image_mAP50"]), np.array(data["per_image_class_AP50"])
