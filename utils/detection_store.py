#!/usr/bin/env python3
"""
逐图像原始检测框保存/加载 + COCO mAP@0.5 计算
用于 bootstrap 同步重采样：保存原始检测框(bbox+score+class)和GT，
重采样后在子集上重算 COCO mAP，保证点估计和 CI 语义一致。

重算算法逐行复刻 ultralytics 8.3.0 的 model.val()：
match_predictions(numpy 分支，IoU 降序贪心) + ap_per_class + compute_ap(101点插值)，
保证与 results.json 里 val 报告的 mAP50 一致（差异 ≤0.001）。
注意：不能改用 pycocotools COCOeval——它的匹配是按置信度降序贪心，
与 ultralytics 的 IoU 降序贪心在密集场景下会产生约 0.02 的系统性差异。
"""
import json
import os
from pathlib import Path

import numpy as np

def save_detections(output_path, image_ids, detections, ground_truths):
    """
    保存一个条件的逐图像检测结果和GT
    image_ids: 图像ID列表
    detections: {image_id: [[x1,y1,x2,y2,score,class], ...]}
    ground_truths: {image_id: [[x1,y1,x2,y2,class], ...]}
    """
    data = {
        "image_ids": image_ids,
        "detections": {str(k): v for k, v in detections.items()},
        "ground_truths": {str(k): v for k, v in ground_truths.items()},
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.tmp"
    )
    try:
        with temporary.open("w", encoding="utf-8") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, output_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def load_detections(input_path):
    """加载逐图像检测结果和GT"""
    with open(input_path) as f:
        data = json.load(f)
    image_ids = data["image_ids"]
    detections = {k: np.array(v) if v else np.zeros((0, 6)) for k, v in data["detections"].items()}
    ground_truths = {k: np.array(v) if v else np.zeros((0, 5)) for k, v in data["ground_truths"].items()}
    return image_ids, detections, ground_truths


def load_legacy_npz_detections(input_path):
    """Load the trusted legacy detection-only NPZ format.

    The legacy files contain image IDs, a flat N x 6 detection array, and an
    image-index vector, but no ground truth. Ground truth must be paired from
    a separately validated detection-store JSON for the same condition.
    """
    with np.load(input_path, allow_pickle=True) as data:
        missing = {"ids", "boxes", "img_idx"} - set(data.files)
        if missing:
            raise ValueError(f"Missing legacy NPZ keys: {sorted(missing)}")
        image_ids = [str(value) for value in data["ids"].tolist()]
        boxes = np.asarray(data["boxes"], dtype=np.float64)
        image_index = np.asarray(data["img_idx"], dtype=np.int64)
    if boxes.ndim != 2 or boxes.shape[1] != 6:
        raise ValueError(f"Expected boxes shape [N,6], got {boxes.shape}")
    if len(boxes) != len(image_index):
        raise ValueError("boxes and img_idx lengths differ")
    if not np.all(np.isfinite(boxes)):
        raise ValueError("Legacy NPZ boxes contain non-finite values")
    if image_index.size and (
        int(image_index.min()) < 0
        or int(image_index.max()) >= len(image_ids)
    ):
        raise ValueError("Legacy NPZ img_idx is out of range")
    detections = {str(image_id): [] for image_id in image_ids}
    for detection, index in zip(boxes, image_index):
        detections[str(image_ids[int(index)])].append(detection.tolist())
    detections = {
        key: np.asarray(value, dtype=np.float64)
        if value
        else np.zeros((0, 6), dtype=np.float64)
        for key, value in detections.items()
    }
    return image_ids, detections


# ================= 与 ultralytics 8.3.0 val 完全一致的 mAP@0.5 重算 =================
#
# 为什么不能用 pycocotools：
#   ultralytics 的 val 用 BaseValidator.match_predictions（按 IoU 降序贪心）逐图匹配，
#   而 pycocotools 的 COCOeval 按置信度降序贪心匹配。两者在密集场景（VisDrone 每图约
#   70 个目标）会产生不同的 TP/FP 划分，导致同一批检测框重算出不同 mAP（实测差约 0.02）。
#   因此这里逐行复刻 v8.3.0 的算法：match_predictions(numpy 分支) + ap_per_class + compute_ap，
#   保证重算结果与 results.json 里 model.val() 的 mAP50 一致（差异 ≤0.001）。


def _box_iou_np(gt_boxes, det_boxes):
    """
    计算两批框的两两 IoU，返回形状 (n_gt, n_det) 的矩阵。
    与 ultralytics.utils.metrics.box_iou 语义一致（gt 为行、det 为列）。
    """
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64)
    det_boxes = np.asarray(det_boxes, dtype=np.float64)
    n_gt, n_det = gt_boxes.shape[0], det_boxes.shape[0]
    if n_gt == 0 or n_det == 0:
        return np.zeros((n_gt, n_det))

    inter_x1 = np.maximum(gt_boxes[:, None, 0], det_boxes[None, :, 0])
    inter_y1 = np.maximum(gt_boxes[:, None, 1], det_boxes[None, :, 1])
    inter_x2 = np.minimum(gt_boxes[:, None, 2], det_boxes[None, :, 2])
    inter_y2 = np.minimum(gt_boxes[:, None, 3], det_boxes[None, :, 3])
    inter_w = np.clip(inter_x2 - inter_x1, 0.0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0.0, None)
    inter = inter_w * inter_h

    area_gt = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
    area_det = (det_boxes[:, 2] - det_boxes[:, 0]) * (det_boxes[:, 3] - det_boxes[:, 1])
    union = area_gt[:, None] + area_det[None, :] - inter + 1e-7  # 与 box_iou 的 eps 一致
    union = np.where(union > 0, union, 1.0)
    return inter / union


def _match_predictions_ultralytics(det_cls, gt_cls, iou, iou_threshold=0.5):
    """
    复刻 v8.3.0 BaseValidator.match_predictions 的 numpy 分支：
    对 IoU>=阈值的类别匹配对，按 IoU 降序贪心分配（每个检测框保留其 IoU 最高的 GT，
    每个 GT 保留其 IoU 最高的检测框）。返回形状 (n_det,) 的 bool 数组。
    """
    n_det = len(det_cls)
    correct = np.zeros(n_det, dtype=bool)
    if n_det == 0:
        return correct

    correct_class = gt_cls[:, None] == det_cls[None, :]
    iou = iou * correct_class  # 类别不匹配的置零，与原实现一致

    pairs = np.array(np.nonzero(iou >= iou_threshold)).T  # (K,2)：列0=gt索引，列1=det索引
    if pairs.shape[0] > 0:
        if pairs.shape[0] > 1:
            pairs = pairs[iou[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
            pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
            pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        correct[pairs[:, 1].astype(int)] = True
    return correct


def _compute_ap_101(recall, precision):
    """复刻 v8.3.0 metrics.compute_ap 的 101 点插值积分。"""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = np.trapz
    return float(trapezoid(np.interp(x, mrec, mpre), x))


def _ap_per_class_ultralytics(tp, conf, pred_cls, target_cls, eps=1e-16):
    """
    复刻 v8.3.0 metrics.ap_per_class + compute_ap（仅 IoU=0.5 一列）。
    tp 形状 (M,1)；返回形状 (n_class_with_gt, 1) 的 AP 矩阵。
    """
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]

    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]
    ap = np.zeros((nc, 1))

    for ci, c in enumerate(unique_classes):
        idx = pred_cls == c
        n_l = nt[ci]
        n_p = int(idx.sum())
        if n_p == 0 or n_l == 0:
            continue

        fpc = (1 - tp[idx]).cumsum(0)
        tpc = tp[idx].cumsum(0)
        recall = tpc / (n_l + eps)
        precision = tpc / (tpc + fpc)
        ap[ci, 0] = _compute_ap_101(recall[:, 0], precision[:, 0])

    return ap


def compute_map50_from_detections(image_ids, detections, ground_truths, num_classes=10):
    """
    从原始检测框和 GT 重算 mAP@0.5，算法与 ultralytics 8.3.0 的 model.val() 完全一致：
      1) 逐图 IoU 降序贪心匹配（match_predictions 的 numpy 分支）；
      2) 全图累积 tp/conf/pred_cls/target_cls 后按置信度降序；
      3) 101 点插值 AP（ap_per_class + compute_ap）；
      4) 对存在 GT 的类别求均值（无 GT 的类别剔除；有 GT 无预测的类别记 0 并计入均值）。

    num_classes 参数仅为保持向后兼容，实际类别由数据推导。
    """
    tp_list, conf_list, pred_cls_list, target_cls_list = [], [], [], []

    for img_id in image_ids:
        img_id = str(img_id)
        gts = ground_truths.get(img_id)
        dets = detections.get(img_id)
        gts = np.asarray(gts) if gts is not None and len(gts) else np.zeros((0, 5))
        dets = np.asarray(dets) if dets is not None and len(dets) else np.zeros((0, 6))

        gt_boxes = gts[:, :4].astype(np.float64)
        gt_cls = gts[:, 4].astype(np.int64)
        n_gt = gt_boxes.shape[0]
        n_det = dets.shape[0]

        if n_det == 0:
            # 与原实现一致：无预测但存在 GT 的图，GT 仍计入分母（降低 recall）
            if n_gt:
                target_cls_list.append(gt_cls)
            continue

        det_boxes = dets[:, :4].astype(np.float64)
        det_conf = dets[:, 4].astype(np.float64)
        det_cls = dets[:, 5].astype(np.int64)

        iou = _box_iou_np(gt_boxes, det_boxes) if n_gt else np.zeros((0, n_det))
        tp = _match_predictions_ultralytics(det_cls, gt_cls, iou, 0.5)

        tp_list.append(tp[:, None])  # (n_det, 1)
        conf_list.append(det_conf)
        pred_cls_list.append(det_cls)
        target_cls_list.append(gt_cls if n_gt else np.zeros(0, dtype=np.int64))

    if not tp_list:
        return 0.0

    tp = np.concatenate(tp_list, axis=0).astype(bool)
    conf = np.concatenate(conf_list, axis=0)
    pred_cls = np.concatenate(pred_cls_list, axis=0)
    target_cls = np.concatenate(target_cls_list, axis=0)

    if not tp.any():
        # 与原实现一致：stats["tp"].any() 为假时指标为 0
        return 0.0

    ap = _ap_per_class_ultralytics(tp, conf, pred_cls, target_cls)
    return float(ap[:, 0].mean()) if ap.shape[0] else 0.0


def bootstrap_map50(image_ids, detections, ground_truths, n_bootstrap=500, seed=42):
    """
    对图像索引有放回重采样，在子集上重算 COCO mAP@0.5
    返回 mAP 的 bootstrap 分布
    """
    rng = np.random.RandomState(seed)
    N = len(image_ids)
    map_values = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, N, size=N)
        sampled_ids = [image_ids[i] for i in idx]
        mAP = compute_map50_from_detections(sampled_ids, detections, ground_truths)
        map_values.append(mAP)
    return np.array(map_values)
