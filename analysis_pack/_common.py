"""Shared per-image matching helpers for paired bootstrap analysis."""
import re

import numpy as np

from utils.detection_store import _box_iou_np, _match_predictions_ultralytics


def parse_condition(cond):
    if cond == 'clean':
        return 'clean', 0
    m = re.match(r'^C(\d+)_L(\d+)$', cond)
    if m:
        return f'C{m.group(1)}', int(m.group(2))
    m = re.match(r'^LL(\d+)_([FRN])(\d+)$', cond)
    if m:
        return f'LL{m.group(1)}_{m.group(2)}', int(m.group(3))
    m = re.match(r'^(.+)_L(\d+)$', cond)
    if m:
        return m.group(1), int(m.group(2))
    return cond, 0


def build_per_image_stats(image_ids, detections, ground_truths):
    """逐图做一次 IoU0.5 匹配，返回 (tp_list, conf_list, pred_cls_list, gt_cls_list)。

    与 q4_analyze 完全同构：bootstrap 重采样只做"同索引拼接 + AP"，避免每轮重复匹配。
    """
    tp_list, conf_list, pc_list, tc_list = [], [], [], []
    for img_id in image_ids:
        gts = ground_truths.get(str(img_id))
        dets = detections.get(str(img_id))
        gts = np.asarray(gts) if gts is not None and len(gts) else np.zeros((0, 5))
        dets = np.asarray(dets) if dets is not None and len(dets) else np.zeros((0, 6))
        gt_boxes = gts[:, :4].astype(np.float64)
        gt_cls = gts[:, 4].astype(np.int64)
        n_gt, n_det = gt_boxes.shape[0], dets.shape[0]
        if n_det == 0:
            tp_list.append(np.zeros((0, 1), dtype=bool))
            conf_list.append(np.zeros(0, dtype=np.float64))
            pc_list.append(np.zeros(0, dtype=np.int64))
            tc_list.append(gt_cls if n_gt else np.zeros(0, dtype=np.int64))
            continue
        det_boxes = dets[:, :4].astype(np.float64)
        det_conf = dets[:, 4].astype(np.float64)
        det_cls = dets[:, 5].astype(np.int64)
        iou = _box_iou_np(gt_boxes, det_boxes) if n_gt else np.zeros((0, n_det))
        tp = _match_predictions_ultralytics(det_cls, gt_cls, iou, 0.5)
        tp_list.append(tp[:, None])
        conf_list.append(det_conf)
        pc_list.append(det_cls)
        tc_list.append(gt_cls if n_gt else np.zeros(0, dtype=np.int64))
    return tp_list, conf_list, pc_list, tc_list


def map50_at(idx, tp_list, conf_list, pc_list, tc_list):
    """对重采样索引拼接逐图统计并算整体 mAP50（各类 AP@0.5 的均值）。"""
    from utils.detection_store import _ap_per_class_ultralytics
    if idx is None or len(idx) == 0:
        return 0.0
    tp = np.concatenate([tp_list[i] for i in idx], axis=0)
    conf = np.concatenate([conf_list[i] for i in idx])
    pc = np.concatenate([pc_list[i] for i in idx])
    tc = np.concatenate([tc_list[i] for i in idx])
    if tp.shape[0] == 0:
        return 0.0
    ap = _ap_per_class_ultralytics(tp, conf, pc, tc)
    return float(ap[:, 0].mean()) if ap.shape[0] else 0.0
