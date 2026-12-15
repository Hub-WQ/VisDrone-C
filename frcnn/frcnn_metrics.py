#!/usr/bin/env python3
"""ultralytics 8.3.0 val 指标复刻（多 IoU 阈值版）

为什么不用 pycocotools：
  ultralytics val 用"逐图按 IoU 降序贪心匹配"，pycocotools 用"按置信度降序贪心"，
  密集场景（VisDrone 每图约 70 个目标）下两者系统性相差约 0.02。
  项目内 utils/detection_store.py 的 mAP50 就是本文件的 1 阈值特例，
  frcnn_selfcheck.py 会对两者做逐值一致性断言。

输出键：
  mAP50    = 各类 AP@IoU=0.5 的均值（含"有 GT 无预测"的 0 值类别）
  mAP50_95 = 各类 x 10 个 IoU 阈值(0.5:0.05:0.95) AP 的均值
  mp / mr  = 最大 F1 处的 precision / recall（信息性指标；未加 ultralytics 的
             0.1 smooth，与 val 日志的 P/R 允许有微小出入，不参与任何下游分析）
"""
import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
_EPS = 1e-16


def _box_iou_np(gt_boxes, det_boxes):
    """(n_gt, n_det) 的 IoU 矩阵，与 ultralytics.utils.metrics.box_iou 语义一致。"""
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
    union = area_gt[:, None] + area_det[None, :] - inter + 1e-7
    union = np.where(union > 0, union, 1.0)
    return inter / union


def _match_matrix(det_cls, gt_cls, iou, thresholds):
    """复刻 v8.3.0 match_predictions 的 numpy 分支，输出 (n_det, n_thr) 布尔矩阵。"""
    n_det = len(det_cls)
    correct = np.zeros((n_det, len(thresholds)), dtype=bool)
    if n_det == 0:
        return correct

    correct_class = gt_cls[:, None] == det_cls[None, :]
    iou = iou * correct_class
    for i, thr in enumerate(thresholds):
        pairs = np.array(np.nonzero(iou >= thr)).T
        if pairs.shape[0] == 0:
            continue
        if pairs.shape[0] > 1:
            pairs = pairs[iou[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
            pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
            pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        correct[pairs[:, 1].astype(int), i] = True
    return correct


def _compute_ap_101(recall, precision):
    """复刻 v8.3.0 compute_ap 的 101 点插值积分。"""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = np.trapz
    return float(trapezoid(np.interp(x, mrec, mpre), x))


def _ap_per_class(tp, conf, pred_cls, target_cls):
    """复刻 v8.3.0 ap_per_class 的 AP/P/R 计算（不画曲线、不做 smooth）。"""
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]

    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]
    n_thr = tp.shape[1]
    ap = np.zeros((nc, n_thr))
    x = np.linspace(0, 1, 1000)
    p_curve = np.zeros((nc, 1000))
    r_curve = np.zeros((nc, 1000))

    for ci, c in enumerate(unique_classes):
        idx = pred_cls == c
        n_l = nt[ci]
        n_p = int(idx.sum())
        if n_p == 0 or n_l == 0:
            continue

        fpc = (1 - tp[idx]).cumsum(0)
        tpc = tp[idx].cumsum(0)
        recall = tpc / (n_l + _EPS)
        precision = tpc / (tpc + fpc)
        r_curve[ci] = np.interp(-x, -conf[idx], recall[:, 0], left=0)
        p_curve[ci] = np.interp(-x, -conf[idx], precision[:, 0], left=1)
        for j in range(n_thr):
            ap[ci, j] = _compute_ap_101(recall[:, j], precision[:, j])

    f1 = 2 * p_curve * r_curve / (p_curve + r_curve + _EPS)
    i_f1 = int(f1.mean(0).argmax())
    p = p_curve[:, i_f1]
    r = r_curve[:, i_f1]
    return ap, p, r


def compute_map(image_ids, detections, ground_truths):
    """
    detections: {img_id: [[x1,y1,x2,y2,score,class], ...]}
    ground_truths: {img_id: [[x1,y1,x2,y2,class], ...]}
    返回 dict(mAP50, mAP50_95, mp, mr, n_gt_classes)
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
            if n_gt:
                target_cls_list.append(gt_cls)
            continue

        det_boxes = dets[:, :4].astype(np.float64)
        det_conf = dets[:, 4].astype(np.float64)
        det_cls = dets[:, 5].astype(np.int64)
        iou = _box_iou_np(gt_boxes, det_boxes) if n_gt else np.zeros((0, n_det))
        tp = _match_matrix(det_cls, gt_cls, iou, IOU_THRESHOLDS)

        tp_list.append(tp)
        conf_list.append(det_conf)
        pred_cls_list.append(det_cls)
        target_cls_list.append(gt_cls if n_gt else np.zeros(0, dtype=np.int64))

    empty = {'mAP50': 0.0, 'mAP50_95': 0.0, 'mp': 0.0, 'mr': 0.0, 'n_gt_classes': 0}
    if not tp_list:
        return empty

    tp = np.concatenate(tp_list, axis=0).astype(bool)
    conf = np.concatenate(conf_list, axis=0)
    pred_cls = np.concatenate(pred_cls_list, axis=0)
    target_cls = np.concatenate(target_cls_list, axis=0)
    if not tp.any():
        return empty

    ap, p, r = _ap_per_class(tp, conf, pred_cls, target_cls)
    return {
        'mAP50': float(ap[:, 0].mean()),
        'mAP50_95': float(ap.mean()),
        'mp': float(p.mean()),
        'mr': float(r.mean()),
        'n_gt_classes': int(np.unique(target_cls).shape[0]),
    }
