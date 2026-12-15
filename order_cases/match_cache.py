"""Per-image match cache used by the paired bootstrap implementations.

The implementation mirrors the cache used for the frozen VisDrone-C results.
Only the ``off`` mode is needed by the order and C2 bootstrap scripts, but all
three modes are retained so that the public helper has the same semantics as
the analysis implementation.
"""

from __future__ import annotations

import numpy as np

from utils.detection_store import (
    _box_iou_np,
    _match_predictions_ultralytics,
)

MODES = ("off", "gtonly", "both")


def center_mask(boxes: np.ndarray, ignore_regions: list[list[float]]) -> np.ndarray:
    """Return a keep mask for boxes whose centers are outside ignore regions."""
    if not ignore_regions or len(boxes) == 0:
        return np.ones(len(boxes), dtype=bool)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    keep = np.ones(len(boxes), dtype=bool)
    for x, y, width, height in ignore_regions:
        keep &= ~(
            (cx >= x)
            & (cx <= x + width)
            & (cy >= y)
            & (cy <= y + height)
        )
    return keep


class ModeArrays:
    __slots__ = ("tp", "conf", "pcls", "gcls", "n_det", "n_gt", "_ds", "_gs")


class MatchCache:
    """Cached per-image matching arrays for one model/condition."""

    def __init__(
        self,
        ids,
        dets,
        gts,
        blocks,
        meta_images,
        ignores=None,
    ):
        self.ids = list(ids)
        self.blocks = blocks
        self.meta = meta_images
        ignores = ignores or {}
        self.gt_count_all = np.zeros(len(self.ids), dtype=np.int64)
        self.n_det_drop_ignore = 0
        self.n_gt_drop_ignore = 0

        raw = []
        dkeep_l = []
        for iid in self.ids:
            gt = (
                np.asarray(gts.get(iid))
                if len(gts.get(iid, []))
                else np.zeros((0, 5))
            )
            det = (
                np.asarray(dets.get(iid))
                if len(dets.get(iid, []))
                else np.zeros((0, 6))
            )
            ignore_regions = ignores.get(iid) or []
            raw.append((det, gt, ignore_regions))
            if len(det):
                dkeep_l.append(center_mask(det[:, :4], ignore_regions))
        self.det_keep_flat = (
            np.concatenate(dkeep_l)
            if dkeep_l
            else np.zeros(0, dtype=bool)
        )
        for index, (_, gt, _) in enumerate(raw):
            self.gt_count_all[index] = len(gt)

        self.mode = {}
        for mode in MODES:
            arrays = ModeArrays()
            tp_l, conf_l, pcls_l, gcls_l = [], [], [], []
            arrays.n_det = np.zeros(len(self.ids), dtype=np.int64)
            arrays.n_gt = np.zeros(len(self.ids), dtype=np.int64)
            for index, (det, gt, ignore_regions) in enumerate(raw):
                det_keep = (
                    center_mask(det[:, :4], ignore_regions)
                    if (mode == "both" and len(det))
                    else np.ones(len(det), dtype=bool)
                )
                gt_keep = (
                    center_mask(gt[:, :4], ignore_regions)
                    if (mode in ("gtonly", "both") and len(gt))
                    else np.ones(len(gt), dtype=bool)
                )
                if mode == "both":
                    self.n_det_drop_ignore += (
                        int((~det_keep).sum()) if len(det) else 0
                    )
                    self.n_gt_drop_ignore += (
                        int((~gt_keep).sum()) if len(gt) else 0
                    )
                det_valid, gt_valid = det[det_keep], gt[gt_keep]
                gt_boxes = (
                    gt_valid[:, :4].astype(np.float64)
                    if len(gt_valid)
                    else np.zeros((0, 4))
                )
                gt_cls = (
                    gt_valid[:, 4].astype(np.int64)
                    if len(gt_valid)
                    else np.zeros(0, dtype=np.int64)
                )
                if len(det_valid) == 0:
                    if len(gt_cls):
                        gcls_l.append(gt_cls)
                        arrays.n_gt[index] = len(gt_cls)
                    continue
                det_boxes = det_valid[:, :4].astype(np.float64)
                conf = det_valid[:, 4].astype(np.float64)
                pred_cls = det_valid[:, 5].astype(np.int64)
                iou = (
                    _box_iou_np(gt_boxes, det_boxes)
                    if len(gt_cls)
                    else np.zeros((0, len(det_valid)))
                )
                tp = _match_predictions_ultralytics(
                    pred_cls,
                    gt_cls,
                    iou,
                    0.5,
                ).astype(bool)
                tp_l.append(tp[:, None])
                conf_l.append(conf)
                pcls_l.append(pred_cls)
                arrays.n_det[index] = len(det_valid)
                if len(gt_cls):
                    gcls_l.append(gt_cls)
                    arrays.n_gt[index] = len(gt_cls)
            arrays.tp = (
                np.concatenate(tp_l)
                if tp_l
                else np.zeros((0, 1), dtype=bool)
            )
            arrays.conf = np.concatenate(conf_l) if conf_l else np.zeros(0)
            arrays.pcls = (
                np.concatenate(pcls_l)
                if pcls_l
                else np.zeros(0, dtype=np.int64)
            )
            arrays.gcls = (
                np.concatenate(gcls_l)
                if gcls_l
                else np.zeros(0, dtype=np.int64)
            )
            arrays._ds = np.concatenate([[0], np.cumsum(arrays.n_det)])
            arrays._gs = np.concatenate([[0], np.cumsum(arrays.n_gt)])
            self.mode[mode] = arrays
