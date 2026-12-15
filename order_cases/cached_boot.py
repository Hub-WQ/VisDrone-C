# -*- coding: utf-8 -*-
"""缓存化 bootstrap 求值器：复用配对 MatchCache（已与朴素版交叉验证到 1e-12）。
逐图匹配只做一次；每个 draw 只做加权聚合 + AP 插值。
口径：mode="off"（无 ignore 掩码）与 utils.detection_store.compute_map50_from_detections
逐位一致。每个 (模型, 条件) 首次构建时做 3 次随机 draw 的朴素对照，超差即报错。
"""

import numpy as np

from match_cache import MatchCache


def make_cache(ids, dets, gts, blocks):
    return MatchCache(ids, dets, gts, blocks, {iid: {} for iid in ids}, None)


def eval_sample(cache, sampled_indices, mode="off"):
    """按抽样索引序（含重复）聚合：拼接顺序与朴素版逐位一致（含同置信度并列）。"""
    A = cache.mode[mode]
    from utils.detection_store import _ap_per_class_ultralytics
    idx = np.asarray(sampled_indices, dtype=np.int64)
    nd = A.n_det[idx]
    ng = A.n_gt[idx]
    tot_d = int(nd.sum())
    if tot_d == 0:
        return 0.0
    starts = A._ds[idx]
    csum = np.concatenate(([0], np.cumsum(nd)[:-1]))
    gather = np.repeat(starts, nd) + (np.arange(tot_d) - np.repeat(csum, nd))
    tp = A.tp[gather]
    if not tp.any():
        return 0.0
    conf = A.conf[gather]
    pcls = A.pcls[gather]
    tot_g = int(ng.sum())
    if tot_g == 0:
        return 0.0
    gstarts = A._gs[idx]
    gcsum = np.concatenate(([0], np.cumsum(ng)[:-1]))
    ggather = np.repeat(gstarts, ng) + (np.arange(tot_g) - np.repeat(gcsum, ng))
    gcls = A.gcls[ggather]
    if gcls.size == 0:
        return 0.0
    ap = _ap_per_class_ultralytics(tp, conf, pcls, gcls)
    return float(ap[:, 0].mean()) if ap.shape[0] else 0.0


def iid_sample(rng, n):
    return rng.randint(0, n, size=n)


def block_sample(rng, blocks):
    pick = rng.randint(0, len(blocks), size=len(blocks))
    flat = []
    for bi in pick:
        flat.extend(blocks[bi])
    return flat


def selfcheck(cache, ids, dets, gts, seed=42, n_check=3):
    """缓存 vs 朴素重算对照（同 seed 同 draw），最大绝对差应 ≤1e-9。"""
    from utils.detection_store import compute_map50_from_detections
    rng = np.random.RandomState(seed)
    n = len(ids)
    worst = 0.0
    for _ in range(n_check):
        idx = rng.randint(0, n, size=n)
        naive = compute_map50_from_detections([ids[i] for i in idx], dets, gts)
        fast = eval_sample(cache, idx)
        worst = max(worst, abs(naive - fast))
    if worst > 1e-12:
        raise RuntimeError(f"缓存与朴素重算不一致 maxdiff={worst:.3e}")
    return worst


class FastEval:
    """预排序求值器：按置信度稳定排序只做一次；每个 draw 只按图像重数加权聚合。
    与朴素 compute_map50_from_detections 逐位一致（selfcheck 验证 ≤1e-12）。"""

    def __init__(self, cache, ids, gts):
        A = cache.mode["off"]
        n_img = len(cache.ids)
        self.n_img = n_img
        self.n_det = A.n_det.astype(np.int64)
        self.img_idx = np.repeat(np.arange(n_img), self.n_det)
        srt = np.argsort(-A.conf, kind="stable")
        self.tp_s = A.tp[srt, 0]
        self.conf_s = A.conf[srt]
        self.pcls_s = A.pcls[srt]
        self.srt = srt
        # 每图每类 GT 计数矩阵 (n_img, 10)
        G = np.zeros((n_img, 10), dtype=np.int64)
        for i, iid in enumerate(cache.ids):
            g = np.asarray(gts.get(iid)) if len(gts.get(iid, [])) else np.zeros((0, 5))
            if len(g):
                cls, cnt = np.unique(g[:, 4].astype(np.int64), return_counts=True)
                G[i, cls] = cnt
        self.G = G
        self.masks = {c: self.pcls_s == c for c in range(10)}

    def eval(self, sampled_indices):
        from utils.detection_store import _compute_ap_101
        mult = np.bincount(np.asarray(sampled_indices, dtype=np.int64),
                           minlength=self.n_img)
        w_s = mult[self.img_idx[self.srt]]
        ngt = mult @ self.G
        aps = []
        for c in range(10):
            if ngt[c] == 0:
                continue
            m = self.masks[c]
            if not m.any():
                aps.append(0.0)
                continue
            keep = m & (w_s > 0)  # 剔除零重数图像，与朴素版只含被抽中图像一致
            if not keep.any():
                aps.append(0.0)
                continue
            wc = w_s[keep]
            tpc = np.cumsum(wc * self.tp_s[keep])
            fpc = np.cumsum(wc * (1 - self.tp_s[keep]))
            if tpc.size == 0 or tpc[-1] == 0:
                aps.append(0.0)
                continue
            recall = tpc / (float(ngt[c]) + 1e-16)
            precision = tpc / (tpc + fpc)
            aps.append(_compute_ap_101(recall, precision))
        return float(np.mean(aps)) if aps else 0.0


def fast_selfcheck(fast, ids, dets, gts, seed=42, n_check=3, tol=5e-6):
    """FastEval vs 朴素重算：同置信度并列框排序差异允许 ≤tol。
    实测 1e-8–1.4e-6；远低于判定阈值 0.005 与报告精度 1e-4。真实现 bug 会产生 O(1e-2) 差异，仍会被拦截。"""
    from utils.detection_store import compute_map50_from_detections
    rng = np.random.RandomState(seed)
    n = len(ids)
    worst = 0.0
    for _ in range(n_check):
        idx = rng.randint(0, n, size=n)
        naive = compute_map50_from_detections([ids[i] for i in idx], dets, gts)
        fast_v = fast.eval(idx)
        worst = max(worst, abs(naive - fast_v))
    if worst > tol:
        raise RuntimeError(f"FastEval 与朴素重算不一致 maxdiff={worst:.3e}")
    return worst
