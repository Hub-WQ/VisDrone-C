#!/usr/bin/env python3
"""复合退化交互分解 v2：把 max 基线超加性拆到 目标尺度 × 类别。

v2 修复（相对 v1）：
  P1 尺度桶口径改为 COCOeval 的 ignore 语义：桶外 GT 参与匹配但"软忽略"
     （匹配到它的检测既不算 TP 也不算 FP）；未匹配的检测才计 FP；
     召回分母只算桶内 GT。v1 的"硬删桶外 GT + 保留全部检测"会把
     桶外目标对应的正确检测误判为 FP，且偏差不对称（小目标多 → 大桶
     背更多 FP），直接污染 small vs large 的桶间差。类别分解不受影响。
  P2 桶间显著性升级为逐图 paired bootstrap（B=1000, seed=42，与
     bootstrap_ci_visdrone.py 完全同口径：clean/分量/复合条件每轮抽
     同一批图像索引，逐轮相减），给出 small-large Δ 的 95% CI 与单侧 p。
  P3 桶间快筛检验（3 对 × 2 指标）做 Holm 校正。
  P4 类别分解加最小 GT 实例数与 clean AP 门槛，不达标记 ineligible、
     不进 class_summary 排名（避免稀有类 RD 比率爆炸造出假排名）。
  P5 f2-manifest / corruptions.yaml 默认强校验，缺失即报错退出（可
     --skip-f2 / --skip-c 显式跳过）。
  P6 每个复合条件的分量名都会与 results.json 显式核对，拼不出键的
     逐条打印 ERROR，不再静默过滤。
  P7 有 GT 零 TP 的条件显式记各类 AP=0，不再整行丢失。
  内置 --self-test：完美检测下断言 每桶 AP=1、FP 不跨桶泄漏。

输出（outputs/analysis/）:
  decomp_scale[_smoke].csv
  decomp_class[_smoke].csv         含 n_gt / clean_ap50 / eligible
  interaction_scale[_smoke].csv
  interaction_class[_smoke].csv    含 n_gt / clean_ap50 / eligible
  interaction_tests[_smoke].json   桶汇总 + Holm 校正后的桶间检验 + 类别排名
  interaction_bootstrap[_smoke].csv  （--bootstrap）
  bootstrap_summary[_smoke].json     （--bootstrap）

用法（在仓库根目录 ~/antiuav_robustness 下执行）:
  python3 decomposition_pack/decompose_interaction.py --self-test
  python3 decomposition_pack/decompose_interaction.py --smoke
  python3 decomposition_pack/decompose_interaction.py            # 主分解
  python3 decomposition_pack/decompose_interaction.py --bootstrap-only   # 桶间 bootstrap
"""

import argparse
import csv
import json
import os
import sys
from math import comb
from pathlib import Path

# 多进程 bootstrap 时让每个进程的 BLAS 单线程，避免 N 进程 × 多线程超订 CPU
# （必须在 import numpy 前生效；setdefault 不覆盖用户显式设置）。
for _env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_env, '1')

import numpy as np

sys.path.insert(0, '.')

try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None

try:
    import yaml
except ImportError:
    yaml = None

from utils.detection_store import (
    load_detections,
    _box_iou_np,
    _ap_per_class_ultralytics,
)
try:
    from analysis_pack._common import StatsBundle
except Exception:  # Fallback when analysis_pack._common does not expose StatsBundle.
    class StatsBundle:
        """图层面统计四表 + 按重采样索引拼接算整体 mAP50（与 _common.map50_at 同源）。"""

        def __init__(self, tp_list, conf_list, pc_list, tc_list):
            self.tp_list = tp_list
            self.conf_list = conf_list
            self.pc_list = pc_list
            self.tc_list = tc_list

        def map50(self, idx):
            tp = np.concatenate([self.tp_list[i] for i in idx], axis=0)
            conf = np.concatenate([self.conf_list[i] for i in idx])
            pc = np.concatenate([self.pc_list[i] for i in idx])
            tc = np.concatenate([self.tc_list[i] for i in idx])
            if tc.shape[0] == 0:
                return np.nan  # 该重采样样本桶内无 GT：不可定义，交由上层过滤
            ap = _ap_per_class_ultralytics(tp, conf, pc, tc)
            return float(ap[:, 0].mean()) if ap.shape[0] else np.nan

DEFAULT_MODELS = [
    'yolo11n',
    'yolo11s_seed42',
    'rtdetr_l',
    'faster_rcnn_r50_fpn_seed42',
]

CLASS_NAMES = [
    'pedestrian', 'person', 'bicycle', 'car', 'van',
    'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor',
]

# (名称, 面积下界, 面积上界)，原始分辨率像素单位
BUCKETS = [
    ('small', 0.0, 32.0 * 32.0),
    ('medium', 32.0 * 32.0, 96.0 * 96.0),
    ('large', 96.0 * 96.0, float('inf')),
]

BOOT_BUCKETS = [
    ('small', 0.0, 32.0 * 32.0),
    ('large', 96.0 * 96.0, float('inf')),
]

CROSSCHECK_TOL = 0.002


def area_mask(gts, lo, hi):
    """GT 面积在 [lo,hi) 的 bool mask。gts 形状 (n,5)，前四列 xyxy。"""
    areas = (gts[:, 2] - gts[:, 0]) * (gts[:, 3] - gts[:, 1])
    return (areas >= lo) & (areas < hi)


def _match_with_index(det_cls, gt_cls, iou, iou_threshold=0.5):
    """与 utils.detection_store 同源的 IoU 降序贪心匹配，但返回每个检测
    匹配到的 GT 索引（未匹配为 -1），供 ignore 语义使用。"""
    n_det = len(det_cls)
    matched_gt = np.full(n_det, -1, dtype=np.int64)
    if n_det == 0:
        return matched_gt
    class_ok = gt_cls[:, None] == det_cls[None, :]
    iou2 = iou * class_ok
    pairs = np.array(np.nonzero(iou2 >= iou_threshold)).T
    if pairs.shape[0] == 0:
        return matched_gt
    if pairs.shape[0] > 1:
        pairs = pairs[iou2[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
    matched_gt[pairs[:, 1].astype(int)] = pairs[:, 0].astype(int)
    return matched_gt


def match_condition(image_ids, detections, ground_truths, gt_ignore_fn=None):
    """逐图 IoU0.5 匹配，返回 (整体 mAP50, {类别id: AP50}) 或 (None, {})。

    gt_ignore_fn：None 表示不过滤（与整体 mAP 完全同源）；
    否则为 (gts)->bool mask，标记"软忽略"的 GT。COCOeval per-areaRng 语义：
      桶内 GT：正常计 TP / 召回分母；
      桶外 GT：参与匹配，但匹配到它的检测被剔除（不计 TP 也不计 FP）；
      未匹配到任何 GT 的检测：计 FP。
    """
    tp_list, conf_list, pc_list, tc_list = [], [], [], []
    n_kept_dets = 0
    for img_id in image_ids:
        key = str(img_id)
        gts = ground_truths.get(key)
        dets = detections.get(key)
        gts = (np.asarray(gts, dtype=np.float64)
               if gts is not None and len(gts) else np.zeros((0, 5)))
        dets = (np.asarray(dets, dtype=np.float64)
                if dets is not None and len(dets) else np.zeros((0, 6)))
        if gt_ignore_fn is not None and len(gts):
            ignore = np.asarray(gt_ignore_fn(gts), dtype=bool)
        else:
            ignore = np.zeros(len(gts), dtype=bool)
        n_gt, n_det = gts.shape[0], dets.shape[0]
        if n_det == 0:
            if n_gt:
                tc_list.append(gts[~ignore, 4].astype(np.int64))
            continue
        gt_boxes = gts[:, :4]
        gt_cls = gts[:, 4].astype(np.int64)
        det_boxes = dets[:, :4]
        det_conf = dets[:, 4]
        det_cls = dets[:, 5].astype(np.int64)
        iou = _box_iou_np(gt_boxes, det_boxes) if n_gt else np.zeros((0, n_det))
        matched = _match_with_index(det_cls, gt_cls, iou, 0.5)
        m_ok = matched >= 0
        is_ignored_match = np.zeros(n_det, dtype=bool)
        is_ignored_match[m_ok] = ignore[matched[m_ok]]
        keep = ~is_ignored_match
        tp = m_ok & keep
        tp_list.append(tp[keep][:, None])
        conf_list.append(det_conf[keep])
        pc_list.append(det_cls[keep])
        tc_list.append(gts[~ignore, 4].astype(np.int64)
                       if n_gt else np.zeros(0, dtype=np.int64))
        n_kept_dets += int(keep.sum())

    tc = (np.concatenate(tc_list, axis=0).astype(np.int64)
          if tc_list else np.zeros(0, dtype=np.int64))
    if len(tc) == 0:
        # 该口径下没有参与评估的 GT（例如某桶没有目标）
        return None, {}
    if not tp_list or n_kept_dets == 0:
        # 有 GT、零保留检测：全部漏检，各类 AP 显式记 0（P7）
        class_aps = {int(c): 0.0 for c in np.unique(tc)}
        return 0.0, class_aps

    tp = np.concatenate(tp_list, axis=0).astype(bool)
    conf = np.concatenate(conf_list, axis=0)
    pc = np.concatenate(pc_list, axis=0)
    ap = _ap_per_class_ultralytics(tp, conf, pc, tc)
    unique_classes = np.unique(tc)
    class_aps = {int(c): float(ap[i, 0]) for i, c in enumerate(unique_classes)}
    overall = float(ap[:, 0].mean()) if ap.shape[0] else 0.0
    return overall, class_aps


def build_bucket_stats(image_ids, detections, ground_truths, lo, hi):
    """逐图返回 (tp_list, conf_list, pc_list, tc_list)，四表等长且与
    image_ids 对齐，供 StatsBundle 做图层面 bootstrap。
    口径与 match_condition 完全一致（ignore 语义）。"""
    tp_list, conf_list, pc_list, tc_list = [], [], [], []
    for img_id in image_ids:
        key = str(img_id)
        gts = ground_truths.get(key)
        dets = detections.get(key)
        gts = (np.asarray(gts, dtype=np.float64)
               if gts is not None and len(gts) else np.zeros((0, 5)))
        dets = (np.asarray(dets, dtype=np.float64)
                if dets is not None and len(dets) else np.zeros((0, 6)))
        ignore = ~area_mask(gts, lo, hi) if len(gts) else np.zeros(0, dtype=bool)
        n_gt, n_det = gts.shape[0], dets.shape[0]
        if n_det == 0:
            tp_list.append(np.zeros((0, 1), dtype=bool))
            conf_list.append(np.zeros(0, dtype=np.float64))
            pc_list.append(np.zeros(0, dtype=np.int64))
            tc_list.append(gts[~ignore, 4].astype(np.int64)
                           if n_gt else np.zeros(0, dtype=np.int64))
            continue
        gt_boxes = gts[:, :4]
        gt_cls = gts[:, 4].astype(np.int64)
        det_boxes = dets[:, :4]
        det_conf = dets[:, 4]
        det_cls = dets[:, 5].astype(np.int64)
        iou = _box_iou_np(gt_boxes, det_boxes) if n_gt else np.zeros((0, n_det))
        matched = _match_with_index(det_cls, gt_cls, iou, 0.5)
        m_ok = matched >= 0
        is_ignored_match = np.zeros(n_det, dtype=bool)
        is_ignored_match[m_ok] = ignore[matched[m_ok]]
        keep = ~is_ignored_match
        tp = m_ok & keep
        tp_list.append(tp[keep][:, None])
        conf_list.append(det_conf[keep])
        pc_list.append(det_cls[keep])
        tc_list.append(gts[~ignore, 4].astype(np.int64)
                       if n_gt else np.zeros(0, dtype=np.int64))
    return tp_list, conf_list, pc_list, tc_list


def self_test():
    """P1 回归防线（COCO per-areaRng 双端 ignore）。

    口径事实：ultralytics 101 点插值在“完美检测”下 AP=0.995（np.interp 右端点
    固有量化，与 detection_store 整体口径一致），故阈值用 >=0.99 而非 ==1。
    必须用“同类目标横跨尺度”的数据，才能检验桶外目标的检测被软忽略。
    """
    perf_ok = 0.99
    # 同类 cls0 横跨尺度：100 small(20x20) + 20 large(120x120)，检测=GT（完美）
    gt_small = [[10 + i * 40, 10, 30 + i * 40, 30, 0] for i in range(100)]
    gt_large = [[10 + i * 200, 400, 130 + i * 200, 520, 0] for i in range(20)]
    gt = np.asarray(gt_small + gt_large, dtype=np.float64)
    det = np.asarray([list(b[:4]) + [0.6, b[4]] for b in gt], dtype=np.float64)
    ids = ['img1']
    dets, gts = {'img1': det}, {'img1': gt}

    overall, _ = match_condition(ids, dets, gts)
    assert overall is not None and overall >= perf_ok, \
        f'完美检测整体 AP 应≈0.995，实际={overall}'

    bucket_aps = {}
    for name, lo, hi in BUCKETS:
        m, _ = match_condition(
            ids, dets, gts,
            lambda g, lo=lo, hi=hi: ~area_mask(g, lo, hi))
        bucket_aps[name] = m
    # 核心 P1：完美检测下，桶外目标的检测须被软忽略，不得在本桶变 FP
    assert bucket_aps['small'] is not None and bucket_aps['small'] >= perf_ok, \
        f'small 桶应≈0.995（20 个 large 检测须被软忽略），实际={bucket_aps["small"]}'
    assert bucket_aps['large'] is not None and bucket_aps['large'] >= perf_ok, \
        f'large 桶应≈0.995（100 个 small 检测须被软忽略），实际={bucket_aps["large"]}'
    assert bucket_aps['medium'] is None, \
        f'medium 桶无目标应返回 None，实际={bucket_aps["medium"]}'

    # 一个与任何 GT 都不重叠的高置信虚警（空白区域）：在每个“有该类 GT”的桶
    # 都未匹配到 GT（含桶外 GT），应在这些桶正确计 FP、压低 AP。
    det_fp = np.vstack([det, [10.0, 700.0, 30.0, 720.0, 0.95, 0.0]])
    dets_fp = {'img1': det_fp}
    m_small, _ = match_condition(
        ids, dets_fp, gts,
        lambda g: ~area_mask(g, 0.0, 32.0 * 32.0))
    m_large, _ = match_condition(
        ids, dets_fp, gts,
        lambda g: ~area_mask(g, 96.0 * 96.0, float('inf')))
    assert m_small < bucket_aps['small'], \
        f'无匹配虚警应压低 small：完美={bucket_aps["small"]:.4f} 虚警={m_small:.4f}'
    assert m_large < bucket_aps['large'], \
        f'无匹配虚警应压低 large（该类在 large 有 GT）：完美={bucket_aps["large"]:.4f} 虚警={m_large:.4f}'
    print(f'SELF-TEST PASSED: 完美检测整体/各桶≈{overall:.3f}（桶外检测软忽略、'
          f'无 GT 桶=None），无匹配虚警在各桶正确计 FP')


def rd(value, clean):
    if value is None or clean is None or clean <= 0:
        return None
    return (clean - value) / clean


def holm(pvals):
    """Holm 逐步校正，返回与输入等长的调整 p。"""
    pvals = np.asarray(pvals, dtype=np.float64)
    m = len(pvals)
    adj = np.empty(m, dtype=np.float64)
    order = np.argsort(pvals)
    prev = 0.0
    for k, i in enumerate(order):
        cand = pvals[i] * (m - k)
        prev = max(prev, cand)
        adj[i] = min(prev, 1.0)
    return adj


def sign_test_paired(a, b):
    diffs = [float(x) - float(y) for x, y in zip(a, b) if x != y]
    n = len(diffs)
    if n == 0:
        return None, n, 0
    k = sum(1 for d in diffs if d > 0)
    tail = min(k, n - k)
    p = 2.0 * sum(comb(n, j) for j in range(tail + 1)) / (2.0 ** n)
    return min(p, 1.0), n, k


def paired_test(a, b):
    if len(a) < 2:
        return {'n': len(a), 'method': 'skipped', 'p': None, 'W': None,
                'mean_diff': None, 'median_diff': None}
    mean_diff = float(np.mean(np.asarray(a) - np.asarray(b)))
    median_diff = float(np.median(np.asarray(a) - np.asarray(b)))
    if wilcoxon is not None:
        try:
            w, p = wilcoxon(a, b, zero_method='wilcox')
            return {'n': len(a), 'method': 'wilcoxon', 'p': float(p),
                    'W': float(w), 'mean_diff': mean_diff,
                    'median_diff': median_diff}
        except ValueError:
            pass
    p, n, k = sign_test_paired(a, b)
    return {'n': len(a), 'method': 'sign-test', 'p': p, 'W': None,
            'mean_diff': mean_diff, 'median_diff': median_diff}


def load_composites(config_path, f2_manifest_path, skip_c=False, skip_f2=False):
    composites = {}
    if not skip_c:
        if not config_path or not Path(config_path).exists():
            raise SystemExit(f'[ERROR] 配置不存在: {config_path}'
                             f'（可用 --skip-c 跳过 C 组合）')
        if yaml is None:
            raise SystemExit('[ERROR] 缺 pyyaml（pip install pyyaml）')
        cfg = yaml.safe_load(open(config_path, encoding='utf-8'))
        for ck, spec in cfg.get('composite_corruptions', {}).items():
            comps = list(spec.get('components', []))
            for lv in spec.get('levels', []):
                cond = f'{ck}_L{lv}'
                composites[cond] = {'cond': cond, 'components': comps,
                                    'level': lv}
        print(f'[C 组合] 从 {config_path} 解析 {len(composites)} 个复合条件')
    if not skip_f2:
        if not f2_manifest_path or not Path(f2_manifest_path).exists():
            raise SystemExit(f'[ERROR] F2 manifest 不存在: {f2_manifest_path}'
                             f'（可用 --skip-f2 跳过 F2）')
        manifest = json.load(open(f2_manifest_path, encoding='utf-8'))
        for m in manifest:
            cond = m['condition']
            composites[cond] = {
                'cond': cond,
                'components': list(m['components']),
                'level': m['level'],
            }
        print(f'[F2 组合] 从 manifest 解析 {len(manifest)} 个复合条件')
    if not composites:
        raise SystemExit('[ERROR] 未解析到任何复合条件，检查 --config/--f2-manifest')
    return list(composites.values())


def get_cond_aps(model, cond, det_dir, cache):
    key = (model, cond)
    if key in cache:
        return cache[key]
    dp = Path(det_dir) / f'{model}_{cond}.json'
    if not dp.exists():
        cache[key] = None
        return None
    ids, dets, gts = load_detections(str(dp))
    overall, class_aps = match_condition(ids, dets, gts)
    buckets = {}
    for name, lo, hi in BUCKETS:
        m, _ = match_condition(ids, dets, gts,
                               lambda g, lo=lo, hi=hi: ~area_mask(g, lo, hi))
        buckets[name] = m
    cache[key] = {'overall': overall, 'class': class_aps, 'buckets': buckets}
    return cache[key]


def class_gt_counts(model, det_dir):
    p = Path(det_dir) / f'{model}_clean.json'
    if not p.exists():
        return {}
    ids, dets, gts = load_detections(str(p))
    counts = {}
    for img_id in ids:
        g = gts.get(str(img_id))
        if g is None or len(g) == 0:
            continue
        for c in g[:, 4].astype(int):
            counts[int(c)] = counts.get(int(c), 0) + 1
    return counts


def bootstrap_pairwise(model, composites, results_dir, det_dir,
                       out_csv_path, B=1000, seed=42):
    """图层面 paired bootstrap：small-large 的 Δ(delta_max/delta_add) 分布。
    口径与 bootstrap_ci_visdrone.py 一致：clean/分量/复合条件每轮同一图像索引。"""
    clean_p = Path(det_dir) / f'{model}_clean.json'
    if not clean_p.exists():
        print(f'[bootstrap skip] {model}: clean 检测框缺失')
        return []
    rp = Path(results_dir) / f'{model}_results.json'
    if not rp.exists():
        print(f'[bootstrap skip] {model}: results.json 缺失')
        return []
    results = json.load(open(rp, encoding='utf-8'))
    conds = {k for k, v in results.items()
             if isinstance(v, dict) and v.get('mAP50') is not None}

    cids, cdets, cgts = load_detections(str(clean_p))
    n = len(cids)
    clean_bundles = {}
    for name, lo, hi in BOOT_BUCKETS:
        clean_bundles[name] = StatsBundle(
            *build_bucket_stats(cids, cdets, cgts, lo, hi))

    done = set()
    if Path(out_csv_path).exists():
        with open(out_csv_path, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                done.add((r['model'], r['composite']))

    bundle_cache = {}
    rows = []
    for c in composites:
        if (model, c['cond']) in done:
            print(f'[bootstrap skip] {model}/{c["cond"]}: 已存在，跳过')
            continue
        comp_conds = [f'{comp}_L{c["level"]}' for comp in c['components']]
        if c['cond'] not in conds or any(cc not in conds for cc in comp_conds):
            print(f'[bootstrap skip] {model}/{c["cond"]}: 缺 results.json 条件')
            continue
        bundles = {}
        ok = True
        for cond in [c['cond']] + comp_conds:
            dp = Path(det_dir) / f'{model}_{cond}.json'
            if not dp.exists():
                ok = False
                break
            ids, dets, gts = load_detections(str(dp))
            if len(ids) != n:
                print(f'[bootstrap skip] {model}/{cond}: 图像数 {len(ids)} != clean {n}')
                ok = False
                break
            # 位置配对前提：各条件必须与 clean 同集合、同顺序，否则拒绝（杜绝假配对）
            if [str(x) for x in ids] != [str(x) for x in cids]:
                print(f'[bootstrap skip] {model}/{cond}: image_id 集合/顺序与 clean 不一致，'
                      f'拒绝按位置配对')
                ok = False
                break
            for name, lo, hi in BOOT_BUCKETS:
                key = (cond, name)
                if key not in bundle_cache:
                    bundle_cache[key] = StatsBundle(
                        *build_bucket_stats(ids, dets, gts, lo, hi))
                bundles[key] = bundle_cache[key]
        if not ok:
            continue

        rng = np.random.RandomState(seed)
        diff_max = np.full(B, np.nan)
        diff_add = np.full(B, np.nan)
        for b in range(B):
            idx = rng.randint(0, n, n)
            vals = {}
            for cond in [c['cond']] + comp_conds:
                for name, _, _ in BOOT_BUCKETS:
                    vals[(cond, name)] = bundles[(cond, name)].map50(idx)
            cs = clean_bundles['small'].map50(idx)
            cl = clean_bundles['large'].map50(idx)

            def rv(v, base):
                return (base - v) / base if base > 0 else np.nan

            rdcs = rv(vals[(c['cond'], 'small')], cs)
            rdcl = rv(vals[(c['cond'], 'large')], cl)
            ra_s = rv(vals[(comp_conds[0], 'small')], cs)
            rb_s = rv(vals[(comp_conds[1], 'small')], cs)
            ra_l = rv(vals[(comp_conds[0], 'large')], cl)
            rb_l = rv(vals[(comp_conds[1], 'large')], cl)
            diff_max[b] = (rdcs - max(ra_s, rb_s)) - (rdcl - max(ra_l, rb_l))
            diff_add[b] = (rdcs - (ra_s + rb_s)) - (rdcl - (ra_l + rb_l))

        comps_str = '+'.join(c['components'])
        for metric, arr in (('delta_max', diff_max), ('delta_add', diff_add)):
            v = arr[np.isfinite(arr)]
            if len(v) == 0:
                row = {'model': model, 'composite': c['cond'],
                       'components': comps_str, 'level': c['level'],
                       'metric': metric, 'bucket_a': 'small',
                       'bucket_b': 'large', 'B': B,
                       'mean_diff': '', 'ci_lo': '', 'ci_hi': '',
                       'p_small_gt_large': '', 'n_valid': 0}
            else:
                # 单侧 H1: small−large Δ>0；+1 修正，最小 p=1/(n+1)，与全文 bootstrap 口径一致
                p_one = float((int(np.sum(v <= 0)) + 1) / (len(v) + 1))
                row = {'model': model, 'composite': c['cond'],
                       'components': comps_str, 'level': c['level'],
                       'metric': metric, 'bucket_a': 'small',
                       'bucket_b': 'large', 'B': B,
                       'mean_diff': round(float(np.mean(v)), 6),
                       'ci_lo': round(float(np.percentile(v, 2.5)), 6),
                       'ci_hi': round(float(np.percentile(v, 97.5)), 6),
                       'p_small_gt_large': round(p_one, 6),
                       'n_valid': int(len(v))}
            rows.append(row)
            with open(out_csv_path, 'a', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(row)
        print(f'[bootstrap] {model}/{c["cond"]} 完成')
    return rows


BOOT_FIELDS = ['model', 'composite', 'components', 'level', 'metric',
               'bucket_a', 'bucket_b', 'B', 'mean_diff', 'ci_lo', 'ci_hi',
               'p_small_gt_large', 'n_valid']


def _bootstrap_one_task(task):
    """单个 (model, composite) 的桶间 paired bootstrap，自包含、不写文件。

    随机数在任务内部以固定 seed 重置（与串行版逐位一致），因此任务之间无顺序
    依赖，可安全分发到多进程；结果正确性不随进程数/调度顺序改变。
    """
    det_dir, results_dir, model, cond, components, level, B, seed = task
    comp_conds = [f'{comp}_L{level}' for comp in components]
    clean_p = Path(det_dir) / f'{model}_clean.json'
    rp = Path(results_dir) / f'{model}_results.json'

    def _skip(reason):
        return ('skip', model, cond, reason, None, None)

    if not clean_p.exists():
        return _skip('clean 检测框缺失')
    if not rp.exists():
        return _skip('results.json 缺失')
    results = json.load(open(rp, encoding='utf-8'))
    conds = {k for k, v in results.items()
             if isinstance(v, dict) and v.get('mAP50') is not None}
    if cond not in conds or any(cc not in conds for cc in comp_conds):
        return _skip('缺 results.json 条件')

    cids, cdets, cgts = load_detections(str(clean_p))
    n = len(cids)
    clean_bundles = {name: StatsBundle(*build_bucket_stats(cids, cdets, cgts, lo, hi))
                     for name, lo, hi in BOOT_BUCKETS}
    bundles = {}
    for c0 in [cond] + comp_conds:
        dp = Path(det_dir) / f'{model}_{c0}.json'
        if not dp.exists():
            return _skip(f'{c0} 检测 JSON 缺失')
        ids, dets, gts = load_detections(str(dp))
        if len(ids) != n:
            return _skip(f'{c0} 图像数 {len(ids)} != clean {n}')
        if [str(x) for x in ids] != [str(x) for x in cids]:
            return _skip(f'{c0} image_id 集合/顺序与 clean 不一致，拒绝按位置配对')
        for name, lo, hi in BOOT_BUCKETS:
            bundles[(c0, name)] = StatsBundle(
                *build_bucket_stats(ids, dets, gts, lo, hi))

    rng = np.random.RandomState(seed)
    diff_max = np.full(B, np.nan)
    diff_add = np.full(B, np.nan)
    for _b in range(B):
        idx = rng.randint(0, n, n)
        vals = {(c0, name): bundles[(c0, name)].map50(idx)
                for c0 in [cond] + comp_conds for name, _, _ in BOOT_BUCKETS}
        cs = clean_bundles['small'].map50(idx)
        cl = clean_bundles['large'].map50(idx)

        def rv(v, base):
            return (base - v) / base if base > 0 else np.nan

        rdcs = rv(vals[(cond, 'small')], cs)
        rdcl = rv(vals[(cond, 'large')], cl)
        ra_s = rv(vals[(comp_conds[0], 'small')], cs)
        rb_s = rv(vals[(comp_conds[1], 'small')], cs)
        ra_l = rv(vals[(comp_conds[0], 'large')], cl)
        rb_l = rv(vals[(comp_conds[1], 'large')], cl)
        diff_max[_b] = (rdcs - max(ra_s, rb_s)) - (rdcl - max(ra_l, rb_l))
        diff_add[_b] = (rdcs - (ra_s + rb_s)) - (rdcl - (ra_l + rb_l))

    comps_str = '+'.join(components)

    def _row(metric, arr):
        base = {'model': model, 'composite': cond, 'components': comps_str,
                'level': level, 'metric': metric, 'bucket_a': 'small',
                'bucket_b': 'large', 'B': B}
        v = arr[np.isfinite(arr)]
        if len(v) == 0:
            return {**base, 'mean_diff': '', 'ci_lo': '', 'ci_hi': '',
                    'p_small_gt_large': '', 'n_valid': 0}
        p_one = float((int(np.sum(v <= 0)) + 1) / (len(v) + 1))
        return {**base,
                'mean_diff': round(float(np.mean(v)), 6),
                'ci_lo': round(float(np.percentile(v, 2.5)), 6),
                'ci_hi': round(float(np.percentile(v, 97.5)), 6),
                'p_small_gt_large': round(p_one, 6),
                'n_valid': int(len(v))}

    return ('ok', model, cond, '',
            _row('delta_max', diff_max), _row('delta_add', diff_add))


def bootstrap_parallel(models, composites, det_dir, results_dir,
                       out_csv_path, B, seed, n_workers):
    """按 (model × composite) 多进程并行；同 seed 下与串行逐位一致。

    worker 只返回结果，主进程统一按 模型→复合→指标 排序后一次性落盘，
    消除多进程同时 append 同一 CSV 的竞争。
    """
    import multiprocessing as mp

    existing, done = [], set()
    if Path(out_csv_path).exists():
        with open(out_csv_path, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                existing.append(r)
                done.add((r['model'], r['composite']))

    tasks = []
    for model in models:
        for c in composites:
            if (model, c['cond']) in done:
                continue
            tasks.append((det_dir, results_dir, model, c['cond'],
                          list(c['components']), c['level'], B, seed))
    total = len(tasks)
    print(f'[bootstrap 并行] 待算 {total} 个任务，使用 {n_workers} 进程')

    cindex = {c['cond']: i for i, c in enumerate(composites)}
    mindex = {m: i for i, m in enumerate(models)}
    new_rows, n_skip, k = [], 0, 0
    if total:
        ctx = mp.get_context('fork')
        with ctx.Pool(processes=n_workers) as pool:
            for status, model, cond, reason, rm, ra in pool.imap_unordered(
                    _bootstrap_one_task, tasks, chunksize=1):
                k += 1
                if status == 'skip':
                    n_skip += 1
                    print(f'[bootstrap skip] {model}/{cond}: {reason}')
                else:
                    new_rows.extend([rm, ra])
                    print(f'[bootstrap] {model}/{cond} 完成 ({k}/{total})')

    rows = existing + new_rows
    rows.sort(key=lambda r: (
        mindex.get(r['model'], 1 << 30),
        cindex.get(r['composite'], 1 << 30),
        0 if r['metric'] == 'delta_max' else 1))
    with open(out_csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=BOOT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f'[bootstrap 并行] 全部完成：写出 {len(rows)} 行，跳过任务 {n_skip} 个 '
          f'-> {out_csv_path}')


def main():
    ap = argparse.ArgumentParser(description='复合退化交互分解 v2：尺度 × 类别')
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--det-dir', default='outputs/results/detections')
    ap.add_argument('--results-dir', default='outputs/results')
    ap.add_argument('--config', default='configs/corruptions.yaml')
    ap.add_argument('--f2-manifest',
                    default='data/manifests/f2_matrix_manifest.json')
    ap.add_argument('--out-dir', default='outputs/analysis')
    ap.add_argument('--skip-c', action='store_true')
    ap.add_argument('--skip-f2', action='store_true')
    ap.add_argument('--min-instances', type=int, default=30,
                    help='类别进排名所需的最小 GT 实例数')
    ap.add_argument('--min-clean-ap', type=float, default=0.05,
                    help='类别进排名所需的 clean AP50 下限')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--bootstrap', action='store_true',
                    help='主分解完成后追加桶间 paired bootstrap')
    ap.add_argument('--bootstrap-only', action='store_true')
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n-workers', type=int, default=1,
                    help='桶间 bootstrap 并行进程数（按 模型×复合 任务并行，'
                         '同 seed 与单进程逐位一致）；建议物理核数-2，1=串行')
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    models = args.models if args.models else DEFAULT_MODELS
    if args.smoke:
        models = models[:1]

    composites = load_composites(args.config, args.f2_manifest,
                                 skip_c=args.skip_c, skip_f2=args.skip_f2)
    if args.smoke:
        composites = [c for c in composites if c['cond'] == 'F2_fog_rain_L3']
        if not composites:
            raise SystemExit('[ERROR] --smoke 需要 F2_fog_rain_L3，'
                             '但未解析到（检查 --f2-manifest 路径）')
    print(f'复合条件: {len(composites)} 个')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = '_smoke' if args.smoke else ''

    scale_rows, class_rows = [], []
    iscale_rows, iclass_rows = [], []
    tests_out = {}
    cache = {}

    if not args.bootstrap_only:
        for model in models:
            rp = Path(args.results_dir) / f'{model}_results.json'
            if not rp.exists():
                print(f'[skip] {model}: results.json 缺失')
                continue
            results = json.load(open(rp, encoding='utf-8'))
            clean_m = results.get('clean', {}).get('mAP50')
            if clean_m is None:
                print(f'[skip] {model}: 无 clean mAP50')
                continue

            conds = {k for k, v in results.items()
                     if isinstance(v, dict) and v.get('mAP50') is not None}
            needed = {'clean'}
            for c in composites:
                needed.add(c['cond'])
                for comp in c['components']:
                    needed.add(f'{comp}_L{c["level"]}')
            needed &= conds

            # P6: 显式核对每个复合条件的分量命名
            unresolved = []
            for c in composites:
                if c['cond'] not in conds:
                    unresolved.append((c['cond'], '复合条件本身不在 results.json'))
                for comp in c['components']:
                    cc = f'{comp}_L{c["level"]}'
                    if cc not in conds:
                        unresolved.append((c['cond'], f'分量 {cc} 不在 results.json'))
            if unresolved:
                print(f'[ERROR] {model}: {len(unresolved)} 个复合条件无法解析（前 20 条）:')
                for u in unresolved[:20]:
                    print(f'   {u[0]}: {u[1]}')

            n_gt_by_class = class_gt_counts(model, args.det_dir)
            n_warn = 0
            for cond in sorted(needed):
                info = get_cond_aps(model, cond, args.det_dir, cache)
                if info is None:
                    print(f'[skip] {model}/{cond}: 无检测 JSON')
                    continue
                stored = results.get(cond, {}).get('mAP50')
                if stored is not None and info['overall'] is not None:
                    diff = abs(info['overall'] - float(stored))
                    if diff > CROSSCHECK_TOL:
                        n_warn += 1
                        print(f'[WARN] {model}/{cond}: 重算={info["overall"]:.4f} '
                              f'存档={float(stored):.4f} Δ={diff:.4f}')
                for name, _, _ in BUCKETS:
                    v = info['buckets'][name]
                    if v is not None:
                        scale_rows.append({
                            'model': model, 'condition': cond, 'bucket': name,
                            'ap50': round(v, 6),
                        })
                for cid, apv in sorted(info['class'].items()):
                    class_rows.append({
                        'model': model, 'condition': cond, 'class_id': cid,
                        'class_name': CLASS_NAMES[cid],
                        'n_gt': n_gt_by_class.get(cid, 0),
                        'ap50': round(apv, 6),
                    })

            clean_info = cache.get((model, 'clean'))
            if clean_info is None:
                print(f'[skip] {model}: clean 检测 JSON 缺失，无法做交互分解')
                continue
            clean_ap_by_class = {cid: apv for cid, apv in clean_info['class'].items()}

            for c in composites:
                if c['cond'] not in conds:
                    continue
                comp_conds = [f'{comp}_L{c["level"]}' for comp in c['components']]
                if any(cc not in conds for cc in comp_conds):
                    continue
                infos = {cc: cache.get((model, cc)) for cc in comp_conds}
                infos[c['cond']] = cache.get((model, c['cond']))
                if any(v is None for v in infos.values()):
                    missing = [k for k, v in infos.items() if v is None]
                    print(f'[skip] {model}/{c["cond"]}: 缺检测 JSON {missing}')
                    continue
                comps_str = '+'.join(c['components'])
                ci = infos[c['cond']]
                for name, _, _ in BUCKETS:
                    clean_b = clean_info['buckets'][name]
                    if clean_b is None or ci['buckets'][name] is None:
                        continue
                    rdc = rd(ci['buckets'][name], clean_b)
                    rs = [rd(infos[cc]['buckets'][name], clean_b)
                          for cc in comp_conds]
                    if rdc is None or any(r is None for r in rs):
                        continue
                    rd_add = sum(rs)
                    rd_max = max(rs)
                    iscale_rows.append({
                        'model': model, 'composite': c['cond'],
                        'components': comps_str, 'level': c['level'],
                        'bucket': name,
                        'rd_composite': round(rdc, 6),
                        'rd_max': round(rd_max, 6),
                        'rd_add': round(rd_add, 6),
                        'delta_max': round(rdc - rd_max, 6),
                        'delta_add': round(rdc - rd_add, 6),
                    })
                for cid in sorted(clean_info['class']):
                    clean_c = clean_ap_by_class[cid]
                    rdc = rd(ci['class'].get(cid), clean_c)
                    rs = [rd(infos[cc]['class'].get(cid), clean_c)
                          for cc in comp_conds]
                    if rdc is None or any(r is None for r in rs):
                        continue
                    rd_add = sum(rs)
                    rd_max = max(rs)
                    eligible = (n_gt_by_class.get(cid, 0) >= args.min_instances
                                and clean_c >= args.min_clean_ap)
                    iclass_rows.append({
                        'model': model, 'composite': c['cond'],
                        'components': comps_str, 'level': c['level'],
                        'class_id': cid, 'class_name': CLASS_NAMES[cid],
                        'n_gt': n_gt_by_class.get(cid, 0),
                        'clean_ap50': round(clean_c, 6),
                        'eligible': int(eligible),
                        'rd_composite': round(rdc, 6),
                        'rd_max': round(rd_max, 6),
                        'rd_add': round(rd_add, 6),
                        'delta_max': round(rdc - rd_max, 6),
                        'delta_add': round(rdc - rd_add, 6),
                    })

            bucket_by_comp = {name: {} for name, _, _ in BUCKETS}
            for r in iscale_rows:
                if r['model'] == model:
                    bucket_by_comp[r['bucket']][r['composite']] = r

            tests_out[model] = {'bucket_pairwise': [], 'bucket_summary': {},
                                'class_summary': [], 'crosscheck_warns': n_warn}
            raw_tests = []
            for key in ('delta_max', 'delta_add'):
                for i in range(len(BUCKETS)):
                    for j in range(i + 1, len(BUCKETS)):
                        na, nb = BUCKETS[i][0], BUCKETS[j][0]
                        da, db = bucket_by_comp[na], bucket_by_comp[nb]
                        common = sorted(set(da) & set(db))
                        if len(common) < 2:
                            continue
                        va = [da[c][key] for c in common]
                        vb = [db[c][key] for c in common]
                        res = paired_test(va, vb)
                        raw_tests.append({
                            'metric': key, 'a': na, 'b': nb,
                            'n': len(common), **res,
                        })
            if raw_tests:
                ps = [t['p'] if t['p'] is not None else 1.0 for t in raw_tests]
                adj = holm(ps)
                for t, p_holm in zip(raw_tests, adj):
                    t['p_holm'] = round(float(p_holm), 8)
                    t['significant'] = bool(p_holm < 0.05)
                tests_out[model]['bucket_pairwise'] = raw_tests

            for name, _, _ in BUCKETS:
                d = bucket_by_comp[name]
                if not d:
                    continue
                dm = [d[c]['delta_max'] for c in d]
                da = [d[c]['delta_add'] for c in d]
                tests_out[model]['bucket_summary'][name] = {
                    'n_composites': len(d),
                    'delta_max_mean': round(float(np.mean(dm)), 6),
                    'delta_max_median': round(float(np.median(dm)), 6),
                    'delta_max_superadditive': int(sum(1 for x in dm if x > 0)),
                    'delta_add_mean': round(float(np.mean(da)), 6),
                    'delta_add_superadditive': int(sum(1 for x in da if x > 0)),
                }

            class_acc = {}
            for r in iclass_rows:
                if r['model'] != model or not r['eligible']:
                    continue
                cid = r['class_id']
                if cid not in class_acc:
                    class_acc[cid] = {'class_name': r['class_name'],
                                      'n_gt': r['n_gt'],
                                      'vals': [], 'super': 0, 'total': 0}
                class_acc[cid]['vals'].append(r['delta_max'])
                class_acc[cid]['super'] += int(r['delta_max'] > 0)
                class_acc[cid]['total'] += 1
            for cid, acc in class_acc.items():
                tests_out[model]['class_summary'].append({
                    'class_id': cid,
                    'class_name': acc['class_name'],
                    'n_gt': acc['n_gt'],
                    'n_composites': acc['total'],
                    'delta_max_mean': round(float(np.mean(acc['vals'])), 6),
                    'delta_max_median': round(float(np.median(acc['vals'])), 6),
                    'superadditive_fraction': round(acc['super'] / acc['total'], 4),
                })
            tests_out[model]['class_summary'].sort(
                key=lambda x: x['delta_max_mean'], reverse=True)

            print(f'\n=== {model}：完成 {len(needed)} 条件，交叉核对告警 {n_warn} 次 ===')
            for name, _, _ in BUCKETS:
                s = tests_out[model]['bucket_summary'].get(name)
                if s:
                    print(f'  {name:6s} delta_max: mean={s["delta_max_mean"]:+.4f} '
                          f'median={s["delta_max_median"]:+.4f} '
                          f'超加性 {s["delta_max_superadditive"]}/{s["n_composites"]}')
            for t in tests_out[model]['bucket_pairwise']:
                if t['metric'] != 'delta_max':
                    continue
                p = f'{t["p_holm"]:.2e}' if t.get('p_holm') is not None else 'NA'
                sig = '***' if t.get('significant') else ''
                print(f'    {t["a"]} vs {t["b"]}: n={t["n"]} '
                      f'medianΔ={t["median_diff"]:+.4f} p_holm={p} {sig}')
            top = tests_out[model]['class_summary'][:3]
            if top:
                print('  交互最强的前 3 类: ' + ', '.join(
                    f'{t["class_name"]}={t["delta_max_mean"]:+.4f}' for t in top))

        def write_csv(name, rows, fields):
            p = out_dir / f'{name}{suffix}.csv'
            with open(p, 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            print(f'结果保存: {p} ({len(rows)} 行)')

        write_csv('decomp_scale', scale_rows,
                  ['model', 'condition', 'bucket', 'ap50'])
        write_csv('decomp_class', class_rows,
                  ['model', 'condition', 'class_id', 'class_name',
                   'n_gt', 'ap50'])
        write_csv('interaction_scale', iscale_rows,
                  ['model', 'composite', 'components', 'level', 'bucket',
                   'rd_composite', 'rd_max', 'rd_add', 'delta_max', 'delta_add'])
        write_csv('interaction_class', iclass_rows,
                  ['model', 'composite', 'components', 'level', 'class_id',
                   'class_name', 'n_gt', 'clean_ap50', 'eligible',
                   'rd_composite', 'rd_max', 'rd_add',
                   'delta_max', 'delta_add'])

        tp = out_dir / f'interaction_tests{suffix}.json'
        with open(tp, 'w', encoding='utf-8') as f:
            json.dump(tests_out, f, indent=2, ensure_ascii=False)
        print(f'结果保存: {tp}')

    if args.bootstrap or args.bootstrap_only:
        out_csv = out_dir / f'interaction_bootstrap{suffix}.csv'
        if args.n_workers and args.n_workers > 1:
            bootstrap_parallel(
                models, composites, args.det_dir, args.results_dir,
                str(out_csv), args.B, args.seed, args.n_workers)
        else:
            for model in models:
                bootstrap_pairwise(
                    model, composites, args.results_dir, args.det_dir,
                    str(out_csv), B=args.B, seed=args.seed)
        # 汇总统一从落盘 CSV 读回，断点续跑时也计入已完成的复合条件
        all_boot = []
        if out_csv.exists():
            with open(out_csv, encoding='utf-8') as f:
                all_boot = list(csv.DictReader(f))
        summary = {}
        for model in models:
            mrows = [r for r in all_boot if r['model'] == model
                     and r['metric'] == 'delta_max']
            if not mrows:
                continue
            means = [float(r['mean_diff']) for r in mrows
                     if r['mean_diff'] not in ('', None)]
            n_ci = 0
            n_p = 0
            for r in mrows:
                if r['ci_lo'] in ('', None) or r['ci_hi'] in ('', None):
                    continue
                lo, hi = float(r['ci_lo']), float(r['ci_hi'])
                if lo > 0 or hi < 0:
                    n_ci += 1
                p = r['p_small_gt_large']
                if p not in ('', None) and float(p) < 0.05:
                    n_p += 1
            summary[model] = {
                'n_composites': len(mrows),
                'mean_diff_mean': round(float(np.mean(means)), 6)
                if means else None,
                'n_ci_exclude_zero': n_ci,
                'n_p_lt_005': n_p,
            }
        sp = out_dir / f'bootstrap_summary{suffix}.json'
        with open(sp, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f'结果保存: {out_csv}')
        print(f'结果保存: {sp}')

    print('完成。delta>0 表示超加性（组合比基线更伤）。')


if __name__ == '__main__':
    main()
