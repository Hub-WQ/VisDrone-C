#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验2：letterbox(640) 口径的尺度桶聚合 Δmax bootstrap。

与 bucket_agg_bootstrap.py 唯一区别：GT/检测框坐标按每图 letterbox 缩放因子
r = min(640/w, 640/h) 统一缩放（IoU 不变，面积变为模型实际看到的 letterbox 口径），
桶阈值 32²/96² 于是作用在 letterbox 像素面积上。其余（B=1000, seed=42, H1:mean>0）同源。
输出：outputs/analysis/bucket_agg_bootstrap_letterbox.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, '.')

from utils.detection_store import load_detections
from decomposition_pack.decompose_interaction import (
    StatsBundle,
    build_bucket_stats,
    load_composites,
    BUCKETS,
    DEFAULT_MODELS,
)

CLEAN_IMG_DIR = Path('data/VisDrone-C/clean/images')


def build_r_map(image_ids):
    r_map = {}
    for iid in image_ids:
        img = cv2.imread(str(CLEAN_IMG_DIR / f'{iid}.jpg'))
        if img is None:
            r_map[str(iid)] = 1.0
            continue
        h, w = img.shape[:2]
        r_map[str(iid)] = min(640.0 / w, 640.0 / h)
    return r_map


def scale(arr, r):
    out = arr.copy()
    if len(out):
        out[:, :4] = out[:, :4] * r
    return out


def load_scaled(path, r_map):
    ids, dets, gts = load_detections(path)
    sd = {k: scale(v, r_map.get(str(k), 1.0)) for k, v in dets.items()}
    sg = {k: scale(v, r_map.get(str(k), 1.0)) for k, v in gts.items()}
    return ids, sd, sg


def main():
    ap = argparse.ArgumentParser(description='letterbox 口径桶级聚合 Δmax bootstrap')
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--det-dir', default='outputs/results/detections')
    ap.add_argument('--results-dir', default='outputs/results')
    ap.add_argument('--config', default='configs/corruptions.yaml')
    ap.add_argument('--f2-manifest',
                    default='data/manifests/f2_matrix_manifest.json')
    ap.add_argument('--B', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out',
                    default='outputs/analysis/bucket_agg_bootstrap_letterbox.csv')
    args = ap.parse_args()

    composites = load_composites(args.config, args.f2_manifest)
    models = args.models if args.models else DEFAULT_MODELS
    det_dir = Path(args.det_dir)
    results_dir = Path(args.results_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.exists():
        with open(out_path, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                done.add((r['model'], r['bucket']))

    fields = ['model', 'bucket', 'n_composites', 'mean_point', 'median_point',
              'ci_lo', 'ci_hi', 'p_mean_gt_0', 'n_superadditive_point']

    for model in models:
        clean_p = det_dir / f'{model}_clean.json'
        if not clean_p.exists():
            print(f'[skip] {model}: clean 检测框缺失')
            continue
        rp = results_dir / f'{model}_results.json'
        if not rp.exists():
            print(f'[skip] {model}: results.json 缺失')
            continue
        results = json.load(open(rp, encoding='utf-8'))
        conds = {k for k, v in results.items()
                 if isinstance(v, dict) and v.get('mAP50') is not None}

        # clean：先取 image_ids，再建 r_map，再缩放
        cids, cdets_raw, cgts_raw = load_detections(str(clean_p))
        r_map = build_r_map(cids)
        cdets = {k: scale(v, r_map.get(str(k), 1.0)) for k, v in cdets_raw.items()}
        cgts = {k: scale(v, r_map.get(str(k), 1.0)) for k, v in cgts_raw.items()}
        n = len(cids)
        clean_bundles = {}
        for name, lo, hi in BUCKETS:
            clean_bundles[name] = StatsBundle(
                *build_bucket_stats(cids, cdets, cgts, lo, hi))

        needed = set()
        for c in composites:
            if c['cond'] in conds:
                needed.add(c['cond'])
            for comp in c['components']:
                cc = f'{comp}_L{c["level"]}'
                if cc in conds:
                    needed.add(cc)

        bundle_cache = {}
        ok_conds = []
        for cond in sorted(needed):
            dp = det_dir / f'{model}_{cond}.json'
            if not dp.exists():
                continue
            ids, dets, gts = load_scaled(str(dp), r_map)
            if len(ids) != n:
                print(f'[skip] {model}/{cond}: 图像数 {len(ids)} != clean {n}')
                continue
            for name, lo, hi in BUCKETS:
                bundle_cache[(cond, name)] = StatsBundle(
                    *build_bucket_stats(ids, dets, gts, lo, hi))
            ok_conds.append(cond)
        ok_set = set(ok_conds)

        usable = [c for c in composites
                  if c['cond'] in ok_set
                  and all(f'{comp}_L{c["level"]}' in ok_set
                          for comp in c['components'])]
        if not usable:
            print(f'[skip] {model}: 无可用复合条件')
            continue

        full = np.arange(n)
        rng = np.random.RandomState(args.seed)

        for name, _, _ in BUCKETS:
            if (model, name) in done:
                print(f'[skip] {model}/{name}: 已存在，跳过')
                continue
            cb_full = clean_bundles[name].map50(full)

            def delta_max_pts(idx):
                cb = clean_bundles[name].map50(idx)
                if cb <= 0:
                    return []
                vals = {cond: bundle_cache[(cond, name)].map50(idx)
                        for cond in ok_conds}
                out = []
                for c in usable:
                    comp_conds = [f'{comp}_L{c["level"]}'
                                  for comp in c['components']]
                    rdc = (cb - vals[c['cond']]) / cb
                    rs = [(cb - vals[cc]) / cb for cc in comp_conds]
                    if np.isfinite(rdc) and all(np.isfinite(x) for x in rs):
                        out.append(rdc - max(rs))
                return out

            pts = delta_max_pts(full)
            if not pts:
                continue
            means = np.full(args.B, np.nan)
            for b in range(args.B):
                idx = rng.randint(0, n, n)
                acc = delta_max_pts(idx)
                if acc:
                    means[b] = float(np.mean(acc))
            v = means[np.isfinite(means)]
            row = {
                'model': model, 'bucket': name,
                'n_composites': len(pts),
                'mean_point': round(float(np.mean(pts)), 6),
                'median_point': round(float(np.median(pts)), 6),
                'ci_lo': round(float(np.percentile(v, 2.5)), 6) if len(v) else '',
                'ci_hi': round(float(np.percentile(v, 97.5)), 6) if len(v) else '',
                'p_mean_gt_0': round(float((int(np.sum(v <= 0)) + 1) / (len(v) + 1)), 6)
                if len(v) else '',
                'n_superadditive_point': int(sum(1 for x in pts if x > 0)),
            }
            with open(out_path, 'a', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(row)
            print(f'[OK] {model}/{name}: n={len(pts)} mean={row["mean_point"]:+.4f} '
                  f'CI=[{row["ci_lo"]},{row["ci_hi"]}] p(mean>0)={row["p_mean_gt_0"]} '
                  f'超加 {row["n_superadditive_point"]}/{len(pts)}', flush=True)

    print(f'结果保存: {out_path}')


if __name__ == '__main__':
    main()
