#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired image-bootstrap intervals for VisDrone-C robustness metrics.

For each model, clean and degraded conditions share the same resampling indices.
The standard 105-condition aggregate comprises the 70 single-degradation, 24
composite, and 11 low-light attribution conditions; the 18 ``F2_*`` conditions
are reported separately when ``--include-f2`` is supplied.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from utils.detection_store import load_detections  # noqa: E402
from analysis_pack._common import build_per_image_stats, map50_at  # noqa: E402

DEFAULT_MODELS = ["yolo11n", "yolo11s_seed42", "rtdetr_l",
                  "faster_rcnn_r50_fpn_seed42"]
SANITY_TOL = 1e-3


def pct(a, q):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(np.percentile(a, q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--det-dir", default="outputs/results/detections")
    ap.add_argument("--results-dir", default="outputs/results")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-f2", action="store_true")
    ap.add_argument("--out-json", default="outputs/analysis/visdrone_c_bootstrap_ci.json")
    ap.add_argument("--out-csv", default="outputs/analysis/visdrone_c_bootstrap_ci.csv")
    args = ap.parse_args()

    models = args.models if args.models else DEFAULT_MODELS
    det_dir = Path(args.det_dir)
    out = {"meta": {"B": args.B, "seed": args.seed, "sanity_tol": SANITY_TOL,
                    "meanRD_std_def": "all non-clean conditions except F2_* (expect 105)"},
           "models": {}}

    for model in models:
        clean_path = det_dir / f"{model}_clean.json"
        if not clean_path.exists():
            print(f"[skip] {model}: clean 检测框缺失")
            continue
        rp = Path(args.results_dir) / f"{model}_results.json"
        ref = json.load(open(rp, encoding="utf-8")) if rp.exists() else {}

        ids, dets, gts = load_detections(str(clean_path))
        stats_c = build_per_image_stats(ids, dets, gts)
        n = len(ids)
        clean_pt = map50_at(range(n), *stats_c)

        all_conds = sorted(k for k, v in ref.items()
                           if k != "clean" and isinstance(v, dict) and "mAP50" in v)
        std_conds = [c for c in all_conds if not c.startswith("F2_")]
        f2_conds = [c for c in all_conds if c.startswith("F2_")] if args.include_f2 else []

        # 预加载每条件 per-image stats（只匹配一次）
        stats_d, map_pt, rd_pt, missing = {}, {}, {}, []
        sanity_max = 0.0
        for c in std_conds + f2_conds:
            p = det_dir / f"{model}_{c}.json"
            if not p.exists():
                missing.append(c)
                continue
            cids, cdets, cgts = load_detections(str(p))
            if len(cids) != n:
                print(f"[warn] {model}/{c}: 图像数 {len(cids)} != clean {n}，跳过")
                missing.append(c)
                continue
            st = build_per_image_stats(cids, cdets, cgts)
            mpt = map50_at(range(n), *st)
            stats_d[c], map_pt[c] = st, mpt
            rd_pt[c] = (clean_pt - mpt) / clean_pt if clean_pt > 0 else float("nan")
            if c in ref:
                sanity_max = max(sanity_max, abs(mpt - float(ref[c]["mAP50"])))

        use_std = [c for c in std_conds if c in stats_d]
        use_f2 = [c for c in f2_conds if c in stats_d]

        # 共享重采样索引（clean 与所有条件同一批）
        rng = np.random.RandomState(args.seed)
        idx_all = [rng.randint(0, n, n) for _ in range(args.B)]
        clean_b = np.array([map50_at(ix, *stats_c) for ix in idx_all])

        def rd_matrix(conds):
            M = np.full((args.B, len(conds)), np.nan)
            for j, c in enumerate(conds):
                st = stats_d[c]
                for b, ix in enumerate(idx_all):
                    mb = map50_at(ix, *st)
                    if clean_b[b] > 0:
                        M[b, j] = (clean_b[b] - mb) / clean_b[b]
            return M

        M_std = rd_matrix(use_std)
        mean_std_b = np.nanmean(M_std, axis=1)
        mean_std_pt = float(np.mean([rd_pt[c] for c in use_std]))
        mout = {
            "n_images": n,
            "clean_map50_point": round(clean_pt, 6),
            "n_std_conditions": len(use_std),
            "missing_conditions": missing,
            "sanity_max_abs_diff_vs_results_json": round(float(sanity_max), 8),
            "sanity_pass": bool(sanity_max <= SANITY_TOL),
            "meanRD_std": {"point": round(mean_std_pt, 6),
                           "ci95": [round(pct(mean_std_b, 2.5), 6),
                                    round(pct(mean_std_b, 97.5), 6)]},
            "conditions": {},
        }
        for j, c in enumerate(use_std):
            col = M_std[:, j]
            mout["conditions"][c] = {
                "map50": round(map_pt[c], 6),
                "rd": round(rd_pt[c], 6),
                "rd_ci95": [round(pct(col, 2.5), 6), round(pct(col, 97.5), 6)]}

        if use_f2:
            M_f2 = rd_matrix(use_f2)
            mean_f2_b = np.nanmean(M_f2, axis=1)
            mout["n_f2_conditions"] = len(use_f2)
            mout["meanRD_f2"] = {"point": round(float(np.nanmean(M_f2)), 6),
                                 "ci95": [round(pct(mean_f2_b, 2.5), 6),
                                          round(pct(mean_f2_b, 97.5), 6)]}

        out["models"][model] = mout
        tag = "OK" if mout["sanity_pass"] else "SANITY-FAIL"
        print(f"[{tag}] {model}: clean={clean_pt:.4f} n_cond={len(use_std)} "
              f"max|Δ vs results.json|={sanity_max:.2e}")
        print(f"    meanRD_std={mout['meanRD_std']['point']:.4f} "
              f"CI=[{mout['meanRD_std']['ci95'][0]:.4f},{mout['meanRD_std']['ci95'][1]:.4f}]"
              + (f"  meanRD_f2={mout['meanRD_f2']['point']:.4f}" if use_f2 else ""))
        if missing:
            print(f"    [warn] 缺失/跳过 {len(missing)} 条件: {missing[:8]} ...")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, allow_nan=True)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "map50", "rd", "rd_ci_lo", "rd_ci_hi"])
        for model, m in out["models"].items():
            for c, v in m["conditions"].items():
                w.writerow([model, c, v["map50"], v["rd"], v["rd_ci95"][0], v["rd_ci95"][1]])
            s = m["meanRD_std"]
            w.writerow([model, "__meanRD_std__", "", s["point"], s["ci95"][0], s["ci95"][1]])
    print(f"JSON: {args.out_json}\nCSV : {args.out_csv}")


if __name__ == "__main__":
    main()
