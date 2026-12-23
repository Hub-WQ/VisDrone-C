#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E1 变体 B · 可交换极限控制的配对 bootstrap 与【可失败判据】（纯 CPU）。

读数：
  * 变体 B 检测：outputs/e1_comm/detections（e1_comm_{rl,lr}_L{1,2,3}）
  * 主实验检测：outputs/e1_phys_v2/detections（L2 剂量曲线 8 点 + 朴素 lr/rl，只读）

判据（全部预注册、看结果前写死）：
  [恒等式自检·非判据] E_comm=mAP(rl_comm)-mAP(lr_comm)。落盘两顺序臂为同一数组，
      E_comm≡0 是乘法分配律恒等式、不可能失败；iid 与 block 都报告，仅作管线完整性自检。
  [唯一可失败判据·仅 L2] 剂量曲线落点：实测 v_B（前40口径）→ 每轮同图配对在 8 剂量点
      (x_k,mAP_k) 上分段线性插值得 pred，残差 resid=mAP_B-pred。
        * iid 与 76簇 block 残差 95%CI 都含 0 且 |点估计|≤δ(δ=0.005 mAP) → SUPPORT_DOSE_SUFFICIENT
        * 都含 0 但某 |点估计|>δ → WEAK_SUPPORT（报告残差与 CI 宽度，不强行支持）
        * 任一 CI 不含 0 → DOSE_CURVE_LIMITED，并按 mAP 方向预写：
              resid<0（mAP_B 低于预测）= B 在同等平均雨纹亮度下【更伤】（加性空间分布/
                        饱和更具破坏性）；resid>0 = B 更温和。
      v_B 超出剂量 x 范围 → OUT_OF_RANGE，启用与最亮剂量点 a09 的【同图配对单侧】降级：
              diff=mAP_B-mAP_a09（<0=B 更伤）；iid/block CI 上界均<0 → STRONGER_SATURATION
              （加性/饱和同等亮度更强，剂量需按形态修正）；下界均>0 → NO_EXTRA_HARM
              （可测范围内无额外损伤，结论限定）；否则 INCONCLUSIVE。
  [高饱和剔除敏感性] 按 L2 B 图【单图雨纹饱和比例>20%】剔除源图，B 与 8 剂量点在同一
      keep 子集上重算 iid+block 残差（同图配对）；无高饱和图则注明不触发。v_B 为含饱和
      的均值汇总，此分析检验结论是否由饱和样本驱动。
  L1/L3：仅 E_comm 恒等式自检 + 只读朴素 E0 点估计并列（剂量曲线仅 L2）。
方向口径：mAP 越高=损伤越轻，故 resid=mAP_B-pred 的符号方向如上（与任何口头表述冲突时以此为准）。
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.detection_store import load_detections, compute_map50_from_detections

RENDER_ROOT = Path("/root/autodl-tmp/VisDrone-C-E1-v2")
COMM_MANIFEST = RENDER_ROOT / "e1_comm_manifest.json"
PHYS_MANIFEST = RENDER_ROOT / "e1_render_manifest.json"
COMM_OUT = ROOT / "outputs" / "e1_comm"
PHYS_OUT = ROOT / "outputs" / "e1_phys_v2"
COMM_DET, PHYS_DET = COMM_OUT / "detections", PHYS_OUT / "detections"

LEVELS = [1, 2, 3]
DEFAULT_MODELS = ["yolo11n", "yolo11s_seed42", "rtdetr_l",
                  "faster_rcnn_r50_fpn_seed42"]
DOSE_CONDS_L2 = [
    "e1_nearL2_a06_s170", "e1_near_L2", "e1_nearL2_a05_s220",
    "e1_nearL2_a07_s200", "e1_rl_L2", "e1_nearL2_a08_s220",
    "e1_lr_L2", "e1_nearL2_a09_s220",
]
B_COND_L2 = "e1_comm_rl_L2"
DELTA = 0.005                 # 效应量门槛（mAP）
SAT_IMG_THRESH = 0.20         # 单图雨纹饱和比例阈值（与渲染脚本一致）


def video_id_of(stem):
    return stem.split("_")[0]


def build_blocks(ids):
    order, blocks = {}, []
    for iid in ids:
        vid = video_id_of(iid)
        if vid not in order:
            order[vid] = len(blocks)
            blocks.append([])
        blocks[order[vid]].append(iid)
    return blocks


def _det(name, cond, where):
    return (COMM_DET if where == "comm" else PHYS_DET) / f"{name}_{cond}.json"


def iid_worker(task):
    name, cond, where, B, seed, keep = task
    ids, dets, gts = load_detections(str(_det(name, cond, where)))
    ids = list(keep) if keep is not None else ids
    rng = np.random.RandomState(seed)       # 同 seed+同 n => 跨条件同批索引，严格配对
    n = len(ids)
    arr = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.randint(0, n, size=n)
        arr[b] = compute_map50_from_detections([ids[i] for i in idx], dets, gts)
    return name, cond, where, arr


def block_worker(task):
    name, cond, where, B, seed, blocks = task
    _, dets, gts = load_detections(str(_det(name, cond, where)))
    nb = len(blocks)
    rng = np.random.RandomState(seed)       # 同 seed+同簇 => 跨条件同批簇，严格配对
    arr = np.empty(B, dtype=np.float64)
    for b in range(B):
        pick = rng.randint(0, nb, size=nb)
        sampled = []
        for bi in pick:
            sampled.extend(blocks[bi])
        arr[b] = compute_map50_from_detections(sampled, dets, gts)
    return name, cond, where, arr


def ci_p(d):
    """双侧 95% 百分位区间 + 方向一致的单侧配对 p=(1+#)/(B+1)（最小 1/(B+1)）。"""
    B = d.shape[0]
    lo, hi = np.percentile(d, [2.5, 97.5])
    n_le, n_ge = float(np.sum(d <= 0)), float(np.sum(d >= 0))
    m = float(d.mean())
    if m > 0:      # 观测为正，单侧 p = 抽到 ≤0 的比例
        pv = (1.0 + n_le) / (B + 1)
    elif m < 0:    # 观测为负，单侧 p = 抽到 ≥0 的比例
        pv = (1.0 + n_ge) / (B + 1)
    else:
        pv = 1.0   # 恒等（如 E_comm≡0）：无方向，p=1
    return float(lo), float(hi), min(1.0, pv)


def stat(dist, point):
    lo, hi, pv = ci_p(dist)
    return {"point": float(point), "mean": float(dist.mean()), "ci_lo": lo,
            "ci_hi": hi, "p_one": pv, "crosses0": bool(lo <= 0.0 <= hi)}


def fmt_p(p):
    return "p\u22640.001" if p <= 0.001 + 1e-12 else f"p={p:.3f}"


def pick_streak(cond_obj, label):
    san = cond_obj.get("sanity") if isinstance(cond_obj, dict) else None
    cands = []
    if isinstance(san, dict):
        cands += [san.get("streak"), san.get("rain"), san.get("streak_mean")]
    if isinstance(cond_obj, dict):
        cands += [cond_obj.get("streak"), cond_obj.get("rain_streak")]
    for v in cands:
        if v is not None:
            return float(v)
    raise KeyError(f"{label}: 未能从 manifest 取实测雨纹亮度，字段={cond_obj}")


def dose_residual(di, pt, name, vB, x_by_cond):
    pairs = sorted(((x_by_cond[c], c) for c in DOSE_CONDS_L2), key=lambda z: z[0])
    xs = np.array([z[0] for z in pairs], dtype=np.float64)
    csorted = [z[1] for z in pairs]
    in_range = bool(xs[0] <= vB <= xs[-1])
    Bd = di[(name, B_COND_L2, "comm")]
    pred = np.empty_like(Bd)
    for b in range(Bd.shape[0]):
        ys = np.array([di[(name, c, "phys")][b] for c in csorted])
        pred[b] = float(np.interp(vB, xs, ys))
    yp = np.array([pt[(name, c, "phys")] for c in csorted])
    pred_pt = float(np.interp(vB, xs, yp))
    b_pt = pt[(name, B_COND_L2, "comm")]
    return xs, csorted, in_range, pred_pt, stat(Bd - pred, b_pt - pred_pt), b_pt


def side_label(s):
    if s["ci_hi"] < 0:
        return "STRONGER"      # diff=mAP_B-mAP_ref 显著<0：B 更伤
    if s["ci_lo"] > 0:
        return "MILDER"        # 显著>0：B 更温和
    return "INCONCLUSIVE"


def analyze_dose(di, db, pt, name, vB, x_by_cond, delta):
    xs, csorted, in_range, pred_pt, ri, b_pt = dose_residual(di, pt, name, vB, x_by_cond)
    _, _, _, _, rb, _ = dose_residual(db, pt, name, vB, x_by_cond)
    out = {"vB": vB, "in_range": in_range, "x_sorted": xs.tolist(),
           "conds_sorted": csorted, "mAP_B": b_pt, "pred_at_vB": pred_pt,
           "resid_iid": ri, "resid_block": rb}
    lines = []
    if in_range:
        if ri["crosses0"] and rb["crosses0"] and \
                abs(ri["point"]) <= delta and abs(rb["point"]) <= delta:
            verdict = "SUPPORT_DOSE_SUFFICIENT"
        elif ri["crosses0"] and rb["crosses0"]:
            verdict = "WEAK_SUPPORT"
        else:
            verdict = "DOSE_CURVE_LIMITED"
            sgn_i, sgn_b = ri["point"], rb["point"]
            if sgn_i < 0 and sgn_b < 0:
                direction = ("MORE_HARMFUL：残差<0（mAP_B 低于剂量预测），加性雨空间分布/"
                             "饱和使同等平均雨纹亮度下更伤")
            elif sgn_i > 0 and sgn_b > 0:
                direction = "MILDER：残差>0，加性雨在同等平均亮度下更温和"
            else:
                direction = "方向在 iid/block 间不一致，见 CI"
            out["limited_direction"] = direction
        out["verdict"] = verdict
        lines.append(f"    iid  残差 {ri['point']:+.4f} CI[{ri['ci_lo']:+.4f},"
                     f"{ri['ci_hi']:+.4f}] {fmt_p(ri['p_one'])} "
                     f"{'跨0' if ri['crosses0'] else '不跨0'}")
        lines.append(f"    block残差 {rb['point']:+.4f} CI[{rb['ci_lo']:+.4f},"
                     f"{rb['ci_hi']:+.4f}] {fmt_p(rb['p_one'])} "
                     f"{'跨0' if rb['crosses0'] else '不跨0'}")
        lines.append(f"    >> {verdict}" +
                     (f"｜{out.get('limited_direction','')}" if "limited_direction" in out else ""))
    else:
        # OUT_OF_RANGE：与最亮剂量点 a09 同图配对单侧降级
        a09 = csorted[-1]
        di_d = di[(name, B_COND_L2, "comm")] - di[(name, a09, "phys")]
        db_d = db[(name, B_COND_L2, "comm")] - db[(name, a09, "phys")]
        pi = b_pt - pt[(name, a09, "phys")]
        si, sb = stat(di_d, pi), stat(db_d, pi)
        li, lb = side_label(si), side_label(sb)
        if li == "STRONGER" and lb == "STRONGER":
            verdict = "OUT_OF_RANGE__STRONGER_SATURATION"
        elif li == "MILDER" and lb == "MILDER":
            verdict = "OUT_OF_RANGE__NO_EXTRA_HARM"
        else:
            verdict = "OUT_OF_RANGE__INCONCLUSIVE"
        out.update({"verdict": verdict, "a09_cond": a09,
                    "diff_vs_a09_iid": si, "diff_vs_a09_block": sb})
        lines.append(f"    v_B={vB:.1f} 超出剂量范围[{xs[0]:.1f},{xs[-1]:.1f}]，"
                     f"启用 a09({a09}) 单侧降级，diff=mAP_B-mAP_a09")
        lines.append(f"    iid  {si['point']:+.4f} CI[{si['ci_lo']:+.4f},"
                     f"{si['ci_hi']:+.4f}] {fmt_p(si['p_one'])} -> {li}")
        lines.append(f"    block{sb['point']:+.4f} CI[{sb['ci_lo']:+.4f},"
                     f"{sb['ci_hi']:+.4f}] {fmt_p(sb['p_one'])} -> {lb}")
        lines.append(f"    >> {verdict}")
    return out, lines


def run_pool(worker, tasks, workers, tag):
    out = {}
    with Pool(min(workers, max(1, len(tasks)))) as pool:
        for i, (name, cond, where, arr) in enumerate(
                pool.imap_unordered(worker, tasks), 1):
            out[(name, cond, where)] = arr
            if i % 14 == 0:
                print(f"  {tag} {i}/{len(tasks)}", flush=True)
    return out


def point_on_subset(name, cond, where, keep):
    _, dets, gts = load_detections(str(_det(name, cond, where)))
    return float(compute_map50_from_detections(list(keep), dets, gts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    comm_man = json.loads(COMM_MANIFEST.read_text(encoding="utf-8"))
    phys_man = json.loads(PHYS_MANIFEST.read_text(encoding="utf-8"))
    bcond = comm_man["conditions"][B_COND_L2]
    vB = pick_streak(bcond, B_COND_L2)
    sat40 = bcond["sanity"].get("sat255_frac")
    sat_all = bcond["sanity"].get("sat255_frac_all", sat40)
    per_img_sat = bcond["per_image_sat"]
    per_img_streak = bcond["per_image_streak"]
    x_by_cond = {c: pick_streak(phys_man["conditions"][c], c) for c in DOSE_CONDS_L2}

    need_all = [(f"e1_comm_{v}_L{lv}", "comm") for lv in LEVELS for v in ("rl", "lr")]
    need_all += [(c, "phys") for c in DOSE_CONDS_L2]
    need_l2 = [(B_COND_L2, "comm")] + [(c, "phys") for c in DOSE_CONDS_L2]

    point, ref_ids = {}, None
    for name in args.models:
        cr_ = json.loads((COMM_OUT / f"{name}_results.json").read_text(encoding="utf-8"))
        pr_ = json.loads((PHYS_OUT / f"{name}_results.json").read_text(encoding="utf-8"))
        for cond, where in need_all:
            rp = cr_ if where == "comm" else pr_
            if cond not in rp or "mAP50" not in rp[cond]:
                raise SystemExit(f"{name}/{where}/{cond} 缺点估计")
            ids, _, _ = load_detections(str(_det(name, cond, where)))
            if ref_ids is None:
                ref_ids = ids
            elif ids != ref_ids:
                raise SystemExit(f"{name}/{cond} 图像顺序与基准不一致（配对被破坏）")
            point[(name, cond, where)] = float(rp[cond]["mAP50"])
    blocks_full = build_blocks(ref_ids)
    n = len(ref_ids)

    # 高饱和剔除子集（按 L2 B 单图饱和比例>阈值）
    missing = [i for i in ref_ids
               if i not in per_img_sat or i not in per_img_streak]
    if missing:
        raise SystemExit(f"per_image_sat/streak 缺 {len(missing)} 个 id（渲染/检测 id 不一致）")
    keep_ids = [i for i in ref_ids if per_img_sat[i] <= SAT_IMG_THRESH]
    blocks_keep = build_blocks(keep_ids)
    n_drop = n - len(keep_ids)
    do_sens = n_drop > 0
    # 关键：剔除高饱和图后 B 的有效雨纹亮度下降，敏感性必须用 keep 自己的实测亮度插值，
    # 否则仍在偏高的全集 v_B 处插值 -> 预测损伤偏大 -> 残差系统性偏正（方向已知的偏差）。
    vB_full548 = float(np.mean([per_img_streak[i] for i in ref_ids]))
    vB_keep = float(np.mean([per_img_streak[i] for i in keep_ids]))

    print(f"序列簇={len(blocks_full)}；L2 v_B(前40)={vB:.1f} v_B(全548)={vB_full548:.1f} "
          f"饱和40={sat40:.3f} 饱和全={sat_all:.3f}；高饱和图(>{SAT_IMG_THRESH:.0%})"
          f"剔除 {n_drop}/{n}，keep={len(keep_ids)} v_B(keep)={vB_keep:.1f}，"
          f"敏感性{'触发' if do_sens else '不触发'}", flush=True)

    ti = [(nm, c, w, args.B, args.seed, None) for nm in args.models for c, w in need_all]
    tb = [(nm, c, w, args.B, args.seed, blocks_full) for nm in args.models for c, w in need_all]
    di = run_pool(iid_worker, ti, args.workers, "iid")
    db = run_pool(block_worker, tb, args.workers, "block")
    di_s = db_s = pt_s = None
    if do_sens:
        tis = [(nm, c, w, args.B, args.seed, keep_ids) for nm in args.models for c, w in need_l2]
        tbs = [(nm, c, w, args.B, args.seed, blocks_keep) for nm in args.models for c, w in need_l2]
        di_s = run_pool(iid_worker, tis, args.workers, "iid-sat20")
        db_s = run_pool(block_worker, tbs, args.workers, "block-sat20")
        pt_s = {}
        for nm in args.models:
            for c, w in need_l2:
                pt_s[(nm, c, w)] = point_on_subset(nm, c, w, keep_ids)

    rows, full = [], {"version": "v2-commB", "B": args.B, "seed": args.seed,
                      "n_blocks": len(blocks_full), "vB_L2": vB,
                      "vB_L2_full548": vB_full548, "vB_L2_keep": vB_keep,
                      "dose_x_note": "剂量点 x 为画线条件，雨纹亮度按构造与图像背景无关"
                                     "(rl/lr 严格；near 高α点弱相关)，子集沿用全集 x",
                      "sat255_frac_40": sat40, "sat255_frac_all": sat_all,
                      "sat_img_threshold": SAT_IMG_THRESH, "n_total": n,
                      "n_keep_sat20": len(keep_ids), "n_dropped_sat20": n_drop,
                      "delta": DELTA, "p_convention": "one-sided paired (1+#)/(B+1), "
                                                      "two-sided 95% percentile CI",
                      "dose_x_L2": x_by_cond, "models": {}}
    lines = [f"E1 变体 B 可交换极限控制（配对 bootstrap B={args.B} seed={args.seed}，"
             f"序列簇 n_blocks={len(blocks_full)}）",
             f"L2 实测 v_B={vB:.1f}（前40饱和 {sat40:.3f}，全548饱和 {sat_all:.3f}）；"
             f"剂量 x=" + ", ".join(f"{x_by_cond[c]:.1f}" for c in DOSE_CONDS_L2),
             f"判据门槛 δ={DELTA}；单侧 p=(1+#)/(B+1)、双侧95%CI；E_comm=0 仅恒等式自检（非判据）；"
             f"高饱和剔除 {n_drop}/{n}，vB(keep)={vB_keep:.1f}"
             + ("（敏感性见下）" if do_sens else "（不触发）"), ""]

    for name in args.models:
        phys_res = json.loads((PHYS_OUT / f"{name}_results.json").read_text(encoding="utf-8"))
        clean = phys_res.get("clean", {}).get("mAP50")
        full["models"][name] = {"clean_mAP50": clean, "identity_selfcheck": {},
                               "dose_L2": {}, "sensitivity_sat20": {}}
        lines.append(f"== {name} | clean mAP50={clean:.4f} ==")
        for lv in LEVELS:
            cr, cl = f"e1_comm_rl_L{lv}", f"e1_comm_lr_L{lv}"
            pp = point[(name, cr, "comm")] - point[(name, cl, "comm")]
            si = stat(di[(name, cr, "comm")] - di[(name, cl, "comm")], pp)
            sb = stat(db[(name, cr, "comm")] - db[(name, cl, "comm")], pp)
            full["models"][name]["identity_selfcheck"][f"L{lv}"] = {
                "mAP_rl": point[(name, cr, "comm")], "mAP_lr": point[(name, cl, "comm")],
                "E_comm_iid": si, "E_comm_block": sb}
            e0 = (phys_res.get(f"e1_rl_L{lv}", {}).get("mAP50", 0)
                  - phys_res.get(f"e1_lr_L{lv}", {}).get("mAP50", 0))
            lines.append(f" L{lv} [恒等式自检·非判据] E_comm iid={si['point']:+.5f} "
                         f"CI[{si['ci_lo']:+.5f},{si['ci_hi']:+.5f}]｜block="
                         f"{sb['point']:+.5f} CI[{sb['ci_lo']:+.5f},{sb['ci_hi']:+.5f}]"
                         f"  ｜只读对照 朴素E0={e0:+.4f}")
            for tag, z in (("E_comm_iid", si), ("E_comm_block", sb)):
                rows.append({"model": name, "subset": "full", "level": lv, "metric": tag,
                             "point": z["point"], "mean": z["mean"], "ci_lo": z["ci_lo"],
                             "ci_hi": z["ci_hi"], "p_one": z["p_one"]})

        lines.append(f" L2 [可失败判据] v_B={vB:.1f} 饱和全={sat_all:.3f} "
                     f"mAP_B={point[(name,B_COND_L2,'comm')]:.4f}")
        out, dl = analyze_dose(di, db, point, name, vB, x_by_cond, DELTA)
        full["models"][name]["dose_L2"] = out
        lines.extend(dl)
        for tag, z in (("dose_resid_iid", out["resid_iid"]),
                       ("dose_resid_block", out["resid_block"])):
            rows.append({"model": name, "subset": "full", "level": 2, "metric": tag,
                         "point": z["point"], "mean": z["mean"], "ci_lo": z["ci_lo"],
                         "ci_hi": z["ci_hi"], "p_one": z["p_one"]})

        if do_sens:
            outs, dls = analyze_dose(di_s, db_s, pt_s, name, vB_keep, x_by_cond, DELTA)
            full["models"][name]["sensitivity_sat20"] = {
                "n_keep": len(keep_ids), "n_blocks_keep": len(blocks_keep),
                "vB_keep": vB_keep, "x_dose_note": "沿用全集剂量 x（画线点与背景无关/弱相关）",
                **outs}
            lines.append(f" L2 [高饱和剔除敏感性] keep={len(keep_ids)} "
                         f"簇={len(blocks_keep)} vB(keep)={vB_keep:.1f} "
                         f"mAP_B={pt_s[(name,B_COND_L2,'comm')]:.4f}")
            lines.extend("    " + x for x in dls)
            for tag, z in (("sens_resid_iid", outs["resid_iid"]),
                           ("sens_resid_block", outs["resid_block"])):
                rows.append({"model": name, "subset": "sat20_keep", "level": 2,
                             "metric": tag, "point": z["point"], "mean": z["mean"],
                             "ci_lo": z["ci_lo"], "ci_hi": z["ci_hi"], "p_one": z["p_one"]})
        lines.append("")

    (COMM_OUT / "e1_comm_bootstrap.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(COMM_OUT / "e1_comm_bootstrap.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "subset", "level", "metric",
                                          "point", "mean", "ci_lo", "ci_hi", "p_one"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    summary = "\n".join(lines)
    (COMM_OUT / "e1_comm_summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"\n输出: {COMM_OUT/'e1_comm_bootstrap.json'}\n      "
          f"{COMM_OUT/'e1_comm_bootstrap.csv'}\n      {COMM_OUT/'e1_comm_summary.txt'}")


if __name__ == "__main__":
    main()
