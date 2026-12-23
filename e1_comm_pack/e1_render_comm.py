#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E1 变体 B · 可交换辐射域【极限控制】（commuting radiometric limit control）——只渲染。

================================================================================
准确定性（务必如此表述，勿称“单一变量对照”）
--------------------------------------------------------------------------------
本变体相对朴素 lr/rl 管线【同时改了两样东西】：
  (i)  响应函数：gamma LUT（非线性） → 传感器对总入射辐射统一施加的线性曝光增益 g；
  (ii) 雨模型：画上去的恒定灰线(200) → 辐射域加性散射 A·cover（A 固定 200，与朴素
       雨纹灰度一致；截断策略与主实验一致，uint8 clip）。
因此它【不是】单一变量隔离实验，而是“线性相机 + 辐射域加雨”的【可交换极限控制】。
真正隔离“雨纹是否经过暗化响应”单一变量的是已执行的 near 家族。两者各管一段：
  * B   ：线性相机下顺序无意义（可交换极限）；
  * near：非线性相机下雨纹处理位置的作用（单一变量）。

恒等式（构造保证，非实验结果，不能作为判据）
--------------------------------------------------------------------------------
  out_rl = u8( clip( g · (I + A·cover) ) )
  out_lr = u8( clip( g·I + g·A·cover ) )
float64 下两式因运算结合顺序可能差 1 ulp、量化后偶见 1 灰阶——那是舍入伪影，不是失败。
故【落盘的两顺序臂直接取同一数组】（恒等由构造保证）；另算一条“独立舍入臂”
u8(g·I+g·A·cover)，仅记录其与主臂的最大灰阶差 indep_maxdiff（期望 ≤1），【只报告、
不 raise】。E_comm≡0 因此是构造恒等式、不可能失败，仅作管线自检，不作判据。

可失败判据在 e1_comm_bootstrap.py：L2 实测有效雨纹亮度 v_B（前 n_sanity=40，同剂量点
口径），把 B 的 mAP 放到剂量曲线上做同图配对插值，检验残差 CI（含效应量门槛 δ=0.005、
OUT_OF_RANGE 单侧 a09 降级、高饱和剔除敏感性，均预注册）。

加性饱和（事先写明）
--------------------------------------------------------------------------------
I+A·cover 亮背景顶 255（A=200 亮路面可能大面积饱和）。有效雨纹亮度【实测】，不用 g·A
推算；报告：前40 pooled 饱和度（与 v_B 同窗口）、全 548 图 pooled 饱和度、以及每图饱和
比例 per_image_sat（供 bootstrap 按“单图饱和>20% 剔除”做敏感性）。

g 标定（看检测前、仅像素；唯一准则＝均值匹配）：g=mean_gamma/mean_I（g<1 闭式、无截断）；
只匹配一阶均值，不复刻 gamma 非线性（方法写明）。

隔离：只读原始 VisDrone-C/clean、utils/、configs/、e1_phys_pack/；新条件写入 E1-v2 根
下 e1_comm_{rl,lr}_L{1,2,3}/，GT 只读软链；雨线几何复用 e1_render.rain_cover 与同一
SEED_BASE（与剂量点共享同一批 548 源图与同一 cover 种子）。
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "e1_phys_pack"))
import e1_render as R  # 复用 gamma_u8 / rain_cover / SEED_BASE / 路径

SRC_C = R.SRC_C
DST_ROOT = R.DST_ROOT
CONFIG_PATH = ROOT / "configs" / "corruptions.yaml"
LEVELS = [1, 2, 3]

RAIN_A = 200.0          # 辐射域雨线散射增量峰值，固定 200（与朴素雨纹灰度一致）
SEED_BASE = R.SEED_BASE
N_SANITY = 40
SAT_IMG_THRESH = 0.20   # 单图雨纹像素饱和比例阈值（>它则该图进入“高饱和剔除”敏感性）


def link_labels(cond_dir):
    (cond_dir / "images").mkdir(parents=True, exist_ok=True)
    link = cond_dir / "labels"
    if not link.exists():
        os.symlink(str(SRC_C / "clean" / "labels"), str(link),
                   target_is_directory=True)


def write_img(cond_dir, name, img):
    cv2.imwrite(str(cond_dir / "images" / name), img,
                [cv2.IMWRITE_JPEG_QUALITY, 95])


def u8(x):
    return np.clip(x, 0, 255).astype("uint8")


def comm_pair(img, cover, g):
    """可交换极限。落盘两顺序臂取同一数组（构造恒等）；独立舍入臂仅诊断 maxdiff。"""
    I = img.astype(np.float64)
    rain = RAIN_A * cover
    rl = u8(g * (I + rain))           # 主臂：辐射域先合成含雨总辐射，再统一曝光
    alt = u8(g * I + g * rain)        # 独立舍入臂：先各自曝光再相加（仅诊断，不落盘）
    indep_maxdiff = int(np.abs(rl.astype(int) - alt.astype(int)).max())
    lr = rl.copy()                    # 落盘的另一顺序臂＝主臂同一表达式
    return rl, lr, indep_maxdiff


def selfcheck(g_by_level):
    t = np.random.RandomState(20260929).randint(
        0, 256, (480, 640, 3)).astype("uint8")
    cover = R.rain_cover(t, 17, np.random.RandomState(1))

    # 1) 构造恒等（落盘两臂同一数组）+ 独立舍入臂最大灰阶差（只报告，不 raise）
    worst = 0
    for g in (0.4, 0.6, 0.85):
        rl, lr, md = comm_pair(t, cover, g)
        assert np.array_equal(rl, lr), "落盘两顺序臂必须为同一数组"
        worst = max(worst, md)
    print(f"[selfcheck] 独立舍入臂最大量化差 indep_maxdiff={worst}（期望≤1，仅诊断不判失败）")

    # 2) g∈(0,1)
    for lv, g in g_by_level.items():
        assert 0.0 < g < 1.0, f"L{lv} 标定 g={g} 不在 (0,1)"

    # 3) 背景公平：非雨区 = u8(g*I)
    g = g_by_level[2]
    rl, _, _ = comm_pair(t, cover, g)
    bg_ref = u8(g * t.astype(np.float64))
    m = cover.max(axis=2) > 0
    assert np.array_equal(rl[~m], bg_ref[~m]), "comm 非雨区背景被改动"

    # 4) 雨纹可见、暗化有效、comm≠朴素 lr
    assert float(rl[m].mean()) > float(rl[~m].mean()), "雨纹不可见"
    assert float(rl.mean()) < float(t.mean()) - 10, "comm 未产生有效暗化"
    lr_naive = R.draw_rain(R.gamma_u8(t, 1.55), 17, np.random.RandomState(1))
    assert not np.array_equal(rl, lr_naive), "comm 竟与朴素 lr 相同"
    print("[selfcheck] 变体 B 通过：落盘两臂构造恒等、g∈(0,1)、非雨区=u8(gI)、"
          "雨纹可见、暗化有效、comm≠朴素lr（E_comm=0 为恒等式自检，非判据）")


def render_level(task):
    img_paths, lv, gamma, drop, g, dst_root, n_sanity = task
    cond_rl, cond_lr = f"e1_comm_rl_L{lv}", f"e1_comm_lr_L{lv}"
    d_rl, d_lr = dst_root / cond_rl, dst_root / cond_lr
    link_labels(d_rl)
    link_labels(d_lr)

    # 前 n_sanity（与剂量点同口径，供 v_B）
    a40 = {"streak_sum": 0.0, "streak_n": 0, "sat": 0.0,
           "bg_sum": 0.0, "bg_n": 0, "all_sum": 0.0, "all_n": 0}
    # 全 548（整体饱和 + 每图饱和/每图雨纹亮度，供高饱和剔除敏感性）
    sat_all_count, streak_all_n = 0, 0
    per_image_sat, per_image_streak, indep_worst = {}, {}, 0

    for idx, p in enumerate(img_paths):
        img = cv2.imread(str(p))
        if img is None:
            continue
        s = SEED_BASE + lv * 977 + idx
        cover = R.rain_cover(img, drop, np.random.RandomState(s))
        rl, lr, indep_md = comm_pair(img, cover, g)
        indep_worst = max(indep_worst, indep_md)
        write_img(d_rl, p.name, rl)
        write_img(d_lr, p.name, lr)

        m = cover.max(axis=2) > 0
        sp, bp, op = rl[m], rl[~m], rl
        sat_n = int((sp >= 255).sum())
        sat_all_count += sat_n
        streak_all_n += int(sp.size)
        per_image_sat[p.stem] = sat_n / max(int(sp.size), 1)
        per_image_streak[p.stem] = float(sp.mean())   # 该图有效雨纹亮度（含饱和）

        if idx < n_sanity:
            a40["streak_sum"] += float(sp.sum()); a40["streak_n"] += int(sp.size)
            a40["sat"] += sat_n
            a40["bg_sum"] += float(bp.sum()); a40["bg_n"] += int(bp.size)
            a40["all_sum"] += float(op.sum()); a40["all_n"] += int(op.size)

    def cnt(d):
        return len(list((d / "images").glob("*.jpg")))
    sanity = {
        "streak": a40["streak_sum"] / max(a40["streak_n"], 1),          # v_B（前40口径）
        "sat255_frac": a40["sat"] / max(a40["streak_n"], 1),           # 前40 饱和度
        "sat255_frac_all": sat_all_count / max(streak_all_n, 1),       # 全548 饱和度
        "bg": a40["bg_sum"] / max(a40["bg_n"], 1),
        "all": a40["all_sum"] / max(a40["all_n"], 1),
        "n_sanity": n_sanity,
        "n_high_sat_imgs": int(sum(1 for v in per_image_sat.values()
                                   if v > SAT_IMG_THRESH)),
    }
    base = {"kind": "", "level": lv, "g": g, "rain_A": RAIN_A,
            "indep_maxdiff": indep_worst, "sanity": sanity,
            "per_image_sat": per_image_sat,
            "per_image_streak": per_image_streak}
    r1 = dict(base, kind="comm_rl", n_images=cnt(d_rl))
    r2 = dict(base, kind="comm_lr", n_images=cnt(d_lr))
    return {cond_rl: r1, cond_lr: r2}


def sums3(task):
    """单图统计 [I.sum, I.size, sum gamma_L1, L2, L3]。必须模块级（Pool 任务需可 pickle）。"""
    p, gammas = task
    im = cv2.imread(str(p))
    imf = im.astype(np.float64)
    out = [imf.sum(), imf.size]
    for lv in LEVELS:
        out.append(R.gamma_u8(im, gammas[lv]).astype(np.float64).sum())
    return out


def calibrate_g(img_paths, gamma_by_level, workers):
    tasks = [(p, gamma_by_level) for p in img_paths]
    tot_I, n_pix, tot_g = 0.0, 0, {lv: 0.0 for lv in LEVELS}
    with Pool(workers) as pool:
        for s_i, n, *s_gs in pool.imap_unordered(sums3, tasks):
            tot_I += s_i
            n_pix += n
            for k, lv in enumerate(LEVELS):
                tot_g[lv] += s_gs[k]
    mean_I = tot_I / n_pix
    mean_gamma = {lv: tot_g[lv] / n_pix for lv in LEVELS}
    g_by_level = {lv: (tot_g[lv] / n_pix) / mean_I for lv in LEVELS}
    return float(mean_I), mean_gamma, g_by_level


def main():
    ap = argparse.ArgumentParser(description="E1 变体 B 可交换极限控制渲染（独立条件）")
    ap.add_argument("--dst", default=str(DST_ROOT))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-sanity", type=int, default=N_SANITY)
    args = ap.parse_args()
    dst_root = Path(args.dst)

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    ll = cfg["single_corruptions"]["low_light"]["params"]["brightness"]
    rn = cfg["single_corruptions"]["rain"]["params"]["drop_length"]
    gamma_by_level = {lv: float(1.0 + abs(ll[lv])) for lv in LEVELS}
    drop_by_level = {lv: int(rn[lv]) for lv in LEVELS}

    img_dir = SRC_C / "clean" / "images"
    img_paths = sorted(img_dir.glob("*.jpg"))
    if len(img_paths) != 548:
        raise SystemExit(f"clean 图像数 {len(img_paths)} != 548，停止以免口径错误")
    print(f"clean 图像: {len(img_paths)} 张；标定线性曝光增益 g ...", flush=True)

    mean_I, mean_gamma, g_by_level = calibrate_g(img_paths, gamma_by_level, args.workers)
    print(f"  mean_I={mean_I:.2f}")
    for lv in LEVELS:
        print(f"  L{lv}: gamma={gamma_by_level[lv]:.3f} mean_gamma="
              f"{mean_gamma[lv]:.2f} -> g={g_by_level[lv]:.4f}")

    selfcheck(g_by_level)

    dst_root.mkdir(parents=True, exist_ok=True)
    tasks = [(img_paths, lv, gamma_by_level[lv], drop_by_level[lv],
              g_by_level[lv], dst_root, args.n_sanity) for lv in LEVELS]
    manifest = {
        "version": "v2-commB",
        "role": "commuting radiometric LIMIT control (linear exposure + additive "
                "radiance rain); NOT a single-variable control. E_comm=0 is an algebraic "
                "identity enforced by construction (self-check), the falsifiable criterion "
                "is the L2 dose-curve interpolation residual with effect-size gate "
                "delta=0.005, OUT_OF_RANGE one-sided a09 fallback, and high-saturation "
                "leave-out sensitivity (see e1_comm_bootstrap.py).",
        "src_clean": str(img_dir), "n_images": len(img_paths),
        "rain_A_additive_radiance": RAIN_A,
        "clipping": "uint8 clip after uniform gain, identical to main pipeline",
        "sat_img_threshold": SAT_IMG_THRESH,
        "seed_base": SEED_BASE, "n_sanity": args.n_sanity,
        "mean_clean_gray": mean_I,
        "g_calibration": {f"L{lv}": {"gamma": gamma_by_level[lv],
                                     "mean_gamma": mean_gamma[lv],
                                     "g_linear": g_by_level[lv]} for lv in LEVELS},
        "conditions": {},
    }
    with Pool(min(args.workers, len(tasks))) as pool:
        for res in pool.imap_unordered(render_level, tasks):
            for k, v in res.items():
                manifest["conditions"][k] = v

    print(f"\n==== 变体 B 渲染 sanity（v_B/饱和：前 {args.n_sanity} 张；另报全548）====")
    for lv in LEVELS:
        for cname in (f"e1_comm_rl_L{lv}", f"e1_comm_lr_L{lv}"):
            s = manifest["conditions"][cname]
            z = s["sanity"]
            print(f"{cname:14s} g={s['g']:.4f} 雨纹v={z['streak']:6.1f} "
                  f"饱和40={z['sat255_frac']*100:5.1f}% 饱和全="
                  f"{z['sat255_frac_all']*100:5.1f}% 高饱和图={z['n_high_sat_imgs']} "
                  f"背景={z['bg']:6.1f} indepMD={s['indep_maxdiff']}")

    out = dst_root / "e1_comm_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n清单: {out}")
    print("核对：落盘两臂构造恒等；indep_maxdiff≤1（舍入诊断）；v_B 实测；"
          "L2 v_B/饱和度供剂量落点与高饱和剔除敏感性。")


if __name__ == "__main__":
    main()
