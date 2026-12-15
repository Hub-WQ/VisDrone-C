#!/usr/bin/env python3
"""
C2 归因分离：生成“低光叠加在既有单一退化图像之上”的混合条件（纯 cv2/numpy）。

低光操作的非参数标定：
  基准里的 low_light 经实测不是全局乘法（亮度分箱比值差异大，疑似 gamma/曲线类），
  因此不假设任何函数形式，直接从 clean -> low_light_L{level} 的像素对里拟合
  逐通道 256 级 LUT（每亮度值取输出中位数），并在留出图像上验证重建误差。
  验证通过才把 LUT 应用到单一退化图像；验证失败则中止，避免用错实现。

11 个新条件：
  雨轴（固定 LL2，变 rain）:      LL2_R1, LL2_R2, LL2_R3
  低光轴（固定 rain_L2，变 LL）:   LL1_R2, (LL2_R2), LL3_R2
  雾对照轴（固定 LL2，变 fog）:    LL2_F1, LL2_F2, LL2_F3
  噪声对照轴（固定 LL2，变 noise）: LL2_N1, LL2_N2, LL2_N3
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.paths import VISDRONE_C_ROOT

TASKS = [
    ("rain_L1", "LL2_R1", 2),
    ("rain_L2", "LL2_R2", 2),
    ("rain_L3", "LL2_R3", 2),
    ("rain_L2", "LL1_R2", 1),
    ("rain_L2", "LL3_R2", 3),
    ("fog_L1", "LL2_F1", 2),
    ("fog_L2", "LL2_F2", 2),
    ("fog_L3", "LL2_F3", 2),
    ("gaussian_noise_L1", "LL2_N1", 2),
    ("gaussian_noise_L2", "LL2_N2", 2),
    ("gaussian_noise_L3", "LL2_N3", 2),
]

N_FIT = 12
N_VAL = 5
MAX_MAE = 4.0  # JPEG 重编码噪声约 1-3 灰阶，超过此值说明转移函数带随机/空间成分


def find_root(candidates):
    for c in candidates:
        p = Path(c).resolve()
        if (p / "clean" / "images").is_dir() and (p / "low_light_L2" / "images").is_dir():
            return p
    return None


def fit_lut(root, level):
    clean_dir = root / "clean" / "images"
    ll_dir = root / f"low_light_L{level}" / "images"
    files = sorted(clean_dir.glob("*.jpg"))
    if len(files) < N_FIT + N_VAL:
        raise SystemExit(f"图像不足，无法标定: {clean_dir}")
    fit_files = files[:N_FIT]
    val_files = files[N_FIT:N_FIT + N_VAL]

    sum_out = np.zeros((3, 256), dtype=np.float64)
    cnt = np.zeros((3, 256), dtype=np.int64)
    for f in fit_files:
        clean = cv2.imread(str(f))
        low = cv2.imread(str(ll_dir / f.name))
        if clean is None or low is None:
            raise SystemExit(f"标定读取失败: {f.name}")
        for c in range(3):
            v = clean[:, :, c].ravel().astype(np.int64)
            o = low[:, :, c].ravel().astype(np.float64)
            sum_out[c] += np.bincount(v, weights=o, minlength=256)
            cnt[c] += np.bincount(v, minlength=256)

    lut = np.zeros((3, 256), dtype=np.uint8)
    for c in range(3):
        m = cnt[c] > 0
        vals = np.round(sum_out[c][m] / cnt[c][m]).clip(0, 255)
        full = np.interp(np.arange(256), np.arange(256)[m], vals)
        lut[c] = np.round(full).clip(0, 255).astype(np.uint8)

    # 留出验证：用 LUT 从 clean 重建 low_light，与真实图像比 MAE
    maes = []
    for f in val_files:
        clean = cv2.imread(str(f))
        low = cv2.imread(str(ll_dir / f.name))
        if clean is None or low is None:
            raise SystemExit(f"验证读取失败: {f.name}")
        pred = np.stack([cv2.LUT(clean[:, :, c], lut[c]) for c in range(3)], axis=2)
        maes.append(float(np.mean(np.abs(pred.astype(np.float32)
                                         - low.astype(np.float32)))))
    mae = float(np.mean(maes))
    if mae > MAX_MAE:
        raise SystemExit(
            f"low_light_L{level} 重建 MAE={mae:.2f} > {MAX_MAE}，"
            f"转移函数可能含每图随机或空间成分，LUT 无法忠实复现。"
            f"请把实际生成实现贴出来再定标。")
    return lut, mae


def apply_lut(img, lut):
    return np.stack([cv2.LUT(img[:, :, c], lut[c]) for c in range(3)], axis=2)


def ensure_label_link(root, dst_dir, src_cond):
    label_target = root / "clean" / "labels"
    if not label_target.is_dir():
        label_target = root / src_cond / "labels"
    if not label_target.is_dir():
        raise SystemExit(f"找不到 GT labels：clean/labels 或 {src_cond}/labels")
    link = dst_dir / "labels"
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(str(label_target), str(link))


def make_preview(root, cond, out_files):
    rows, cols = 3, 3
    thumbs = []
    for f in out_files[: rows * cols]:
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = 320.0 / w
        thumbs.append(cv2.resize(img, (320, int(h * scale))))
    if not thumbs:
        return
    while len(thumbs) < rows * cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    grid = np.vstack([np.hstack(thumbs[r * cols:(r + 1) * cols]) for r in range(rows)])
    pdir = root / "previews"
    pdir.mkdir(exist_ok=True)
    cv2.imwrite(str(pdir / (cond + ".jpg")), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


def process_task(root, src_cond, dst_cond, lut, preview, force):
    src_dir = root / src_cond / "images"
    if not src_dir.is_dir():
        raise SystemExit(f"源目录不存在: {src_dir}")
    files = sorted(src_dir.glob("*.jpg"))
    if len(files) != 548:
        print(f"  [警告] {src_cond} 图像数 {len(files)} != 548")

    dst_dir = root / dst_cond
    img_out = dst_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    ensure_label_link(root, dst_dir, src_cond)

    existing = list(img_out.glob("*.jpg"))
    if len(existing) == len(files) and not force:
        return dst_cond, len(files), -1.0

    ratios = []
    for f in tqdm(files, desc=dst_cond, leave=False):
        img = cv2.imread(str(f))
        if img is None:
            raise SystemExit(f"读取失败: {f}")
        out = apply_lut(img, lut)
        if len(ratios) < 100:
            ratios.append(float(np.mean(out)) / max(float(np.mean(img)), 1e-6))
        cv2.imwrite(str(img_out / f.name), out, [cv2.IMWRITE_JPEG_QUALITY, 95])

    out_files = sorted(img_out.glob("*.jpg"))
    if preview:
        make_preview(root, dst_cond, out_files)
    return dst_cond, len(out_files), float(np.mean(ratios))


def main():
    ap = argparse.ArgumentParser(description="C2 归因分离：生成低光叠加混合条件")
    ap.add_argument("--visdrone-c", default=None,
                    help="VisDrone-C 根目录（默认自动探测）")
    ap.add_argument("--preview", action="store_true", help="生成 3x3 预览图")
    ap.add_argument("--force", action="store_true", help="覆盖已生成的条件")
    args = ap.parse_args()

    candidates = []
    if args.visdrone_c:
        candidates.append(args.visdrone_c)
    candidates.append(str(VISDRONE_C_ROOT))
    root = find_root(candidates)
    if root is None:
        raise SystemExit("找不到 VisDrone-C 根目录（需含 clean/images 与 low_light_L2/images），"
                         "请用 --visdrone-c 指定")
    print(f"VisDrone-C 根目录: {root}")

    levels = sorted({t[2] for t in TASKS})
    luts = {}
    for lv in levels:
        lut, mae = fit_lut(root, lv)
        luts[lv] = lut
        mean_factor = float(np.mean(lut))
        print(f"低光 L{lv} LUT 拟合完成：重建 MAE={mae:.2f}，LUT 均值={mean_factor:.3f}/255")

    # 强度顺序自检：L1 应比 L2 亮，L2 应比 L3 亮
    if np.mean(luts[1]) <= np.mean(luts[2]) or np.mean(luts[2]) <= np.mean(luts[3]):
        print("  [警告] L1/L2/L3 亮度顺序异常，请人工核对预览图")

    manifest = {"calibration": {
        "method": "非参数逐通道 LUT（clean->low_light_L{level} 中位数拟合 + 留出验证）",
        "n_fit_images": N_FIT, "n_val_images": N_VAL,
        "levels": {str(lv): {"recon_mae": None, "lut_mean": float(np.mean(luts[lv]))}
                   for lv in levels},
    }, "conditions": []}
    for src_cond, dst_cond, level in TASKS:
        cond, n, ratio = process_task(root, src_cond, dst_cond, luts[level],
                                      args.preview, args.force)
        status = "skipped" if ratio < 0 else "ok"
        manifest["conditions"].append({
            "condition": cond,
            "source": src_cond,
            "low_light_level": level,
            "n_images": n,
            "mean_pixel_ratio": ratio,
            "status": status,
        })
        if ratio < 0:
            print(f"{cond}: n={n} SKIPPED（已存在，--force 可覆盖）")
        else:
            print(f"{cond}: n={n} ratio={ratio:.4f}  OK")

    out = root / "attrib_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    cond_list = " ".join(m["condition"] for m in manifest["conditions"])
    print(f"清单: {out}")
    print(f"06 评估条件列表: {cond_list}")


if __name__ == "__main__":
    main()
