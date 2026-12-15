#!/usr/bin/env python3
"""F2 交互矩阵生成：4 分量全 6 对 × 3 级 = 18 个新复合条件。

设计（对应 prep_checklist #7）：把"超加性/次加性"从 C1~C8 手选组合扩展到
系统性的分量对矩阵。分量选天气/模糊/光照三个族的代表：
    fog, rain, motion_blur, low_light
全 6 个无序对 × L1/L2/L3 = 18 条件，命名 F2_{a}_{b}_L{l}。

关键实现约束：不修改 configs/corruptions.yaml，而是在内存里把 F2 对临时登记进
config["composite_corruptions"]（复制 C1 条目作模板），再调用
apply_composite_corruption——与 C1~C8 完全同一实现、同一种子推导
（cond_seed = 42 + crc32(cond)%100000，逐图 seed = cond_seed + img_idx），
因此 F2 与既有复合条件可直接比较。

输出：data/VisDrone-C/F2_*/images（JPEG q95），labels 软链到 clean/labels，
以及 f2_matrix_manifest.json。
"""
import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.corruptions import load_config, apply_composite_corruption
from utils.paths import VISDRONE_C_ROOT

COMPONENTS = ["fog", "rain", "motion_blur", "low_light"]
LEVELS = [1, 2, 3]
SEED_BASE = 42


def pairs():
    return [(a, b) for i, a in enumerate(COMPONENTS)
            for b in COMPONENTS[i + 1:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visdrone-c", default=str(VISDRONE_C_ROOT))
    ap.add_argument("--force", action="store_true", help="覆盖已生成条件")
    args = ap.parse_args()

    root = Path(args.visdrone_c)
    clean_dir = root / "clean" / "images"
    label_dir = root / "clean" / "labels"
    if not clean_dir.is_dir() or not label_dir.is_dir():
        raise SystemExit(f"clean/images 或 clean/labels 不存在: {root}")
    files = sorted(clean_dir.glob("*.jpg"))
    if len(files) != 548:
        print(f"[警告] clean 图像数 {len(files)} != 548")

    config = load_config(str(ROOT / "configs" / "corruptions.yaml"))
    template = config.get("composite_corruptions", {}).get("C1")
    if template is None:
        raise SystemExit("config 中无 C1 模板，无法登记 F2 复合条目")

    manifest = []
    for a, b in pairs():
        ckey = f"F2_{a}_{b}"
        config.setdefault("composite_corruptions", {})[ckey] = {
            **template,
            "name": f"F2 {a}+{b}",
            "components": [a, b],
            "levels": LEVELS,
            "exploratory": True,
        }
        for lv in LEVELS:
            cond = f"{ckey}_L{lv}"
            level_idx = lv - 1
            img_out = root / cond / "images"
            img_out.mkdir(parents=True, exist_ok=True)
            lab = root / cond / "labels"
            if lab.is_symlink() or lab.exists():
                lab.unlink()
            os.symlink(str(label_dir), str(lab))

            existing = list(img_out.glob("*.jpg"))
            if len(existing) == len(files) and not args.force:
                print(f"{cond}: SKIPPED（已存在）")
                manifest.append({"condition": cond, "components": [a, b],
                                 "level": lv, "n_images": len(existing),
                                 "status": "skipped"})
                continue

            cond_seed = SEED_BASE + (zlib.crc32(cond.encode())
                                     & 0xffffffff) % 100000
            for idx, f in enumerate(tqdm(files, desc=cond, leave=False)):
                clean = cv2.imread(str(f))
                if clean is None:
                    raise SystemExit(f"clean 读取失败: {f}")
                rec = apply_composite_corruption(
                    clean, ckey, level_idx, config, seed=cond_seed + idx)
                cv2.imwrite(str(img_out / f.name), rec,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
            n_out = len(list(img_out.glob("*.jpg")))
            manifest.append({"condition": cond, "components": [a, b],
                             "level": lv, "n_images": n_out,
                             "status": "ok"})
            print(f"{cond}: OK n={n_out}")

    out = root / "f2_matrix_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    cond_list = " ".join(m["condition"] for m in manifest)
    print(f"清单: {out}")
    print(f"评估条件列表:\n{cond_list}")


if __name__ == "__main__":
    main()
