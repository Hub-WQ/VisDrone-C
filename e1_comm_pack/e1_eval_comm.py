#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E1 变体 B · 可交换辐射域对照 —— 四检测器推理（输出完全隔离到 outputs/e1_comm/）。

本脚本逐字复刻 e1_phys_pack/e1_eval.py 的检测与 mAP 口径（像素 xyxy、ultralytics
imgsz640/save_txt/save_conf/workers0、mmdet Resize(640,640) keep_ratio、
detection_store 重算 assert<0.001），仅做三处隔离性修改：
  1) OUT_DIR 由 outputs/e1_phys_v2 改为 outputs/e1_comm（detections/results/tmp 全独立，
     绝不写入或改动既有四模型 *_results.json）；
  2) 条件集合改为变体 B 的 6 个 e1_comm_{rl,lr}_L{1,2,3}；
  3) E1_ROOT 仍指向 /root/autodl-tmp/VisDrone-C-E1-v2（comm 条件目录建在该根下）。
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "frcnn"))

from utils.detection_store import save_detections, load_detections
import frcnn_metrics

E1_ROOT = Path("/root/autodl-tmp/VisDrone-C-E1-v2")
OUT_DIR = ROOT / "outputs" / "e1_comm"                 # 变体 B 独立结果目录（隔离）
DET_DIR = OUT_DIR / "detections"
VAL_LABEL_DIR = OUT_DIR / "val_labels"
TMP_DIR = OUT_DIR / "tmp"
for d in (DET_DIR, VAL_LABEL_DIR, TMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ['pedestrian', 'person', 'bicycle', 'car', 'van',
               'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']
LEVELS = [1, 2, 3]
CONDITIONS = [f"e1_comm_{v}_L{lv}" for lv in LEVELS for v in ("rl", "lr")]  # 6 个


def load_gt_yolo(label_path, img_w, img_h):
    boxes = []
    if Path(label_path).exists():
        with open(label_path) as f:
            for line in f:
                p = line.strip().split()
                if len(p) < 5:
                    continue
                cls = int(p[0])
                cx, cy, w, h = map(float, p[1:5])
                boxes.append([(cx - w / 2) * img_w, (cy - h / 2) * img_h,
                              (cx + w / 2) * img_w, (cy + h / 2) * img_h, cls])
    return np.array(boxes) if boxes else np.zeros((0, 5))


def collect_ids_gts(img_dir, label_dir):
    ids, gts, shapes = [], {}, {}
    for p in sorted(img_dir.glob("*.jpg")):
        im = cv2.imread(str(p))
        if im is None:
            raise RuntimeError(f"图像读取失败: {p}")
        h, w = im.shape[:2]
        iid = p.stem
        ids.append(iid)
        shapes[iid] = (w, h)
        g = load_gt_yolo(label_dir / f"{iid}.txt", w, h)
        gts[iid] = g.tolist() if len(g) else []
    return ids, gts, shapes


def load_val_predictions(pred_dir, img_dir):
    detections = {}
    for img_path in sorted(img_dir.glob("*.jpg")):
        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]
        iid = img_path.stem
        pred_file = Path(pred_dir) / f"{iid}.txt"
        dets = []
        if pred_file.exists():
            with open(pred_file) as f:
                for line in f:
                    p = line.strip().split()
                    if len(p) < 6:
                        continue
                    cls = int(p[0])
                    cx, cy, bw, bh, conf = map(float, p[1:6])
                    dets.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                                 (cx + bw / 2) * w, (cy + bh / 2) * h,
                                 conf, cls])
        detections[iid] = dets
    return detections


def run_ultralytics(weights, arch, name, batch, conditions):
    from ultralytics import YOLO, RTDETR
    model = RTDETR(str(weights)) if arch == "rtdetr" else YOLO(str(weights))

    rp = OUT_DIR / f"{name}_results.json"
    results_all = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    for cond in conditions:
        det_path = DET_DIR / f"{name}_{cond}.json"
        if cond in results_all and "mAP50" in results_all[cond] and det_path.exists():
            print(f"跳过 {cond}（已完成）", flush=True)
            continue

        img_dir = E1_ROOT / cond / "images"
        label_dir = E1_ROOT / cond / "labels"
        if not img_dir.is_dir() or not label_dir.is_dir():
            raise SystemExit(f"条件目录不完整: {cond}")

        cfg_path = TMP_DIR / f"comm_{name}_{cond}.yaml"
        cfg_path.write_text(yaml.safe_dump({
            "path": str(E1_ROOT), "train": "clean/images",
            "val": f"{cond}/images", "nc": 10, "names": CLASS_NAMES,
        }, sort_keys=False), encoding="utf-8")

        val_name = f"{name}_{cond}"
        val_out = VAL_LABEL_DIR / val_name
        if val_out.exists():
            shutil.rmtree(val_out, ignore_errors=True)

        t0 = time.time()
        results = model.val(
            data=str(cfg_path), imgsz=640, batch=batch, split="val",
            verbose=False, plots=False, workers=0,
            save_txt=True, save_conf=True,
            project=str(VAL_LABEL_DIR), name=val_name, exist_ok=True,
        )
        map50 = float(results.box.map50)
        map5095 = float(results.box.map)

        pred_dir = val_out / "labels"
        detections = load_val_predictions(pred_dir, img_dir)
        image_ids, ground_truths, _ = collect_ids_gts(img_dir, label_dir)
        detections = {k: detections.get(k, []) for k in image_ids}
        n_total = int(sum(len(v) for v in detections.values()))

        save_detections(det_path, image_ids, detections, ground_truths)
        shutil.rmtree(val_out, ignore_errors=True)

        i2, d2, g2 = load_detections(str(det_path))
        from utils.detection_store import compute_map50_from_detections
        map50_re = compute_map50_from_detections(i2, d2, g2)
        if abs(map50_re - map50) > 0.001:
            raise RuntimeError(f"{cond}: 重算 mAP50 {map50_re:.4f} 与 val {map50:.4f} 不一致")

        results_all[cond] = {"mAP50": map50, "mAP50_95": map5095,
                             "n_images": len(image_ids), "n_detections": n_total,
                             "recomputed_mAP50": map50_re}
        rp.write_text(json.dumps(results_all, ensure_ascii=False, indent=2),
                      encoding="utf-8")
        print(f"{name}/{cond}: n={len(image_ids)} 框={n_total} "
              f"mAP50={map50:.4f}(重算{map50_re:.4f}) ({time.time() - t0:.0f}s)",
              flush=True)


def build_pipeline():
    from mmcv.transforms import Compose
    return Compose([
        dict(type='LoadImageFromFile'),
        dict(type='Resize', scale=(640, 640), keep_ratio=True),
        dict(type='PackDetInputs'),
    ])


def validate_dets(detections, shapes):
    for iid, dets in detections.items():
        W, H = shapes[iid]
        for d in dets:
            x1, y1, x2, y2, score, cls = d
            if not (0 <= int(cls) <= 9):
                raise RuntimeError(f"{iid}: 类别越界 {cls}")
            if not (0 <= float(score) <= 1 + 1e-6):
                raise RuntimeError(f"{iid}: 置信度越界 {score}")
            if x1 < -0.5 or y1 < -0.5 or x2 > W + 0.5 or y2 > H + 0.5:
                raise RuntimeError(f"{iid}: 坐标越界 [{x1},{y1},{x2},{y2}] {W}x{H}")
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                raise RuntimeError(f"{iid}: 退化框")


def run_mmdet(config, weights, name, batch, conditions):
    from mmdet.apis import init_detector
    model = init_detector(config, weights, device="cuda:0")
    model.eval()
    if tuple(model.cfg.classes) != tuple(CLASS_NAMES):
        raise SystemExit(f"类别顺序不一致: {tuple(model.cfg.classes)}")
    pipeline = build_pipeline()

    rp = OUT_DIR / f"{name}_results.json"
    results_all = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    for cond in conditions:
        det_path = DET_DIR / f"{name}_{cond}.json"
        if cond in results_all and "mAP50" in results_all[cond] and det_path.exists():
            print(f"跳过 {cond}（已完成）", flush=True)
            continue
        img_dir = E1_ROOT / cond / "images"
        label_dir = E1_ROOT / cond / "labels"
        files = sorted(img_dir.glob("*.jpg"))
        ids, gts, shapes = collect_ids_gts(img_dir, label_dir)
        dets = {}

        t0 = time.time()
        bi, bs, bdid = [], [], []
        for i, p in enumerate(files, 1):
            data_ = pipeline({"img_path": str(p), "img_id": p.stem})
            bi.append(data_["inputs"]); bs.append(data_["data_samples"]); bdid.append(p.stem)
            if len(bi) >= batch or i == len(files):
                with torch.no_grad():
                    out = model.test_step({"inputs": bi, "data_samples": bs})
                for bid, r in zip(bdid, out):
                    pi = r.pred_instances
                    if len(pi):
                        b = pi.bboxes.cpu().numpy(); s = pi.scores.cpu().numpy()
                        c = pi.labels.cpu().numpy()
                        dets[bid] = [[float(a), float(bb), float(cc), float(dd),
                                      float(si), int(ci)]
                                     for (a, bb, cc, dd), si, ci in zip(b, s, c)]
                    else:
                        dets[bid] = []
                bi, bs, bdid = [], [], []

        validate_dets(dets, shapes)
        save_detections(det_path, ids, dets, gts)
        i2, d2, g2 = load_detections(str(det_path))
        m = frcnn_metrics.compute_map(i2, d2, g2)
        n_total = int(sum(len(v) for v in dets.values()))
        results_all[cond] = {"mAP50": m["mAP50"], "mAP50_95": m["mAP50_95"],
                             "precision": m["mp"], "recall": m["mr"],
                             "n_images": len(ids), "n_detections": n_total,
                             "recomputed_mAP50": m["mAP50"]}
        rp.write_text(json.dumps(results_all, ensure_ascii=False, indent=2),
                      encoding="utf-8")
        print(f"{name}/{cond}: n={len(ids)} 框={n_total} mAP50={m['mAP50']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ultralytics", "mmdet"], required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--arch", choices=["yolo", "rtdetr"], default="yolo")
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    args = ap.parse_args()

    print(f"[E1-commB] backend={args.backend} name={args.name} 条件数={len(args.conditions)}",
          flush=True)
    if args.backend == "ultralytics":
        run_ultralytics(args.weights, args.arch, args.name, args.batch, args.conditions)
    else:
        if not args.config:
            raise SystemExit("mmdet 后端需 --config")
        run_mmdet(args.config, args.weights, args.name, min(args.batch, 8),
                  args.conditions)


if __name__ == "__main__":
    main()
