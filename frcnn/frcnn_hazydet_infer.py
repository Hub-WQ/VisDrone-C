#!/usr/bin/env python3
"""Faster R-CNN（mmdet）HazyDet 真实雾验证推理，输出与 q4_infer_hazydet.py 完全同构。

  为什么存在：q4_infer_hazydet.py 只支持 ultralytics 的 YOLO()/RTDETR() 加载器，
  无法加载 mmdet 的 Faster R-CNN。本脚本用与 frcnn_eval_corruptions.py 相同的
  mmdet 推理链路（init_detector + test_step，640 keep_ratio，test_cfg 的
  conf=0.001 / NMS 0.7 / max=300），把三个 HazyDet 条件（clean/hazy/real）的
  逐图检测框写成 q4 同构 JSON：
      outputs/results/detections/q4/{name}_{cond}.json
  之后 q4_analyze_hazydet.py 的 --models 直接加 {name} 即可完成四范式真实雾分析。

  坐标口径：model.test_step 的后处理已按 scale_factor 把框映射回原始图像坐标，
  与 frcnn_eval_corruptions.py 一致（其坐标校验以原始 W/H 为界已实测通过）。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from mmcv.transforms import Compose
from mmdet.apis import init_detector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CLASS_NAMES = ['pedestrian', 'person', 'bicycle', 'car', 'van',
               'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']


def build_pipeline():
    return Compose([
        dict(type='LoadImageFromFile'),
        dict(type='Resize', scale=(640, 640), keep_ratio=True),
        dict(type='PackDetInputs'),
    ])


def validate_detections(detections, img_shapes):
    """严格校验：类别 0..9、置信度 [0,1]、坐标在原始图像内；异常立即报错。"""
    for img_id, dets in detections.items():
        W, H = img_shapes[img_id]
        for d in dets:
            x1, y1, x2, y2, score, cls = d
            if not (0 <= int(cls) <= 9):
                raise RuntimeError(f'{img_id}: 类别号 {cls} 越界（应为 0..9）')
            if not (0.0 <= float(score) <= 1.0 + 1e-6):
                raise RuntimeError(f'{img_id}: 置信度 {score} 越界（应为 0..1）')
            if x1 < -0.5 or y1 < -0.5 or x2 > W + 0.5 or y2 > H + 0.5:
                raise RuntimeError(
                    f'{img_id}: 坐标 [{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}] '
                    f'越界（图像 {W}x{H}）')
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                raise RuntimeError(f'{img_id}: 检测框退化 [{x1},{y1},{x2},{y2}]')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='mmdet 训练配置')
    ap.add_argument('--checkpoint', required=True, help='best checkpoint 路径')
    ap.add_argument('--name', default='faster_rcnn_r50_fpn_seed42',
                    help='模型名（输出文件名前缀，须与 q4_analyze --models 一致）')
    ap.add_argument('--cond', required=True,
                    help='条件名（clean / hazy / real）')
    ap.add_argument('--src', required=True, help='图像目录（*.jpg）')
    ap.add_argument('--out', default='outputs/results/detections/q4',
                    help='检测框输出目录（q4 同构 JSON）')
    ap.add_argument('--batch', type=int, default=8,
                    help='默认 8：与训练一致，R50-FPN 在 24G 卡上 batch16 有 OOM 风险')
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    if not Path(args.config).exists():
        raise SystemExit(f'配置文件不存在: {args.config}')
    if not Path(args.checkpoint).exists():
        raise SystemExit(f'checkpoint 不存在: {args.checkpoint}')

    t0 = time.time()
    model = init_detector(args.config, args.checkpoint, device=args.device)
    model.eval()
    pipeline = build_pipeline()

    cfg_classes = tuple(model.cfg.classes)
    if cfg_classes != tuple(CLASS_NAMES):
        raise SystemExit(f'配置类别顺序与项目 10 类不一致: {cfg_classes}')

    src = Path(args.src).resolve()
    img_files = sorted(src.glob('*.jpg'))
    if not src.is_dir() or not img_files:
        raise SystemExit(f'{src} 下没有 jpg 图像')

    image_ids = [p.stem for p in img_files]
    detections = {}
    img_shapes = {}
    buf_inputs, buf_samples, buf_ids = [], [], []
    n_total = 0

    def flush_batch():
        nonlocal n_total
        if not buf_inputs:
            return
        batch_data = {'inputs': buf_inputs, 'data_samples': buf_samples}
        with torch.no_grad():
            results = model.test_step(batch_data)
        for bid, r in zip(buf_ids, results):
            pred = r.pred_instances
            n = len(pred.bboxes)
            if n:
                b = pred.bboxes.cpu().numpy()
                s = pred.scores.cpu().numpy()
                c = pred.labels.cpu().numpy()
                detections[bid] = [
                    [float(x1), float(y1), float(x2), float(y2),
                     float(si), int(ci)]
                    for (x1, y1, x2, y2), si, ci in zip(b, s, c)
                ]
            else:
                detections[bid] = []
            n_total += len(detections[bid])
        buf_inputs.clear(); buf_samples.clear(); buf_ids.clear()

    for idx, p in enumerate(img_files, 1):
        img = cv2.imread(str(p))
        if img is None:
            raise SystemExit(f'图像读取失败(损坏?): {p}')
        H, W = img.shape[:2]
        iid = p.stem
        img_shapes[iid] = (W, H)
        try:
            data_ = pipeline({'img_path': str(p), 'img_id': iid})
        except (AssertionError, ValueError, RuntimeError) as e:
            # 与 YOLO 侧 val 排除损坏图同口径: 解码管道拒绝的图记零检测, 不中断
            print(f'  [skip-corrupt] {p.name}: 解码管道拒绝, 记零检测 ({e})',
                  flush=True)
            detections[iid] = []
            continue
        buf_inputs.append(data_['inputs'])
        buf_samples.append(data_['data_samples'])
        buf_ids.append(iid)

        if len(buf_inputs) >= args.batch or idx == len(img_files):
            flush_batch()
            if idx % 200 == 0 or idx == len(img_files):
                print(f'  {args.cond}: {idx}/{len(img_files)} 张 '
                      f'({time.time() - t0:.0f}s)', flush=True)

    flush_batch()  # 尾刷: 若末尾图被 skip-corrupt 跳过, 缓冲里可能还有未推理的

    if n_total == 0:
        raise RuntimeError(
            f'全部 {len(image_ids)} 张图检测框总数为 0，几乎可以肯定是输出解析'
            f'错误（conf=0.001 下真实数据不可能零框），中止以防坏数据入库')
    validate_detections(detections, img_shapes)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{args.name}_{args.cond}.json'
    data = {
        'image_ids': image_ids,
        'detections': {k: detections[k] for k in image_ids},
        'ground_truths': {},  # GT 由 q4_analyze 从 HazyDet COCO json 载入
        'meta': {
            'model': str(Path(args.checkpoint).resolve()),
            'src': str(src),
            'pipeline': 'mmdet init_detector + test_step 同源采集'
                        '（conf=0.001 / NMS=0.7 / max=300，640 keep_ratio）',
            'imgsz': 640,
            'n_images': len(image_ids),
            'n_boxes': n_total,
        },
    }
    with open(out_path, 'w') as f:
        json.dump(data, f)

    classes_seen = sorted({int(d[5]) for v in detections.values() for d in v})
    print(f'{args.name}/{args.cond}: {len(image_ids)} 张图, {n_total} 框, '
          f'类别 {classes_seen}, 用时 {time.time() - t0:.0f}s -> {out_path}')


if __name__ == '__main__':
    main()
