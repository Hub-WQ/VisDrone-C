#!/usr/bin/env python3
"""Faster R-CNN（mmdet）退化条件评估，与 06_eval_corruptions.py 完全同口径：

  - 输入：640 keep_ratio（等同 letterbox），与 YOLO val 的 imgsz=640 一致
  - 后处理：conf=0.001 / NMS IoU=0.7 / max_det=300，与 ultralytics 8.3.0 val 一致
  - 指标：逐图 IoU 降序贪心匹配 + 101 点插值（见 frcnn_metrics.py），
    而不是 mmdet/pycocotools 的置信度降序匹配
  - 检测框：逐图保存为与 val 指标同源的 JSON，供 07 / scale 的 bootstrap 复用
  - 断点续跑：results.json 已含 mAP50 且检测框 JSON 已存在则跳过

输出：
  outputs/results/{name}_results.json
  outputs/results/detections/{name}_{cond}.json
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.corruptions import load_config, get_all_condition_names
from utils.detection_store import load_detections, save_detections
from utils.paths import OUTPUT_ROOT, VISDRONE_C_ROOT
import frcnn_metrics

CORRUPTION_DIR = VISDRONE_C_ROOT
OUTPUT_DIR = OUTPUT_ROOT / 'results'
DETECTION_DIR = OUTPUT_DIR / 'detections'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DETECTION_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = ROOT / 'configs' / 'corruptions.yaml'

CLASS_NAMES = ['pedestrian', 'person', 'bicycle', 'car', 'van',
               'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']

# C2 归因分离实验的 11 个条件（由 attribution_pack/gen_attribution_conditions.py
# 生成，不在 configs/corruptions.yaml 中）。目录缺失时本脚本会以 error 显式记录，
# 并在收尾汇总里失败退出，不会把"没跑完"伪装成"完成"。
ATTRIBUTION_CONDITIONS = [
    'LL2_R1', 'LL2_R2', 'LL2_R3',
    'LL1_R2', 'LL3_R2',
    'LL2_F1', 'LL2_F2', 'LL2_F3',
    'LL2_N1', 'LL2_N2', 'LL2_N3',
]


def load_gt_yolo(label_path, img_w, img_h):
    """YOLO 标注 -> 像素坐标 [x1,y1,x2,y2,cls]（与 06_eval 一致）。"""
    boxes = []
    if not Path(label_path).exists():
        return np.zeros((0, 5))
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            boxes.append([x1, y1, x2, y2, cls])
    return np.array(boxes) if boxes else np.zeros((0, 5))


def build_pipeline():
    return Compose([
        dict(type='LoadImageFromFile'),
        dict(type='Resize', scale=(640, 640), keep_ratio=True),
        dict(type='PackDetInputs'),
    ])


def validate_detections(detections, img_shapes):
    """严格校验：类别、置信度、坐标都必须合法，否则立即报错（不做静默修复）。"""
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
                    f'越界（图像 {W}x{H}），输出解析异常')
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                raise RuntimeError(f'{img_id}: 检测框退化 [{x1},{y1},{x2},{y2}]')


def run_condition(model, pipeline, cond, batch, name):
    cond_dir = CORRUPTION_DIR / cond
    img_dir = cond_dir / 'images'
    label_dir = cond_dir / 'labels'
    if not img_dir.is_dir():
        raise RuntimeError(f'图像目录不存在: {img_dir}')
    if not label_dir.is_dir():
        raise RuntimeError(f'标签目录不存在: {label_dir}')

    img_files = sorted(img_dir.glob('*.jpg'))
    image_ids, ground_truths, img_shapes = [], {}, {}
    for p in img_files:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f'图像读取失败(损坏?): {p}')
        H, W = img.shape[:2]
        iid = p.stem
        image_ids.append(iid)
        img_shapes[iid] = (W, H)
        ground_truths[iid] = load_gt_yolo(label_dir / f'{iid}.txt', W, H).tolist()

    detections = {}
    buf_inputs, buf_samples, buf_ids = [], [], []
    n_total = 0
    n_files = len(img_files)

    for idx, p in enumerate(img_files, 1):
        iid = p.stem
        data_ = pipeline({'img_path': str(p), 'img_id': iid})
        buf_inputs.append(data_['inputs'])
        buf_samples.append(data_['data_samples'])
        buf_ids.append(iid)

        if len(buf_inputs) >= batch or idx == n_files:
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
                        [float(x1), float(y1), float(x2), float(y2), float(si), int(ci)]
                        for (x1, y1, x2, y2), si, ci in zip(b, s, c)
                    ]
                else:
                    detections[bid] = []
                n_total += len(detections[bid])
            buf_inputs, buf_samples, buf_ids = [], [], []

    validate_detections(detections, img_shapes)

    det_path = DETECTION_DIR / f'{name}_{cond}.json'
    save_detections(det_path, image_ids, detections, ground_truths)
    ids, dets, gts = load_detections(str(det_path))
    metrics = frcnn_metrics.compute_map(ids, dets, gts)

    classes_seen = sorted({int(d[5]) for v in detections.values() for d in v})
    return metrics, det_path, len(image_ids), n_total, classes_seen


def main():
    parser = argparse.ArgumentParser(description='Faster R-CNN 退化条件评估')
    parser.add_argument('--config', required=True, help='训练配置文件路径')
    parser.add_argument('--checkpoint', required=True, help='best checkpoint 路径')
    parser.add_argument('--name', default='faster_rcnn_r50_fpn_seed42')
    parser.add_argument('--conditions', type=str, nargs='*', default=None)
    parser.add_argument('--batch', type=int, default=8,
                        help='默认 8：与训练一致；R50-FPN 带 1000 proposals，'
                             'batch 16 在 24G 显存上有 OOM 风险')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    if not Path(args.config).exists():
        raise SystemExit(f'配置文件不存在: {args.config}')
    if not Path(args.checkpoint).exists():
        raise SystemExit(f'checkpoint 不存在: {args.checkpoint}')

    model = init_detector(args.config, args.checkpoint, device=args.device)
    model.eval()
    pipeline = build_pipeline()

    cfg_classes = tuple(model.cfg.classes)
    if cfg_classes != tuple(CLASS_NAMES):
        raise SystemExit(f'配置类别顺序与项目 10 类不一致: {cfg_classes}')

    config = load_config(str(CONFIG_PATH))
    base_conditions = get_all_condition_names(config)
    if args.conditions:
        conditions = args.conditions
    else:
        # 目标共 106：clean + 94 个基础退化条件 + 11 个 C2 归因条件
        conditions = ['clean'] + base_conditions + ATTRIBUTION_CONDITIONS
    print(f'模型: {args.name} | checkpoint: {args.checkpoint}')
    print(f'条件数: {len(conditions)} | batch={args.batch} | '
          f'conf=0.001 / NMS=0.7 / max_det=300', flush=True)
    if not args.conditions:
        print(f'默认覆盖全部 {len(conditions)} 条件 = clean(1) + '
              f'基础退化({len(base_conditions)}) + C2 归因(11)。'
              '若 11 个归因目录尚未生成（attribution_pack 未跑），'
              '它们会在收尾汇总中被显式记为失败。', flush=True)

    out_path = OUTPUT_DIR / f'{args.name}_results.json'
    all_results = {}
    if out_path.exists():
        all_results = json.loads(out_path.read_text(encoding='utf-8'))
        print(f'已加载 {len(all_results)} 个已完成条件（断点续跑）', flush=True)

    for cond in conditions:
        det_path = DETECTION_DIR / f'{args.name}_{cond}.json'
        if (cond in all_results and 'mAP50' in all_results[cond]
                and det_path.exists()):
            print(f'跳过 {cond}: 已完成', flush=True)
            continue

        t0 = time.time()
        try:
            metrics, det_path, n_images, n_total, classes_seen = run_condition(
                model, pipeline, cond, args.batch, args.name)
        except Exception as e:
            import traceback
            traceback.print_exc()
            all_results[cond] = {'error': str(e)}
            out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2),
                                encoding='utf-8')
            print(f'错误 {cond}: {e}', flush=True)
            continue

        all_results[cond] = {
            'mAP50': metrics['mAP50'],
            'mAP50_95': metrics['mAP50_95'],
            'precision': metrics['mp'],
            'recall': metrics['mr'],
        }
        out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2),
                            encoding='utf-8')
        print(f'{args.name}/{cond}: {n_images} 张图, {n_total} 框, '
              f'类别 {classes_seen}, mAP50={metrics["mAP50"]:.4f}, '
              f'用时 {time.time() - t0:.0f}s -> {det_path}', flush=True)

    n_ok = 0
    n_err = 0
    for cond in conditions:
        det_path = DETECTION_DIR / f'{args.name}_{cond}.json'
        if (cond in all_results and 'mAP50' in all_results[cond]
                and det_path.exists()):
            n_ok += 1
        elif cond in all_results and 'error' in all_results[cond]:
            n_err += 1
    n_missing = len(conditions) - n_ok - n_err
    print(f'汇总: 目标 {len(conditions)} 条件 | 成功 {n_ok} | 失败 {n_err} | '
          f'缺失 {n_missing}', flush=True)
    if n_err or n_missing:
        raise SystemExit(
            f'条件未全部完成（成功 {n_ok}/{len(conditions)}）。'
            f'请检查上方 error 记录并修复后重跑；断点续跑会自动跳过已完成项。')
    print(f'整体结果: {out_path}', flush=True)


if __name__ == '__main__':
    main()
