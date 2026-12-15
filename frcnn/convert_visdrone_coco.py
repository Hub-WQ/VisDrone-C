#!/usr/bin/env python3
"""VisDrone(YOLO 格式) -> COCO 格式转换器（严格校验版）

输入: data/VisDrone_yolo/{train,val}/{images,labels}
输出:
  data/VisDrone/coco/annotations/visdrone_{split}.json
  data/VisDrone/coco/{train2017,val2017} -> 图像目录软链接

保证:
  1. 10 类顺序固定，与 visdrone.yaml 一致
  2. 越界框裁剪、零宽高过滤、重复标注去重
  3. 转换前后每类框数可对账（yolo = coco + drop）
  4. 图像数强制等于期望值（train=6471, val=548），不符则报错
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import cv2

CLASSES = [
    'pedestrian', 'person', 'bicycle', 'car', 'van',
    'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor',
]
NUM_CLASSES = len(CLASSES)


def round2(v):
    return round(float(v), 2)


def parse_label_line(line, line_no, stem):
    parts = line.split()
    if not parts:
        return None
    if len(parts) < 5:
        raise SystemExit(f'标签行字段不足(<5): {stem} 第{line_no}行: {line!r}')
    cls = int(round(float(parts[0])))
    if cls < 0 or cls >= NUM_CLASSES:
        raise SystemExit(f'类别越界 {cls}: {stem} 第{line_no}行')
    cx, cy, w, h = (float(x) for x in parts[1:5])
    return cls, cx, cy, w, h


def convert_split(src_root, dst_root, split):
    img_dir = src_root / split / 'images'
    lbl_dir = src_root / split / 'labels'
    if not img_dir.is_dir():
        raise SystemExit(f'缺少图像目录: {img_dir}')
    if not lbl_dir.is_dir():
        raise SystemExit(f'缺少标签目录: {lbl_dir}')

    img_paths = sorted(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')))
    if not img_paths:
        raise SystemExit(f'图像目录为空: {img_dir}')

    label_by_stem = {}
    for p in lbl_dir.glob('*.txt'):
        if p.stem in label_by_stem:
            raise SystemExit(f'重复的标签 stem: {p.stem}')
        label_by_stem[p.stem] = p

    orphan = set(label_by_stem) - {p.stem for p in img_paths}
    if orphan:
        raise SystemExit(f'存在无对应图像的标签文件: {sorted(orphan)[:5]} ...')

    images, annotations = [], []
    yolo_counts = Counter()
    coco_counts = Counter()
    dropped = Counter()
    dropped_cls = Counter()
    seen = set()
    ann_id = 0
    n_missing = 0

    for img_id, p in enumerate(img_paths):
        img = cv2.imread(str(p))
        if img is None:
            raise SystemExit(f'图像读取失败(损坏?): {p}')
        H, W = img.shape[:2]
        images.append({
            'id': img_id,
            # 只存裸文件名。目录前缀由 mmdet 配置的 data_prefix(='train2017/'
            # 或 'val2017/') 拼接；若这里再写 '{split}2017/' 会造成
            # 'train2017/train2017/xxx.jpg' 双前缀，训练时读图必然失败。
            'file_name': p.name,
            'width': W,
            'height': H,
        })

        lbl = label_by_stem.get(p.stem)
        if lbl is None:
            n_missing += 1
            continue
        with open(lbl) as f:
            for line_no, raw in enumerate(f, 1):
                parsed = parse_label_line(raw.strip(), line_no, p.stem)
                if parsed is None:
                    continue
                cls, cx, cy, w, h = parsed
                yolo_counts[cls] += 1

                cx = min(max(cx, 0.0), 1.0)
                cy = min(max(cy, 0.0), 1.0)
                w = min(max(w, 0.0), 1.0)
                h = min(max(h, 0.0), 1.0)
                if w <= 0.0 or h <= 0.0:
                    dropped['zero_size'] += 1
                    dropped_cls[cls] += 1
                    continue

                x = (cx - w / 2.0) * W
                y = (cy - h / 2.0) * H
                bw = w * W
                bh = h * H
                x2 = min(x + bw, float(W))
                y2 = min(y + bh, float(H))
                x = max(x, 0.0)
                y = max(y, 0.0)
                bw = x2 - x
                bh = y2 - y
                if bw < 1.0 or bh < 1.0:
                    dropped['degenerate'] += 1
                    dropped_cls[cls] += 1
                    continue

                x, y, bw, bh = round2(x), round2(y), round2(bw), round2(bh)
                key = (p.stem, cls, x, y, bw, bh)
                if key in seen:
                    dropped['duplicate'] += 1
                    dropped_cls[cls] += 1
                    continue
                seen.add(key)

                area = round2(bw * bh)
                if area <= 0.0:
                    dropped['zero_area'] += 1
                    dropped_cls[cls] += 1
                    continue

                annotations.append({
                    'id': ann_id,
                    'image_id': img_id,
                    'category_id': cls,
                    'bbox': [x, y, bw, bh],
                    'area': area,
                    'iscrowd': 0,
                })
                coco_counts[cls] += 1
                ann_id += 1

    # 每类对账：源标签数必须等于写出数 + 丢弃数
    print(f'  图像: {len(images)}  标注框: {len(annotations)}  '
          f'无标签图像: {n_missing}  丢弃原因: {dict(dropped)}')
    print(f'  {"类别":<16} {"yolo":>8} {"coco":>8} {"drop":>6}  对账')
    for cls in range(NUM_CLASSES):
        ok = yolo_counts[cls] == coco_counts[cls] + dropped_cls[cls]
        print(f'  {CLASSES[cls]:<16} {yolo_counts[cls]:>8} '
              f'{coco_counts[cls]:>8} {dropped_cls[cls]:>6}  {"OK" if ok else "FAIL"}')
        if not ok:
            raise SystemExit(f'{CLASSES[cls]} 数量对账失败')

    out_path = dst_root / 'annotations' / f'visdrone_{split}.json'
    bad_names = [im['file_name'] for im in images
                 if '/' in im['file_name'] or '\\' in im['file_name']]
    if bad_names:
        raise SystemExit(
            f'file_name 不应包含路径分隔符，发现异常样例: {bad_names[:5]}')
    with open(out_path, 'w') as f:
        json.dump({
            'images': images,
            'annotations': annotations,
            'categories': [{'id': i, 'name': n} for i, n in enumerate(CLASSES)],
        }, f, ensure_ascii=False)
    print(f'  已写出: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)')

    # pycocotools 回读校验
    try:
        from pycocotools.coco import COCO
        coco = COCO(str(out_path))
        assert len(coco.imgs) == len(images), '图像数回读不一致'
        assert len(coco.anns) == len(annotations), '标注数回读不一致'
        assert len(coco.cats) == NUM_CLASSES, f'类别数回读不一致: {len(coco.cats)}'
        print(f'  pycocotools 回读校验通过: {len(coco.imgs)} 图 / '
              f'{len(coco.anns)} 框 / {len(coco.cats)} 类')
    except ImportError:
        print('  [警告] 未安装 pycocotools，跳过回读校验')

    # 图像目录软链接（不复制图像，零额外磁盘占用）
    link = dst_root / f'{split}2017'
    target = str((src_root / split / 'images').resolve())
    if link.exists() or link.is_symlink():
        if link.is_symlink() and os.readlink(str(link)) == target:
            print(f'  软链接已存在: {link} -> {target}')
        else:
            raise SystemExit(f'目标已存在且不是期望软链接: {link}')
    else:
        os.symlink(target, link)
        print(f'  创建软链接: {link} -> {target}')

    return out_path, images, annotations


def main():
    ap = argparse.ArgumentParser(description='VisDrone YOLO -> COCO')
    ap.add_argument('--src-root', default='data/VisDrone_yolo')
    ap.add_argument('--dst-root', default='data/VisDrone/coco')
    ap.add_argument('--splits', nargs='+', default=['train', 'val'])
    ap.add_argument('--no-expect', action='store_true',
                    help='跳过图像数期望值校验（数据版本不同时使用）')
    args = ap.parse_args()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)
    (dst_root / 'annotations').mkdir(parents=True, exist_ok=True)

    expect = {'train': 6471, 'val': 548}
    for split in args.splits:
        print(f'=== 转换 {split} ===')
        _, images, _ = convert_split(src_root, dst_root, split)
        if not args.no_expect and split in expect and len(images) != expect[split]:
            raise SystemExit(
                f'{split} 图像数 {len(images)} != 期望 {expect[split]}'
                f'（数据版本不同请加 --no-expect）')
    print('全部转换完成')


if __name__ == '__main__':
    main()
