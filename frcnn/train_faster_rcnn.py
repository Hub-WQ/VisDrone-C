#!/usr/bin/env python3
"""mmdet Faster R-CNN 训练启动器（等价于 mmdetection 的 tools/train.py 最小版）"""
import argparse

from mmengine.config import Config
from mmengine.runner import Runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config', help='训练配置文件')
    ap.add_argument('--work-dir', default=None, help='覆盖配置中的 work_dir')
    ap.add_argument('--resume', action='store_true', help='从最新 checkpoint 续训')
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    if args.work_dir:
        cfg.work_dir = args.work_dir
    if args.resume:
        cfg.resume = True
    Runner.from_cfg(cfg).train()


if __name__ == '__main__':
    main()
