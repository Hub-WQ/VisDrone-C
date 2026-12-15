# Faster R-CNN R50-FPN for the 10 VisDrone classes (seed 123).
# Self-contained MMDetection configuration without external _base_ files.
#
# Protocol:
#   - 640x640 keep-ratio input, seed 123
#   - 80 epochs without early stopping
#   - post-processing: conf=0.001, NMS IoU=0.7, max_det=300
#   - batch=8 (24 GB GPU setting), auto-scaled learning rate
#
# Training augmentation uses random resizing, horizontal flipping, and
# photometric distortion. Final metrics are recomputed with frcnn_metrics.py.
default_scope = 'mmdet'

# ---------- 数据 ----------
dataset_type = 'CocoDataset'
data_root = 'data/VisDrone/coco/'
classes = (
    'pedestrian', 'person', 'bicycle', 'car', 'van',
    'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor',
)
metainfo = dict(classes=classes)
backend_args = None
img_scale = (640, 640)

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomResize', scale=(640, 640), ratio_range=(0.75, 1.25), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

train_dataloader = dict(
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/visdrone_train.json',
        data_prefix=dict(img='train2017/'),
        metainfo=metainfo,
        # min_size=0：与 YOLO 训练口径一致，保留全部小目标；
        # COCO 默认 min_size=32 会丢弃大量 VisDrone 小目标，破坏跨模型可比性
        filter_cfg=dict(filter_empty_gt=True, min_size=0),
        pipeline=train_pipeline,
        backend_args=backend_args,
    ),
)
val_dataloader = dict(
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/visdrone_val.json',
        data_prefix=dict(img='val2017/'),
        metainfo=metainfo,
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args,
    ),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/visdrone_val.json',
    metric='bbox',
    format_only=False,
    backend_args=backend_args,
)
test_evaluator = val_evaluator

# ---------- 模型 ----------
model = dict(
    type='FasterRCNN',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32,
    ),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50'),
    ),
    neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=5,
    ),
    rpn_head=dict(
        type='RPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            # v2：VisDrone 小目标密集，默认 scales=[8] 使 P2 最小锚点 32px，
            # 覆盖不到 640 输入下 5~15px 的小目标（v1 实测 mAP_s 仅 0.022，
            # loss_rpn_cls 降到 0.004 即正锚点稀少）。加 2/4 档后 P2 得到
            # 8/16px 锚点，P3 得到 16/32px，补回小目标召回。
            scales=[2, 4, 8],
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64],
        ),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[1.0, 1.0, 1.0, 1.0],
        ),
        loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=1.0),
    ),
    roi_head=dict(
        type='StandardRoIHead',
        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32],
        ),
        bbox_head=dict(
            type='Shared2FCBBoxHead',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            num_classes=10,
            bbox_coder=dict(
                type='DeltaXYWHBBoxCoder',
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[0.1, 0.1, 0.2, 0.2],
            ),
            reg_class_agnostic=False,
            loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
            loss_bbox=dict(type='L1Loss', loss_weight=1.0),
        ),
    ),
    train_cfg=dict(
        rpn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.7,
                neg_iou_thr=0.3,
                min_pos_iou=0.3,
                match_low_quality=True,
                ignore_iof_thr=-1,
            ),
            sampler=dict(
                type='RandomSampler',
                num=256,
                pos_fraction=0.5,
                neg_pos_ub=-1,
                add_gt_as_proposals=False,
            ),
            allowed_border=-1,
            pos_weight=-1,
            debug=False,
        ),
        rpn_proposal=dict(
            nms_pre=2000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0,
        ),
        rcnn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.5,
                min_pos_iou=0.5,
                match_low_quality=False,
                ignore_iof_thr=-1,
            ),
            sampler=dict(
                type='RandomSampler',
                num=512,
                pos_fraction=0.25,
                neg_pos_ub=-1,
                add_gt_as_proposals=True,
            ),
            pos_weight=-1,
            debug=False,
        ),
    ),
    # 后处理与 ultralytics 8.3.0 val 对齐：conf=0.001 / NMS 0.7 / max 300
    test_cfg=dict(
        rpn=dict(
            nms_pre=1000,
            max_per_img=1000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0,
        ),
        rcnn=dict(
            score_thr=0.001,
            nms=dict(type='nms', iou_threshold=0.7),
            max_per_img=300,
        ),
    ),
)

# ---------- 训练策略 ----------
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0001))

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(
        type='MultiStepLR',
        begin=0,
        end=80,
        by_epoch=True,
        milestones=[53, 73],
        gamma=0.1),
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=80, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# batch=8 时学习率自动缩放到 0.02 * 8 / 16 = 0.01（与 YOLO lr0=0.01 对齐）。
# 必须显式 enable=True：mmengine 里该开关缺省为 False，只写 base_batch_size
# 不会触发缩放，lr 会停在 0.02（实测日志可证）。
# 机制（mmengine 0.10.7 源码已核验）：缩放由 SingleDeviceStrategy.prepare()
# 在 build_optim_wrapper() 之后自动调用 _scale_lr() 完成；Runner 没有
# auto_scale_lr()/scale_lr() 方法，启动器里不要、也无法手动调用。
# 陷阱：若把 optimizer 的 lr 直接改成 0.01 却保留 enable=True，会被二次缩放成
# 0.01 * 8 / 16 = 0.005。两种等价写法二选一：
#   A) lr=0.02 + enable=True  -> 自动缩放得到 0.01（本配置采用）
#   B) lr=0.01 + enable=False -> 硬编码 0.01
auto_scale_lr = dict(enable=True, base_batch_size=16)

# ---------- 运行环境 ----------
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='coco/bbox_mAP',
        max_keep_ckpts=2),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    # 不启用 EarlyStoppingHook：本模型 MultiStepLR 衰减点在 epoch 53/73，
    # val mAP 在首次衰减前会进入平台期，任何 patience<=36 的早停都会在
    # 衰减前误停。实测两例：min_delta 缺省 0.1 时第 16 epoch 被误停；
    # 改为 min_delta=0、patience=15 后，epoch 24 见顶（0.116）后连续不涨，
    # 预计 epoch 39 前后再次误停。YOLO11n 的 results.csv 显示其 patience=15
    # 实际未触发、同样训满 80 轮，因此固定 80 轮才是与 YOLO 真正同口径。
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='DetLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)

log_level = 'INFO'
load_from = None
resume = False

randomness = dict(seed=123, deterministic=False)

work_dir = 'outputs/runs/faster_rcnn_r50_fpn_seed123'
