# Reproducibility Guide

## Environment

The frozen results were generated with:

- Python 3.10.8
- NumPy 1.26.4, OpenCV 4.11.0.86, PyYAML 6.0.3
- PyTorch 2.2.0+cu121, torchvision 0.17.0+cu121
- Ultralytics 8.3.0
- MMEngine 0.10.7, MMCV 2.2.0, MMDetection 3.3.0
- pycocotools 2.0.11, SciPy 1.15.3

The checked-in code also includes compatibility handling for NumPy 2.x and
Windows text encodings, but the pinned environment is the release reference.

## Paths

All data and runtime outputs are separated from source code:

- `data/VisDrone/`: official VisDrone2019-DET train/val images and annotations.
- `data/VisDrone-C/`: generated base conditions.
- `data/generated/`: component-shared order pairs, audit grids, and ordinal
  sensitivity renders.
- `data/detections/`: saved detection JSON/NPZ inputs to the analytics.
- `data/external/`: external datasets obtained from original providers.
- `outputs/runs/`: trained checkpoints and Ultralytics/MMDetection runs.
- `outputs/v3_order_shared/`: regenerated analysis outputs.
- `outputs/analysis/`: regenerated decomposition and bootstrap outputs.

Override the defaults when needed:

```bash
export VISDRONE_C_ROOT=/path/to/VisDrone-C
export VISDRONE_C_DATA_ROOT=/path/to/data
export VISDRONE_C_OUTPUT_ROOT=/path/to/outputs
```

## 1. Prepare VisDrone

1. Download VisDrone2019-DET train and validation archives from the official
   VisDrone distribution.
2. Unpack them under `data/VisDrone/`.
3. Convert annotations and create `visdrone.yaml`:

```bash
python scripts/01_download_visdrone.py
python scripts/02_dedup.py
```

The deduplication step records perceptual-hash duplicates and cross-split
leakage in `outputs/logs/dedup_log.json`.

## 2. Generate the 124 base conditions

```bash
python scripts/03_generate_corruptions.py
python scripts/gen_attribution_conditions.py
python f2_pack/gen_f2_matrix.py
```

These commands produce:

- 70 single-degradation and 24 canonical composite conditions.
- 11 low-light attribution controls.
- 18 F2 pairwise interaction conditions.
- The `clean` reference condition.

The low-light signal/noise control used by the audit is generated separately:

```bash
python noise_exp/gen_lowlight_noise_conditions.py
```

## 3. Train and evaluate model instances

YOLO11n and YOLO11s seeds:

```bash
python scripts/05_train_yolo.py --model n --seed 42
python scripts/05_train_yolo.py --model s --all-seeds
python analysis/train_extra_yolo11n_seeds.py
```

RT-DETR-L seeds:

```bash
python train_rtdetr.py --data data/VisDrone/visdrone.yaml
python analysis/train_extra_rtdetr_l_seeds.py
```

Faster R-CNN data preparation and training:

```bash
python frcnn/convert_visdrone_coco.py
python frcnn/train_faster_rcnn.py frcnn/faster_rcnn_r50_fpn_visdrone.py
python frcnn/train_faster_rcnn.py frcnn/faster_rcnn_r50_fpn_seed123.py
python frcnn/train_faster_rcnn.py frcnn/faster_rcnn_r50_fpn_seed456.py
```

Evaluate each model instance on the benchmark conditions using the CLI
documented by `scripts/06_eval_corruptions.py` and
`frcnn/frcnn_eval_corruptions.py`. The saved detection files are the input to
the aggregate scripts.

## 4. Aggregate benchmark results

```bash
python analysis/combine_all124_models.py --help
python analysis/validate_all124_12.py --help
python analysis/analyze_unique_composites.py --help
python analysis/evaluate_size_metrics_12.py --help
python decomposition_pack/decompose_interaction.py --help
python decomposition_pack/bucket_agg_bootstrap_letterbox.py --help
python analysis_pack/bootstrap_ci_visdrone.py --help
```

The final packaged counterpart of the combined metrics is
`results/benchmark/all124_12/`. The `unique_composites_33_12.json` summary also
reports `canonical_summary`, `nominal_summary`, and
`repeated_realization_summary`, which back the 369/396 and 440/504 counts and
the 71/108 repeated-realization sign-stability count used in the manuscript.

## 5. Run the order and renderer audit

Generate the 21 component-shared order endpoints, run inference, evaluate
detections, and compute paired video-block intervals:

```bash
python analysis/order_shared_render.py --help
python analysis/infer_order_shared.py --help
python analysis/evaluate_order_detections.py --help
python analysis/bootstrap_order_shared.py --help
python analysis/summarize_order_shared.py --help
```

For renderer and parameter continuity:

```bash
python analysis/render_audit_grids.py --help
python analysis/render_c2_alpha_grid.py --help
python analysis/render_c2_factor.py --help
python analysis/analyze_render_audit.py --help
python analysis/bootstrap_c2_interaction.py --help
python analysis/bootstrap_c2_factor.py --help
```

## 6. External validation

Prepare external datasets under `data/external/` from their official sources.
The frozen split lists are in `data/manifests/external/`.

```bash
python analysis/build_external_dataset.py --help
python analysis/infer_external_transfer.py --help
python analysis/evaluate_external_predictions.py --help
python analysis/compress_external_predictions.py --help
python analysis/bootstrap_external_rank.py --help
python analysis/analyze_external_transfer.py --help
python analysis/analyze_external_weighted_rank.py --help
python analysis/analyze_external_maxdet_sensitivity.py --help
python analysis/finalize_external_replication.py --help
```

Real-fog validation:

```bash
python analysis/compute_hazydet_real_neighbors.py --help
python analysis/evaluate_hazydet_pycoco.py --help
python analysis/summarize_hazydet_pycoco.py --help
```

## 7. Training augmentation branch

The controlled augmentation code is in `train_order_aug.py`,
`train_order_aug_rtdetr.py`, `analysis/train_multiseed_order_aug.py`, and
`analysis/train_extra_branch.py`. Its final summaries are under
`results/training/`.

## Provenance and checksums

- `evidence/FROZEN_PREREG.md`: pre-registered order-audit predictions and rules.
- `evidence/FINAL_SHA256SUMS`: original final-artifact checksum list.
- `evidence/cloud_verify_final2_report.txt`: numerical verification report.
- `evidence/external/FROZEN_EXTERNAL_V1.md`: frozen external protocol.
- `SHA256SUMS.txt`: checksums for every packaged file.

The original frozen evidence files may contain analysis-server paths. Those
strings are preserved intentionally as provenance; runnable code uses portable
paths.

`evidence/FINAL_SHA256SUMS` is the manifest of the full analysis workspace.
Files described in that manifest as intermediate detection or pre-merge
metrics are intentionally not redistributed; every packaged artifact that
overlaps the manifest is preserved byte-for-byte.
