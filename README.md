# VisDrone-C

VisDrone-C is a composite-degradation benchmark and generation-validity audit
framework for UAV remote-sensing object detection. It evaluates whether
composite degradation causes damage beyond the strongest single component and
whether an observed interaction is attributable to a physical degradation
mechanism, a rendering implementation, or the order in which operators are
applied.

This repository is the public code and aggregate-results release. It is designed
for inspection, reuse, and reproduction without redistributing third-party
datasets, generated image sets, model checkpoints, or large detection
intermediates.

## What is included

- Deterministic degradation operators and protocol configuration.
- Base benchmark generation scripts for the 124 VisDrone-C conditions.
- Order-shared rendering, inference, paired block bootstrap, and C2 renderer
  audit scripts.
- Evaluation and aggregation code for the 12 fixed model instances across four
  detection paradigms.
- External-validation and real-fog analysis scripts and frozen manifests.
- Final aggregate tables and JSON summaries used by the manuscript.
- Pre-registration and checksum evidence, plus self-contained regression tests.

## What is intentionally not included

- VisDrone source images or generated VisDrone-C images.
- UAVDT, DroneVehicle, HazyDet, or other third-party images.
- Model weights (`*.pt`, `*.pth`) and training caches.
- Per-image detection files and failed, preliminary, quarantine, or smoke runs.
- Run logs, PID files, local environment files, and obsolete archives.

Obtain third-party datasets from their official providers and follow their
licenses. See [data/README.md](data/README.md) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Repository layout

| Path | Purpose |
| --- | --- |
| `configs/corruptions.yaml` | Frozen 14-family degradation and composite configuration |
| `utils/` | Degradation operators, detection storage, evaluation helpers, and portable paths |
| `scripts/` | Dataset preparation, base-condition generation, training, and evaluation |
| `f2_pack/` | 18-condition systematic pairwise interaction matrix |
| `noise_exp/` | Low-light signal/noise control generator |
| `analysis/` | Order audit, C2 renderer audit, external analysis, scale analysis |
| `analysis_pack/` | Paired overall-robustness bootstrap |
| `decomposition_pack/` | Decomposition and scale-bucket analysis |
| `frcnn/` | MMDetection configurations and Faster R-CNN evaluation interface |
| `order_cases/` | Shared cache and frozen order-audit protocol |
| `vendor/` | Vendored MIT-licensed `remotezip` helper for range downloads |
| `data/manifests/` | Attribution, F2, and frozen external-split manifests |
| `results/` | Final aggregate results corresponding to the manuscript |
| `evidence/` | Frozen pre-registration, verification reports, and checksums |
| `docs/` | Protocol and reproducibility documentation |
| `tests/` | Runnable regression and cache-equivalence tests |

## Benchmark at a glance

- Fixed source set: 548 images from the VisDrone-DET validation split.
- Base evaluation space: 124 conditions per model instance.
  - 1 clean condition.
  - 70 single-degradation conditions (14 families x 5 severities).
  - 24 canonical composite conditions (C1-C8 x 3 severities).
  - 11 low-light attribution controls.
  - 18 systematic F2 pairwise conditions.
- Order audit: 21 forward/reverse endpoints from seven composite cases at
  L1-L3.
- Detection models: 12 fixed instances from YOLO11n, YOLO11s, RT-DETR-L, and
  Faster R-CNN R50-FPN (three seeds per architecture).
- Main metrics: mAP50, mAP50:95, relative decline (RD), and the excess-damage
  statistic `Delta_max = RD(composite) - max(RD(component_1), RD(component_2))`.

The benchmark condition breakdown and evaluation protocol are documented in
[docs/benchmark_protocol.md](docs/benchmark_protocol.md).

## Final aggregate results

| Directory | Contents |
| --- | --- |
| `results/benchmark/all124_12/` | 12 x 124 metrics, model/family summaries, 33 unique composite units |
| `results/order/` | 21-endpoint order bootstrap, pooled/model tables, seed sensitivity |
| `results/audit/` | C2 interaction/factor analysis, renderer audit, signal/noise controls |
| `results/external/` | UAVDT/DroneVehicle rank transfer, dose, class, maxDets sensitivity |
| `results/real_world/` | HazyDet/RD-DTS real-fog validation and leak-sensitivity data |
| `results/scale/` | Letterbox and pixel-space scale decomposition summaries |
| `results/bootstrap/` | Paired overall-robustness intervals |
| `results/training/` | Multi-seed and augmentation-branch summaries |

`results/benchmark/all124_12/all124_metrics_12.json` retains the original
`detection_path` field as provenance. Those absolute paths refer to the
analysis environment and are not needed to read the aggregate metrics.

## Environment

The frozen release was produced with Python 3.10.8. Core package versions are
listed in [requirements.txt](requirements.txt); optional MMDetection packages
are listed in [requirements-mmdet.txt](requirements-mmdet.txt).

```bash
python -m venv .venv
# Activate the environment for your shell.
python -m pip install -r requirements.txt
```

For a CUDA 12.1 environment matching the release, install PyTorch first:

```bash
python -m pip install torch==2.2.0 torchvision==0.17.0 \
  --index-url https://download.pytorch.org/whl/cu121
```

Install the Faster R-CNN dependencies only when running the MMDetection
branch. Install an `mmcv` wheel compatible with your PyTorch/CUDA version, then
install [requirements-mmdet.txt](requirements-mmdet.txt).

## Quick start

Run commands from the repository root. Paths are portable and can be overridden
with `VISDRONE_C_ROOT`, `VISDRONE_C_DATA_ROOT`, and
`VISDRONE_C_OUTPUT_ROOT` (see [utils/paths.py](utils/paths.py)).

1. Download VisDrone2019-DET train/val from the official provider and unpack it
   under `data/VisDrone/`.
2. Prepare YOLO-format labels and the 94 base conditions:

```bash
python scripts/01_download_visdrone.py
python scripts/02_dedup.py
python scripts/03_generate_corruptions.py
python scripts/gen_attribution_conditions.py
python f2_pack/gen_f2_matrix.py
```

3. Train the 12 fixed model instances with the protocol in
   [docs/reproducibility.md](docs/reproducibility.md).
4. Generate and analyze order pairs:

```bash
python analysis/order_shared_render.py --help
python analysis/infer_order_shared.py --help
python analysis/evaluate_order_detections.py --help
python analysis/bootstrap_order_shared.py --help
python analysis/summarize_order_shared.py --help
```

5. Run the audit and external-validation analyses listed in
   [docs/audit_protocol.md](docs/audit_protocol.md) and
   [docs/reproducibility.md](docs/reproducibility.md).

All scripts provide command-line help. Default output locations are under
`outputs/`; the curated release results live under `results/`.

## Verification

Verify the packaged files against the included checksum manifest:

```bash
python scripts/verify_checksums.py
```

Run the self-contained regression tests:

```bash
python tests/test_analyze_external_transfer.py
python tests/test_analyze_render_audit.py
python tests/test_analyze_unique_composites.py
python tests/test_bootstrap_cache.py
python tests/test_bootstrap_order_weighting.py
python tests/test_combine_all124_models.py
python tests/test_compress_external_predictions.py
python tests/test_render_order_seed_sensitivity.py
python tests/test_summarize_order_shared.py
```

`tests/test_evaluate_external_predictions.py` additionally requires
`pycocotools` from [requirements.txt](requirements.txt).

## Citation and license

Citation metadata is provided in [CITATION.cff](CITATION.cff). Code in this
repository is released under the MIT License in [LICENSE](LICENSE). Dataset
images and external data remain subject to their original licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
