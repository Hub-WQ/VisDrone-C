# VisDrone-C External Transfer Protocol V1

Frozen on 2026-11-12 before computing any external detection outcome.

## 1. Scientific question

This experiment tests whether degradation-family rankings, composite interaction
signs, and operator-order signs estimated on VisDrone-C reproduce on external UAV
data when the detector is trained only on clean VisDrone-DET and is then frozen.

No external image is used for training, checkpoint selection, threshold tuning,
calibration, or post-hoc subset selection.

## 2. Frozen models

Only the four seed42 models below are used for the main external transfer study.

| Role | Weights | SHA256 |
|---|---|---|
| YOLO11n | `/root/autodl-tmp/antiuav_outputs/runs/yolo11n_seed42/weights/best.pt` | `e528ceee3ec4c27717b7add2f02d10739af7890da446c64fce195b308f0be10b` |
| YOLO11s | `/root/autodl-tmp/antiuav_outputs/runs/yolo11s_seed42/weights/best.pt` | `79b0f3158819266aafa28d9bacfc208b3f6077bf59697e090eb2fcf1ee1effca` |
| RT-DETR-L | `/root/autodl-tmp/antiuav_outputs/runs/rtdetr_l_seed42/weights/best.pt` | `0521d58b4fd3fda6bdfe69b7835cbd3ea30b84be96a00188eef6b7f9be75e537` |
| Faster R-CNN R50-FPN | `/root/autodl-tmp/runs/faster_rcnn_r50_fpn_seed42_v2/best_coco_bbox_mAP_epoch_63.pth` | `976f99ac14c0ec45e8ec69453bdfc300a55715b81182964984cf8be5ddea856a` |

Inference protocol:

- input size 640, letterbox/keep-ratio;
- confidence 0.001;
- NMS IoU 0.7;
- max_det 300;
- YOLO/RT-DETR use the same Ultralytics validation pipeline as the original
  experiment, with GPU AMP/FP16; RT-DETR batch is 8. To avoid per-image txt I/O,
  predictions are captured from the validator's COCO `jdict`. A same-run audit
  on 50 images produced identical 1,165 detections and identical mAP50 for the
  jdict and `save_txt` paths (absolute difference 0.0);
- Faster R-CNN uses its existing mmdet keep-ratio pipeline, batch 8, FP32;
- no test-time augmentation and no per-dataset threshold changes;
- metrics are computed with pycocotools, not the project's legacy custom AP.

A clean-image reconciliation confirmed that the legacy AP overstates COCO mAP50
by approximately 0.021-0.031 on the four seed42 models, so v3 conclusions use
COCO consistently.

## 3. Frozen external datasets

### 3.1 UAVDT

Dataset role: primary external UAV detection domain.

- Official split source: UAVDT `M_attr/test` sequence list.
- Official DET/MOT test sequences: 20.
- Frozen clean/daylight subset: intersection of the official test sequences and
  the dataset's `daylight` weather attribute.
- 12 sequences, 1,992 frames, 50,196 GT boxes.
- Sequences: `M0208, M0209, M0403, M0601, M0602, M0606, M0801, M0802, M1301,
  M1302, M1303, M1401`.
- Each sequence contributes 166 frames.
- Class mapping: car -> VisDrone class 3, truck -> 5, bus -> 8.
- Ignore rectangles remain ignore regions and must be represented as COCO crowd
  annotations, not ordinary negative labels.
- Block-bootstrap unit: source sequence.
- Manifest: `/root/autodl-tmp/antiuav_outputs/v3_order_shared/freeze/UAVDT_day_test_manifest.json`.
- COCO GT SHA256:
  `122238787663052ccad46485ccd8050316d1315165a733755f1eaf3c0ae39d15`.
- The frozen GT contains 50,196 non-crowd boxes and 12,159
  category-expanded crowd records from 4,053 ignore rectangles.

This subset does not include UAVDT night or fog frames. It is a clean/daylight
test subset, not the full all-weather UAVDT test population.

### 3.2 DroneVehicle RGB

Dataset role: second primary external UAV detection domain.

- Official split source: UA-CMDet `filename_test.txt`, 8,980 test IDs.
- Official night source: DroneVehicle-Night test, 6,013 IDs.
- It was verified that all 6,013 night IDs are contained in the 8,980 official
  test IDs.
- Frozen daylight/non-night subset: exact set difference, 2,967 IDs. The rule
  uses only dataset membership and is independent of detector outcomes.
- RGB only; infrared is not used.
- Archive: official DroneVehicle release mirrored at
  `https://www.kaggle.com/api/v1/datasets/download/brendanalvey/visdrone-dronevehicle`.
- Archive compressed size: 14,014,242,263 bytes.
- Archive MD5/ETag: `155f047cc8d23d1b2d9877c3c5ff3c16`.
- Official test-list SHA256:
  `68b81a618d97afab8cfc9a43fcaf3f54ed1cc6c3e3e3763af61090fc3c434578`.
- Frozen day-list SHA256:
  `c6e1e75b0c7194f2502a9a28fd95ed0680dc7135880eb0216f01a0df1fe5c1a2`.
- Source entries: `VisDrone-DroneVehicle/test/testimg` and `test/testlabel`.
- Strip the original 100 px white border and use the content region 640 x 512.
- Exact mappings: car -> 3, van -> 4, truck -> 5, bus -> 8.
- `freight_car` has no VisDrone class. Its boxes are retained only as COCO crowd
  ignore regions.
- Because the release does not provide a trustworthy sequence identifier for
  every test frame, the primary bootstrap unit is a pre-registered contiguous
  numeric-ID run. Runs are formed after sorting IDs and splitting whenever the
  numeric gap exceeds 10. This yields 78 runs (minimum 2, maximum 637 frames).
  Image-level bootstrap and a two-stage run/image bootstrap are mandatory
  sensitivity analyses.
- Frozen GT: 45,709 non-crowd boxes and 5,756 category-expanded crowd records.
- Mapped source counts after crop: car 39,472; van 1,413; truck 3,695;
  bus 1,129; freight car 1,439.
- Thirteen original `<point>` objects are excluded because they have zero area;
  one object lies fully outside the content crop and is also excluded.
- COCO GT SHA256:
  `8872e124ac2e0b7cb19b5457b837fd4da522fe464742641c641b913aeee2cdc1`.

The public mirror's declared license and the original dataset terms are not
identical. Any redistribution must follow the original authors' terms; this file
does not reinterpret the mirror license as authority over the source data.

## 4. Transfer-Core 50

Every external clean image set receives exactly the same 50 conditions:

- clean: 1;
- all 14 single-degradation families at L2 and L4: 28;
- C1-C8 at L2 in their canonical component order: 8;
- reverse component order for C1-C7 at L2: 7;
- six F2 component pairs at L2: 6.

Levels refer to the zero-based `corruptions.yaml` indices: a single L2 means
index 2 and a single L4 means index 4. For C1-C7, the composite condition L2
maps through the configured `levels: [1,2,3]` to component Level 2. C8 is the
only exception: its configured `levels: [0,1,2]` makes `C8_L2` map to component
Level 1. Reverse-order and F2 L2 conditions use component Level 2.

Component-shared seed rule:

```
seed(component, level, image) =
    42 + (crc32(component + "_L" + level) mod 100000) + image_index
```

Forward and reverse orders always share component parameters and stochastic
fields. `condition_name` is never part of the component seed. The detailed
condition table is `Transfer-Core50.csv`.

### 4.1 C8 single-degradation anchors

The frozen 50-condition core intentionally contains only single degradations at
L2 and L4. C8, however, maps its components through `levels: [0,1,2]` to
component Level 1. Substituting the available L2 singles would change the
severity and invalidate the C8 extra-degradation calculation. Before any
external AP result was computed, four supplemental anchors were therefore
declared:

```text
low_light_L1
fog_L1
gaussian_noise_L1
resolution_drop_L1
```

They are frozen in `C8-Anchors4.csv` and are used only as the four single-
degradation references for C8 extra degradation. They do not alter the
Transfer-Core 50 family curves, C1-C7 composites, reverse-order comparisons, or
F2 repetitions. The core remains exactly the original 50 conditions; the
supplemental runs make the C8 endpoint internally valid rather than silently
changing its severity.

## 5. Metrics and aggregation

For dataset d, model m, condition c:

```
RD(d,m,c) = (mAP50_clean(d,m) - mAP50(d,m,c)) / mAP50_clean(d,m)
```

The analogous RD for mAP50-95 is mandatory. All clean/degraded comparisons are
paired on the same images.

Report for each dataset and model:

1. clean mAP50 and mAP50-95;
2. absolute and relative degradation for all 14 L2 and 14 L4 cells;
3. class-wise AP for mapped classes and macro/GT-weighted class averages;
4. max_det 100 versus 300 sensitivity;
5. all 50 condition-level values with confidence intervals where estimable.

Do not compare absolute mAP values across datasets. Cross-dataset comparison is
limited to within-dataset RD curves, rankings, signs, and replication tests.

The max_det sensitivity is computed by running pycocotools twice on the same
unfiltered predictions, with `maxDets=[1,10,100]` and
`maxDets=[1,10,100,300]`. COCO applies this limit separately to each
image/category pair; predictions are not pre-truncated by image across classes.

## 6. Confirmatory endpoints

The following families of endpoints are frozen before external outcomes:

1. Spearman rank correlation of 14-family RD curves, separately at L2 and L4,
   between VisDrone-C and each external dataset.
2. Kendall tau for the same two curves.
3. Top-3 family hit rate.
4. Sign agreement of composite extra degradation for unique canonical C1-C8
   cells at L2.
5. Sign/direction agreement of the seven C1-C7 forward-versus-reverse order
   effects at L2.
6. Directional consistency between mAP50 and mAP50-95.

C1/C2/C6 are not counted again as independent conditions merely because F2
contains the same component pair. F2 versions are implementation realizations
of the same pair/severity and are reported separately.

## 7. Uncertainty and multiplicity

- Preflight bootstrap: 1,000 draws.
- Final bootstrap: 10,000 draws.
- Primary resampling unit: source sequence for UAVDT; numeric run for
  DroneVehicle as defined above.
- Use the same resampled block indices for clean, singles, composites, and
  reverse-order conditions within a dataset/model replication.
- Report percentile 95% confidence intervals.
- For the 16 correlation tests (2 datasets x 4 models x 2 severity levels), use
  Benjamini-Hochberg FDR at q=0.05. The exact 16 raw p-values and adjusted values
  must be exported.
- Correlation p-values use a fixed-seed 100,000-draw permutation test of the
  Spearman statistic, with the add-one correction.
- Composite-sign and order-direction agreement are estimation endpoints; if
  converted to tests, their multiplicity family must include all model/dataset
  cells and be declared before execution.
- Do not use Holm and BH interchangeably after seeing results.
- For the component-shared order experiment, the primary multiplicity family
  is the 21 pooled case-by-level order contrasts (7 cases x 3 component levels).
  Benjamini-Hochberg FDR at q=0.05 is primary and Holm over the same 21 tests is
  reported as a sensitivity analysis. The 168 model-by-case-by-level contrasts
  are exported with their own BH and Holm adjustments but are treated as
  model-level detail rather than independent replications.
- Order point estimates are pycocotools mAP50 differences. Their 95% intervals
  use the block-bootstrap FastEval surrogate, paired by source video and shared
  across models. Every task must pass a direct FastEval-versus-naive AP
  self-check; the maximum absolute discrepancy is exported.

## 8. Replication criteria

For a model/dataset to be called rank-replicating at a severity:

- Spearman rho > 0 and its 95% CI excludes 0;
- at least 2 of the VisDrone top-3 families remain in the external top 3;
- mAP50 and mAP50-95 rank directions do not conflict.

For composite signs, report the observed agreement proportion and exact
confidence interval; do not require significance when the unique cell count is
small.

For seven order cases, the pre-registered directional-consistency threshold is
at least 6/7 matching signs. Failure is reported as failure, not removed.

## 9. Stop and exclusion rules

Stop a dataset rather than silently modifying it if:

- an official ID is missing or duplicated;
- image/annotation stem mismatch exists;
- labels are outside allowable class mapping;
- archive/member hashes cannot be audited;
- the clean baseline contains known rain/fog/night images;
- test data would need model-informed filtering.

Allowed exclusions are limited to:

- corrupt/unreadable source files, listed by ID;
- boxes with zero area after documented coordinate conversion;
- non-finite/out-of-frame predictions after documented clipping.

Every excluded file/box is counted in an audit table. No result-dependent
exclusion is allowed.

## 10. Files prohibited from use as clean baselines

- UAVDT fog or night images;
- DroneVehicle-Night images;
- HazyDet `hazy_images`;
- any real rainy-night images without clean pairing and detection labels.

HazyDet remains a separate real-fog boundary experiment, not part of the
two-dataset synthetic Transfer-Core main result.
