# Benchmark Protocol

## Source set

VisDrone-C uses all 548 images from the VisDrone2019-DET validation split as
the fixed source set. Each degradation condition is rendered from the same
source image and reuses the original annotations.

## Condition space

The 124 base conditions per model instance are:

| Group | Count | Definition |
| --- | ---: | --- |
| Clean | 1 | Unmodified VisDrone-DET validation image |
| Single degradation | 70 | 14 families x 5 severity levels (L0-L4) |
| Canonical composite | 24 | 8 composites (C1-C8) x 3 severity levels (L1-L3) |
| Low-light attribution | 11 | Low-light LUT applied after a fixed single degradation |
| F2 pairwise matrix | 18 | 6 component pairs x 3 severity levels |

The 14 single-degradation families are low light, overexposure, contrast drop,
motion blur, Gaussian blur, Gaussian noise, salt-and-pepper noise, fog, rain,
snow, lens flare, JPEG compression, resolution drop, and color shift.

The seven order-audit cases (C1-C7) are evaluated at L1-L3, giving 21 paired
forward/reverse endpoints. C8 is a four-component composite and is excluded
from the order-attribution family because its full permutation space is not
enumerated.

## Deterministic rendering

Single conditions use a stable seed derived from the configured base seed, the
condition name (`zlib.crc32`), and the image index. Composite conditions pass
the same base seed plus component index to each component operator. Reusing the
same source image, parameters, and seed makes the image set reproducible.

The component-shared order audit uses the same random field for each component
in the forward and reverse orders. This removes realization noise from the
order comparison and isolates the effect of operator order.

## Model instances

Twelve fixed model instances are evaluated:

- YOLO11n: seeds 42, 123, 456.
- YOLO11s: seeds 42, 123, 456.
- RT-DETR-L: seeds 42, 123, 456.
- Faster R-CNN R50-FPN: seeds 42, 123, 456.

The four architectures represent lightweight one-stage, standard one-stage,
transformer/query-based, and two-stage detection paradigms.

## Evaluation metrics

- mAP50 and mAP50:95 computed with the COCO evaluator (`max_det=300` by
  default).
- Relative decline for condition \(c\):
  \(\mathrm{RD}(c) = (A_{\mathrm{clean}} - A_c) / A_{\mathrm{clean}}\).
- Excess damage beyond the strongest component:
  \(\Delta_{\max} = \mathrm{RD}(\mathrm{composite}) -
  \max(\mathrm{RD}_1, \mathrm{RD}_2)\).

`Delta_max` is an excess-damage quantity; it is not by itself a test of strict
superadditivity relative to an additive baseline.

## Statistical unit

Order and interaction uncertainty is reported with paired resampling. The
primary order analysis uses video-block bootstrap with 76 VisDrone video
blocks, B=10,000 draws, and seed 42. Image-level and size-weighted resampling
are retained as sensitivity analyses.
