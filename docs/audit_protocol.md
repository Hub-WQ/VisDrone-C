# Generation-Validity Audit Protocol

The audit separates an observed composite interaction into four possible
interpretations: a real degradation interaction, an implementation artifact,
a commuting (no detectable order effect) condition, and an undetermined case.

## Audit inputs

For each case and severity, the audit uses paired images rendered from the same
source image with identical component parameters and shared random fields.
Detection outputs are evaluated on the same image set and model instance.

## Checks

1. **Order exchangeability**: compare forward and reverse application of the
   same components. The endpoint metric is the mAP50 difference
   \(\Delta_{\mathrm{order}} = A_{\mathrm{forward}} - A_{\mathrm{reverse}}\).
2. **Renderer sensitivity**: replace the painted rain implementation with
   additive and physically motivated near-field renderers under matched
   parameters and image content.
3. **Parameter continuity**: scan renderer parameters and verify a continuous,
   interpretable response rather than a sign jump caused by an implementation
   threshold.
4. **Synthetic-to-real dose alignment**: compare synthetic brightness,
   contrast, and degradation distributions with available real-image subsets;
   report the extrapolation scope rather than treating synthetic severity as a
   universal dose.

## Audit outcomes

| Outcome | Interpretation |
| --- | --- |
| `REAL` | Stable order-sensitive difference consistent with the physical operator domain |
| `ARTIFACT` | Difference attributable to renderer implementation or order-dependent pipeline behavior |
| `COMMUTES` | No order effect beyond the pre-registered equivalence margin |
| `UNDETERMINED` | Evidence is insufficient or conflicting |

The order case pre-registration is preserved in
`evidence/FROZEN_PREREG.md`. External-protocol freezing is preserved in
`evidence/external/FROZEN_EXTERNAL_V1.md`.

## Artifact interpretation boundary

`Delta_max` remains a valid descriptive quantity for a fixed renderer,
parameter set, and application order. An `ARTIFACT` outcome limits mechanism
attribution: the observed extra loss cannot be interpreted as an invariant
physical coupling without evidence that it survives renderer replacement and
order control.

## Implementation map

- Order rendering and endpoints: `analysis/order_shared_render.py`,
  `analysis/infer_order_shared.py`, `analysis/evaluate_order_detections.py`.
- Order inference and correction: `analysis/bootstrap_order_shared.py`,
  `analysis/bootstrap_order_weighting_sensitivity.py`.
- Renderer and dose audit: `analysis/render_audit_grids.py`,
  `analysis/render_c2_alpha_grid.py`, `analysis/render_c2_factor.py`,
  `analysis/analyze_render_audit.py`.
- C2 interaction/factor bootstrap: `analysis/bootstrap_c2_interaction.py`,
  `analysis/bootstrap_c2_factor.py`.
- Signal/noise control: `noise_exp/gen_lowlight_noise_conditions.py`,
  `analysis/bootstrap_signal_noise.py`.
