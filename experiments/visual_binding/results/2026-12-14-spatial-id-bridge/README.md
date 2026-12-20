# Do object-word spatial IDs redirect the final visual query?

The L15 object-word write moved the frozen final-token query coordinates in the intended direction on all 72 trials. The answer switched to the intended color on only 11 trials. Removing the measured plane component reduced this to one. Restoring it after blocking the visual-query change produced five hits, all diagonal.

![Local query gain and paired intervention outcomes](bridge.png)

The shaded band and intervals show 95% scene bootstrap intervals. Controls in the figure use the observed layerwise orthogonal component with matched norm. Higher margins favor the destination over the center. Top-1 compares all six colors.

| Condition | Horizontal /24 | Vertical /24 | Diagonal /24 | Mean margin |
|---|---:|---:|---:|---:|
| Baseline | 0 | 0 | 0 | −9.49 |
| ID write | 1 | 0 | 10 | −3.30 |
| Norm-matched Gaussian L15 write | 0 | 0 | 0 | −9.20 |
| Opposite ID | 0 | 0 | 0 | −9.16 |
| Remove plane | 0 | 0 | 1 | −5.65 |
| Remove matched observed component | 1 | 0 | 8 | −3.72 |
| Remove matched Gaussian component | 1 | 0 | 10 | −3.23 |
| Block visual Q change | 0 | 0 | 0 | −6.59 |
| Restore plane | 0 | 0 | 5 | −4.45 |
| Restore matched observed component | 0 | 0 | 0 | −6.05 |
| Replay full Q change | 1 | 0 | 10 | −3.30 |

All 72 baseline rows selected the center. The ID write left 57 at the center and sent four to other answers. It raised the mean margin by 6.19 logits [5.27, 7.06]. Removing the plane cost 2.35 logits [1.93, 2.76], or 1.93 [1.45, 2.41] more than the matched observed subtraction. Both zero and replay checks passed on every row.

Blocking the induced visual-Q change cost 3.29 logits [2.71, 3.84]. Restoring only the plane regained 2.14 [1.67, 2.60], exceeding matched restoration by 1.60 [0.97, 2.23]. This recovers 65.0% [57.7%, 70.8%] of the **blocked mean margin difference** (ratio of means with paired scene resampling). Other effects remain when Q is blocked. This ratio does not measure the share of all spatial reasoning mediated by the plane.

The frozen projection captured 39.6% of pooled squared Q change. Both active coordinates had the correct sign on every diagonal. The largest positive individual contributions to mean stacked gain came from L23 H11, L22 H25 and L22 H7 (zero-based). These are descriptive rankings. The L15 edit norm relative to the receiver averaged 36%, 39% and 52% for horizontal, vertical and diagonal moves. The diagonal advantage therefore cannot be attributed to composition alone. The present data support a partial route for this induced effect, with weak cardinal steering. They do not establish that natural object binding requires this route.

## Design

We adapted [Kang et al., Eqs. 2–4](https://arxiv.org/pdf/2601.12626) and the [authors' extraction code](https://github.com/Raphoo/linear-mech-vlms/tree/1c034d6ecbe1494c450d412f52fdf98e4a4c51c2/spatial_id_derivation) to Qwen2-VL-7B-Instruct. We varied the location of one colored shape across 16 unmarked positions in a 448 px square. Both axes use coordinates −1, −1/3, 1/3, 1 in units of one third of the image width, positive right and down. Each of 24 groups (six per shape) keeps shape, color and background fixed. The 24 groups contain 23 distinct shape/color/background combinations. We recorded the L15 output residual at the last token of the object name in “Is there a {shape}?” and subtracted each group's 16-position mean before averaging groups by position.

The transfer test uses the [original query plane](../2026-12-05-spatial-axes/README.md) without refitting. Receivers have four distinct shapes and colors on a marked grid. The prompt always asks for the center shape's color. At the last token of its name, we add the scaled target ID minus the equally scaled center ID. Each missing zero coordinate is interpolated by averaging the two nearest grid coordinates. This changes the paper's objects, backgrounds, steering contrast, scale convention and task. Unlike the [cardinal-only L15 write](../2026-12-06-l15-spatial-write/README.md), the upstream ID table includes diagonal positions. This experiment tests transfer across prompts and scenes, not novel diagonal composition.

The seed is 20261214 for extraction, plus one for eight calibration groups and plus two for 24 test groups. Each quadrant occurs six times in testing. Calibration uses only horizontal and vertical targets, ranking by six-color top-1 hits then target-minus-center logit margin. Scales 0.5, 1, 2 and 4 achieved 0, 0, 0 and 2 hits out of 16. We retained scale 4, the largest tested. Testing uses identical receiver batches of three per scene and no further tuning.

## Interventions and checks

For each scene and destination we take the ID-induced change in the final prompt token's pre-mRoPE Q across L17–27. Let the stacked change be a column vector $d$ and the restricted frozen axes be $A\in\mathbb R^{39424\times 2}$. The coordinates are $A^+d$ and the projected change is $p=AA^+d$. The [projection helper](../../steering/rescue_spatial_plane.py) constructs observed and Gaussian controls orthogonal to each layer's two axes, rescaled to the projected change's norm separately in each layer. The Gaussian control uses the helper's fixed seed across scenes. Only visual-edge scores are edited. Text scores and values remain live.

- **Removal** subtracts the fixed projected change from live Q during a second ID write. Later layers can compensate. Controls subtract the matched observed or Gaussian component.
- **Block** keeps the ID write but replaces visual-edge queries at all 11 layers by their no-write counterparts. **Restore** adds only the measured plane component to those baseline queries. A separate restoration uses the matched observed component. This uses information from the ID forward and tests sufficiency conditional on the upstream write.
- **Replay** restores the entire measured change. Replay and zero-delta checks require exact equality of the six candidate logits to the ID run. The opposite-ID control uses the opposite grid position, which is vacant in the receiver. It is a specificity check, not a test of successful reverse targeting.

The analysis averages three moves per group before resampling 24 groups 10,000 times for paired percentile intervals. These intervals condition on one ID table, one calibration split, one checkpoint and the original frozen fit. Per-head contributions sum to the stacked aligned coordinate gain. Layer-local gains instead refit only the projection coefficients on each layer's restriction of the frozen axes. Neither diagnostic tests head necessity.

## Reproduction

Run from the repository root with the frozen fit and its reference in `output/binding_circuit/`. Collection replaces the two local raw files. The [GPU run](https://modal.com/apps/cnwangyuhan/main/ap-rMsNLRDWAIzpF7iV5EojrK) used the existing read-only model cache. The JSON archive contains prompts, scene assignments, calibration, logits and mask attention. The NPZ contains extraction residuals, full Q changes and axes. [Metrics](metrics.json) includes input hashes, run metadata and scene-level margins.

```sh
.venv/bin/modal run -m experiments.visual_binding.steering.spatial_id_bridge
.venv/bin/python -m experiments.visual_binding.steering.analyze_spatial_id_bridge
```
