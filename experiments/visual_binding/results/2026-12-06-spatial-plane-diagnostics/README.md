# Layer and head localization of the frozen spatial edit

![Per-head energy by spatial axis and cumulative concentration](head-energy.png)

Each cell is the squared norm of one 128-dimensional axis block divided by the total squared norm of that axis across L16–27 and all 28 heads. The curves independently rank heads for each axis. The GPU subset ranking instead ranks the mean of both normalized energies once, before behavioral evaluation.

## Design

The steering experiment uses the 24 reference-layout scene groups from the [frozen-axis evaluation](../2026-12-05-spatial-axes/GENERALIZATION.md). All edited conditions use the same center prompt and image, the frozen axes, and scale 2. In an enabled head, the visual logits come from the corresponding baseline query plus its original edit block. Disabled heads retain their live scores, including any changes caused by upstream edited heads. All text scores and all values remain live. The evaluated masks are the complete edit, L18–24 inclusive, the complementary layers, 34 high-energy heads, and 84 high-energy heads. For each head budget there are three seeded random controls with the same number of enabled heads in each layer. No retained block is amplified.

The steering margin is the target color logit minus the strongest other color present in the image. Margin gains use the common native receiver as reference. Ratios divide the mean subset gain by the mean full-edit gain separately for each move. Confidence intervals resample entire scene groups.

The [fixed receiver transfer](../2026-12-06-native-query-translation/README.md) reuses the same 64 receiver images, prompt, raw donor queries, model revision, and stacked projection $P$ on L16–27. Alongside the previous conditions, add `native_start + (I - P) delta` at its measured norm. This is equivalent to `native_end - P delta` before model dtype conversion. The transfer margin is destination minus origin. The interaction is the full-increment margin minus the two component margins plus the native-start margin. Resampling keeps both layouts and both directions from each donor scene together.

## Results

Across 336 heads the axis-normalized energy profiles have Pearson correlation 0.982 and Spearman correlation 0.980. Ranking each axis separately gives 30 shared heads among the top 34 and 80 among the top 84. The cosine of the full edit vectors is 0.203. The jointly ranked 34 heads carry 34.9% of horizontal energy and 33.5% of vertical energy. The 84-head subset carries 62.5% and 60.9%, respectively. L23 head 11 has the largest individual share along both axes (2.15% and 1.76%). The L18–24 window carries 63.0% and 61.6%.

| Enabled heads | Horizontal top-1 | Vertical top-1 | Diagonal top-1 | Full margin gain retained (H / V / D) |
|---|---:|---:|---:|---:|
| Full L16–27 | 14/24 | 19/24 | 24/24 | 100% / 100% / 100% |
| L18–24 only | 9/24 | 17/24 | 24/24 | 79% / 81% / 76% |
| Window complement | 0/24 | 0/24 | 0/24 | 40% / 42% / 41% |
| Top 34 | 1/24 | 0/24 | 2/24 | 46% / 51% / 49% |
| Top 84 | 11/24 | 19/24 | 24/24 | 85% / 89% / 88% |

The top 34 heads outperform the mean layer-matched random control by 3.07 / 4.37 / 5.31 logits. The top 84 outperform the corresponding control by 4.75 / 6.14 / 7.92 logits. All six paired 95% scene-bootstrap intervals are above zero. Energy ranking identifies a subset that preserves much of the edit effect. Window-complement edits still improve margins despite yielding zero top-1 hits. The window and complement results come from separate nonlinear forwards. They describe the steering assay, with ordinary inference dependence assessed separately in the [native ablation](../2026-12-06-native-binding-ablation/README.md).

| Fixed-receiver query | Destination top-1 | Mean destination − origin margin | Mean margin gain from native start |
|---|---:|---:|---:|
| Native start | 0/64 | −4.09 | 0.00 |
| Start plus planar component | 15/64 | −1.71 | +2.38 |
| Start plus orthogonal component | 2/64 | −3.56 | +0.52 |
| Native end | 24/64 | −1.21 | +2.87 |

The planar component alone reproduces about 83% of the mean full margin gain and 15 of 24 native switches. The standalone orthogonal component has a smaller positive mean effect. The paired margin interaction is −0.026 logits with a 95% scene-bootstrap interval of [−0.118, +0.066]. Near-additive mean margins can coexist with different top-1 counts because the rank threshold is nonlinear.

All four transfer conditions in this table are from the same new forward passes. Receiver inputs match the stored study, but the added query enlarged the batch, and the rerun gives 24 native-end switches versus 22 in the archived run. The largest archived candidate-logit difference is 1.375. The interaction uses only the internally paired rerun, and the source of the replay shift was not isolated.

[Completed GPU run](https://modal.com/apps/cnwangyuhan/main/ap-ho4aqfGHfxnPRQXuW0bxKp) · [Metrics](metrics.json)

## Reproduction

The frozen fit and translation run must be available under `output/binding_circuit`. The analysis command without `--run` renders the energy figure without a model forward.

```bash
modal run -m experiments.visual_binding.steering.spatial_plane_diagnostics
python -m experiments.visual_binding.steering.analyze_spatial_plane_diagnostics \
  experiments/visual_binding/results/2026-12-06-spatial-plane-diagnostics \
  --run output/binding_circuit/spatial-plane-diagnostics.json.gz
```
