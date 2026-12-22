# Which spatial modes support direct query steering?

[Qwen2-VL summary](qwen-summary.json) · [LLaVA summary](llava-summary.json) · [Paired checks](checks.json) · [Scene metadata](panels.json) · [Remote run](https://modal.com/apps/cnwangyuhan/main/ap-eOFBiUa59vvADyRgJYyeJ3)

## Spectral truncation

![Motion energy, field fidelity and target retrieval](axes.png)

For LLaVA, including within-head smoothness ranks 9–16 in an eight-mode horizontal command changes the test field cosine from .38 to .89. At fixed centered field norm the requested color wins 20/96 times at rank 8 and 78/96 at rank 16. Vertical hits change from 79 to 74 on the same 48 images. Qwen2-VL reaches 83 horizontal hits by rank 8. This tests sufficiency of truncated external commands. It does not establish necessity of the band for ordinary inference.

| Model and direction | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| LLaVA Motion x | 3 | 20 | 78 | 81 | 79 | 78 |
| LLaVA Motion y | 77 | 79 | 74 | 78 | 81 | 81 |
| LLaVA Referent x | 11 | 19 | 76 | 78 | 80 | 80 |
| LLaVA Referent y | 74 | 75 | 71 | 79 | 78 | 81 |
| Qwen2 Motion x | 53 | 83 | 92 | 93 | 93 | 94 |
| Qwen2 Motion y | 83 | 89 | 95 | 96 | 94 | 91 |
| Qwen2 Referent x | 63 | 87 | 95 | 95 | 95 | 94 |
| Qwen2 Referent y | 72 | 79 | 94 | 96 | 96 | 96 |

Counts use linear commands and equal centered visual score norm per receiver and target. The denominator is 96 per row. At fixed field norm the horizontal Motion gain from 8 to 16 is +60.4 percentage points [51.0, 69.8] for LLaVA and +9.4 [3.1, 15.6] for Qwen2. The difference between models in the horizontal minus vertical change is +62.5 points [51.0, 74.0]. High starting performance limits room for improvement. Intervals resample paired scenes 5,000 times with seed 20261228, conditional on the fits and calibration. They describe these particular checkpoints.

### Controls for strength and rank ordering

![No rescaling](projected.png)

![Equal centered score norm](field.png)

![Equal raw query norm](qnorm.png)

For every model, source and command family, calibrate the **full** command on cardinal IDs 1800–1823. Test independently on IDs 1824–1871, reused across the three layouts. No image bytes overlap between calibration and evaluation. Horizontal and vertical targets compete with one another and the center. The corner layouts have four peripheral objects. Angular layouts have three at equal radius. Use top-1 among six first-token color candidates. Argmax ties follow candidate order. Strict wins, margins, counts conditional on a correct replay baseline and all-target counts are provided separately. Purple spans two LLaVA tokens.

The linear command uses the standardized physical displacement in x and y. The curved family adds the change in standardized squared coordinates. Normalize the two query contributions separately, weight the quadratic part by 0.25, 0.5 or 1, then normalize the combined vector to a norm in {50, 100, 150, 225, 300, 450, 600}. Select by requested hits then summed margin over the best alternative. The same fitted coefficients apply to every truncation. For linear commands the quadratic weight is zero. Both families were measured on every panel. Figures show linear commands for the axial test and curved commands for corners and equal-radius targets.

| Checkpoint | Motion linear norm | Motion curved (weight, norm) | Referent linear norm | Referent curved (weight, norm) |
|---|---:|---|---:|---|
| Qwen2-VL | 450 | .25, 300 | 300 | .50, 300 |
| LLaVA | 450 | .25, 300 | 600 | .25, 600 |

Referent calibration in LLaVA reached the upper norm limit. Commands use all twelve late blocks in the original spectral study, unlike the earlier six-block five-basis intervention. The [Qwen2](../qwen2-laplace/README.md) and [LLaVA](../llava-ab/README.md) analyses provide the operator definitions and donor splits. The geometry study motivated the 8-to-16 comparison before the steering run. Motion and Referent use data beyond axial locations during basis discovery.

Within each head we project the command with V_k V_kᵀ G, using either ascending generalized roughness or descending gain. This retains head-specific coefficients. Each projected edit is applied directly, rescaled to the complete query norm, or rescaled to the complete centered score norm on the receiver. The latter uses keys but no receiver masks or labels. Centering is used to measure and match norm. The intervention adds the uncentered score change. Complete commands are identical under both rankings and run once. Per-rank energy agrees with previously saved values. The projected raw norm can exceed the original because the projection is orthogonal in G.

This distinction matters for Qwen2. At rank 16 the curved Motion edit for corners has mean raw norm 752 versus 300 for the original. Matching the raw norm reduces the centered field norm to 299 versus 972 for the complete command. The same truncated direction gives 4/192 hits under this raw budget, 184/192 without rescaling and 192/192 at matched field strength. This does not retroactively identify the cause of failure of a pooled key-only basis.

## LLaVA experiment C. Axial fitting and composition

![Composition controls](composition.png)

The [original scene generator](../../steering/spatial_axes.py) fixes the shape task and splits. Fit only the center and two axial targets of each of four cyclic assignments for 24 training groups, using pre-rotation queries from blocks 20–31 and within-group centering. Corners can be distractors. Choose the multiplier from 0.5, 1, 2, 4 on 16 axial commands across eight validation groups. Hits were 2, 2, 8 and 10. The chosen multiplier 4 is at the search boundary. No corner prompts enter fitting or selection.

| Layout | Designated diagonal | All three | Matched rank one | Matched random | Full target Q |
|---|---:|---:|---:|---:|---:|
| Original test | 16 | 6 | 6 | 0 | 4 |
| Reference transfer | 18 | 11 | 9 | 0 | 9 |
| Translated | 15 | 5 | 8 | 0 | 8 |
| Rescaled | 18 | 7 | 10 | 0 | 10 |
| Irregular | 17 | 12 | 10 | 0 | 9 |
| Combined | 19 | 10 | 11 | 0 | 9 |
| Competing diagonals | 20 | 13 | 11 | 0 | 7 |

Each denominator is 24. The last six rows reuse one set of groups across [layout variants](../../steering/spatial_axes_generalization.py). In the original test, natural shape questions score 86/96 and the center baseline scores 22/24. The axis commands hit 15 horizontal, 15 vertical and 16 diagonal targets, including 15 strict diagonal wins. Using only a norm-matched horizontal or vertical component hits the diagonal 3 or 5 times. The competing-diagonal sign-flip test uses the designated diagonal norm for both mirrors. Horizontal and vertical flips reach 21 and 16 mirror targets. Both mirrors and the designated target succeed together in 14/24 scenes. The separate all-three count of 13 uses each displacement's own norm. Full target Q interchange uses the natural contrast without amplification. There is no gain matching for this diagnostic.

## Replay and provenance

Use an unmodified prefix and recompute the final prompt token. Visual edges use the unedited reference query plus the edit. Text and self edges remain live. The decoder finishes normally. Spectral edits operate after rotation. Composition adds a pre-rotation command before BF16 conversion and rotation. Each batch includes two unedited rows with exact agreement. The cached calculation differs numerically from fused native attention. Across 168 calibration and evaluation images the replay changes zero Qwen2 and two LLaVA baseline winners, with maximum candidate-logit discrepancies .25 and .125. A four-command nonzero audit against full sequence attention hooks agrees on all winners per model with maximum differences .125 and .0625. No L21 writes were performed.

Qwen2 gets all 48 center prompts correct on each test panel. LLaVA gets 33/48 native and 32/48 replay on the cardinal panel. Among the 32 images where both are correct, equal-field Motion x rises from 13/64 to 49/64. Its replay baseline scores 43/48 on corners and 48/48 on angles. The restricted subset is a sensitivity check. All scenes are included in headline metrics.

[Raw Qwen2](qwen.json) and [raw LLaVA](llava.json) include checkpoints, tokens, calibration and trial logits. For each spectral row the logits index command family, variant, target and candidate. The 31 variants are the full command followed by three groups of ten cuts (projected, matched Q, matched field). Each group uses five smoothness cuts then five gain cuts. The per-row stats contain the full command and ten unscaled cuts.

Run from the repository root using the original activation caches. The first command generates local inputs. Only the two Modal commands request GPUs, one L40S at a time. Skip them for local reanalysis of the saved results.

```bash
.venv/bin/python -m experiments.visual_binding.spectral.direct_inputs
.venv/bin/modal run experiments/visual_binding/spectral/direct_run.py
.venv/bin/modal run experiments/visual_binding/spectral/direct_run.py --no-smoke
.venv/bin/python -m experiments.visual_binding.spectral.direct_analysis
.venv/bin/python -m experiments.visual_binding.spectral.check_direct
.venv/bin/python -m experiments.visual_binding.spectral.plot_direct
```
