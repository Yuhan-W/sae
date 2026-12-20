# Which two query directions best redirect visual binding?

Fisher weighting reduced confusion with the corner in single-axis edits, especially on marked grids. Its initial advantage on the all-three endpoint did not reliably repeat when both fits were evaluated at the same strengths. Keep OLS as the reference. The clearest follow-up effect is on cardinal discrimination at scale 2 on marked grids.

## Initial comparison

Fisher weighting gave the highest calibrated all-three count in both layouts. Holding the injection norm fixed reduced its advantage on the shifted images. The two layouts use the same 48 groups.

![Joint hits at calibrated strength and at the original per-move norm](all-three.png)

Each entry below counts scenes out of 48. H, V and D denote horizontal, vertical and diagonal hits. Joint requires all three. Matched is the joint count after matching every edit to the frozen norm.

| Fit | Grid H/V/D | Joint | Matched | Shifted H/V/D | Joint | Matched |
|---|---|---:|---:|---|---:|---:|
| Frozen / recalibrated OLS | 34/39/47 | 26 | 26 | 29/36/46 | 19 | 19 |
| Mixed basis | 34/37/47 | 23 | 23 | 29/33/46 | 18 | 18 |
| Paired | 33/39/47 | 25 | 25 | 30/38/47 | 21 | 21 |
| Symmetric | 33/44/47 | 29 | 27 | 29/43/47 | 23 | 22 |
| Fixed identity | 36/42/47 | 29 | 28 | 28/38/47 | 19 | 17 |
| Whitened | 21/32/39 | 13 | 23 | 12/24/33 | 5 | 18 |
| Fisher | 38/42/47 | 31 | 30 | 39/41/48 | 32 | 23 |
| Full native Q | 48/48/48 | 48 | — | 48/48/48 | 48 | — |
| Random, matched | 0/0/0 | 0 | 0 | 0/0/0 | 0 | 0 |
| Rank one, matched | 7/23/24 | 0 | 0 | 3/25/24 | 0 | 0 |

The OLS calibration selected the original scale 2 on each axis. Fisher selected 2.5 for both. Its joint change against frozen OLS was +10.4 percentage points on the grid (95% paired bootstrap −4.2 to +25.0) and +27.1 on the shifted layout (+12.5 to +41.7). At matched norm, both gains were +8.3 points (−6.2 to +22.9). Cardinal errors that selected the corner fell from 21 to 10 on the grid and 18 to 10 under shift at matched norm. Center errors rose from 2 to 8 and 13 to 14 respectively. Fewer corner errors alone can overstate the gain.

All 192 natural questions per layout were correct. All self checks passed. The largest relative norm discrepancy after BF16 rounding among matched controls was below 0.022%. Recollecting the original training design gave 288/288 correct and a relative OLS fit discrepancy of 2.14e−7.

The fixed-identity plane captured 37.3% of archived native movement energy, versus 36.3% for OLS and 33.0% for Fisher. Their off-axis leakage ratios were 0.243, 0.324 and 0.278 respectively. All three gave the correct sign on 384/384 steps. The strongest reconstruction score did not identify the best calibrated steering fit.

## Strength follow-up

We selected Fisher after seeing the initial comparison. A [second run](https://modal.com/apps/cnwangyuhan/main/ap-nMCp8wZhl9tu8eKLp4KEWy) crossed OLS and Fisher with both 2 and 2.5 on a new draw, using seed + 4 and shift stream 5. Both edited columns have equal norms across fits at each scale. Their angles differ, so an extra Fisher condition matches each combined displacement norm to OLS at the same scale. A scene identity check before results returned found that scene 40 duplicated the original train group 8, rotation 2. We excluded it in both layouts for the 47-group comparison. The full 48-group outputs remain in the metrics under the keys ending in _all48.

| Layout | Fit | Scale | H/V/D of 47 | All three | Corner errors /94 | Center errors /94 |
|---|---|---:|---|---:|---:|---:|
| Grid | OLS | 2 | 32/38/47 | 28 | 20 | 4 |
| Grid | Fisher | 2 | 37/42/47 | 32 | 8 | 7 |
| Grid | OLS | 2.5 | 32/37/47 | 29 | 25 | 0 |
| Grid | Fisher | 2.5 | 35/40/47 | 28 | 18 | 1 |
| Shifted | OLS | 2 | 29/36/47 | 21 | 18 | 11 |
| Shifted | Fisher | 2 | 31/36/47 | 21 | 16 | 11 |
| Shifted | OLS | 2.5 | 31/37/47 | 25 | 24 | 2 |
| Shifted | Fisher | 2.5 | 35/37/47 | 25 | 20 | 2 |

At scale 2 on the grid, Fisher increased cardinal accuracy by 9.6 percentage points (paired 95% interval +1.1 to +19.1) and the target-minus-corner margin by 0.74 logits (+0.11 to +1.35). Three more trials stayed at the origin. Joint accuracy improved by 8.5 points (−4.3 to +21.3). Under shift, the joint difference was zero at both scales. No same-scale joint comparison excluded zero. This was a follow-up to a selected method with multiple endpoints and no multiplicity correction.

Matching diagonal norms left the joint counts unchanged except for grid Fisher at 2.5, which went from 28 to 29. The difference was a horizontal trial in group 27 with a tied top score before explicit norm rescaling. The nearly identical edits can differ after rounding. All native questions and full-query controls succeeded. The same-scale checks support a role for fit choice in target competition but do not justify a universal replacement or establish why a specific head fails.

## Protocol

The [original experiment](../2026-12-05-spatial-axes/README.md) edited the last prompt token's pre-mRoPE queries on visual edges in L16–27 of Qwen2-VL-7B-Instruct. We hold this intervention fixed across fits. The object at the center remains the subject of the same shape-to-color question. We score its horizontal neighbor, vertical neighbor and their shared corner in three separate edits of that question. Top-1 is over six color logits, with first-index tie breaking. The primary endpoint counts scenes where **all three** edits select the intended colors.

### Fitting

All axes are column vectors of dimension 43,008. No diagonal target query is used to fit or select them. Corners can be present as distractors. We use seed 2026121401 for new fitting scenes and reuse the exact 24 original design groups (seed 20261205, four cyclic rotations) for the first four fits.

- **Frozen** uses the archived within-group least squares axes with scale 2. **Original** recalibrates their two scales separately. **Mixed** also permits adding −0.5, −0.25, 0, 0.25 or 0.5 times the other original column to each axis before normalization. The two chosen columns remain in the original plane.
- **Paired** averages signed target-minus-center native Q changes separately for the two axes, using the same 96 images and 288 prompts as OLS.
- **Whitened** applies regularized inverse residual scatter to the paired means. With centered signed differences as columns of R, we multiply by the identity minus R times the inverse of the regularized sample Gram matrix times the transpose of R. The ridge equals the mean sample squared residual norm. This is a discriminative direction heuristic, not a change to a shared left weighting in OLS.
- **Fisher** fits signed Q differences on the paired images, weighted by the visual-logit sensitivity of each sample and head. Rotated keys are pulled back through the transpose of the last query rotation and scaled by the attention temperature. For effective key columns K and the visual slice p of the full attention row, the metric is K (diag(p) − p pᵀ) Kᵀ. Text logits have zero perturbation. We average center and target metrics, separately for each sample, then solve the weighted normal equations with ridge toward the paired mean equal to the mean diagonal of the summed metric per head. This local approximation does not optimize answers.
- **Symmetric** uses a cross with a central pentagon distractor, four familiar shapes at the cardinal endpoints and four balanced cyclic assignments in each of 24 new scenes. It averages right-minus-left and down-minus-up differences divided by two.
- **Motion** holds the question and three corner distractors fixed while moving the same object through the four cardinal endpoints in each of 24 groups. Its signed contrasts use the same divisor as symmetric. These last two alternatives change the training scenes as well as the estimator.

### Calibration and testing

We first match each column norm to the corresponding original axis. For each axis independently, 16 fresh calibration scenes (seed + 1) select the most top-1 wins, then the highest mean target-minus-best-other logit margin, over scales 1, 1.5, 2, 2.5, 3 and 4. Remaining ties use the first candidate. The mixed fit also selects its two mixing coefficients here. For each test displacement, we add the two signed scaled columns with coefficients given by screen displacement in thirds of the image width. An additional matched test rescales each combined edit to the corresponding frozen norm before the BF16 cast. This controls amplitude but can break exact linear addition. Random and rank-one controls also match each frozen norm.

We test 48 new groups (seed + 2, 12 per quadrant) in two paired layouts. Reference uses the marked 448 px grid. Shifted removes the grid, changes each axis spacing to 0.72–1.02 grid units and translates the origin by up to 0.17 per coordinate (seed stream 3). Objects remain fully visible. The same group across layouts is not an independent replication. Each batch has 16 identical prompt rows, including an exact self-replacement check. Full Q uses the native destination query on the same image. Only the final prompt token's scores on visual keys change. The original image, visual keys, values and text scores remain native at the edited site.

Paired intervals use 10,000 scene bootstrap draws within layout, holding fit and calibration fixed. Comparisons across many methods are exploratory. For geometry we reanalyze [archived native translations](../2026-12-06-native-query-translation/README.md), 384 adjacent steps from 16 groups in two layouts. Plane energy is the pooled projected fraction of squared natural Q change. Leakage is the norm of the off-axis coefficients divided by the norm of the aligned coefficients after decoding with unit-length columns. The archived geometry check is not a new run.

## Reproduction

[Fit run](https://modal.com/apps/cnwangyuhan/main/ap-jXSE03KmVJUc4NZH3Dn35m) · [Evaluation run](https://modal.com/apps/cnwangyuhan/main/ap-dlpA8OkTc2jkaOpqpG2ZMw) · [Metrics and selected parameters](metrics.json)

Run from the repository root with the original archived fit, reference JSON and native translation shards under `output/binding_circuit/`. The first three commands run on Modal with a read-only weight cache and replace local outputs in `output/binding_circuit/query-axis-audit/`. The first saves fitted axes and metadata. The second saves calibration, per-trial logits, realized norms and object attention by layer. The third runs the strength comparison. The last command runs locally.

```sh
.venv/bin/modal run -m experiments.visual_binding.spectral.query_axis_audit::prepare
.venv/bin/modal run -m experiments.visual_binding.spectral.query_axis_audit::test_axes
.venv/bin/modal run -m experiments.visual_binding.spectral.query_axis_audit::test_axes --followup
.venv/bin/python -m experiments.visual_binding.spectral.analyze_query_axis_audit
```
