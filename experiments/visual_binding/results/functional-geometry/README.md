# P0-1 | Does position composition imply a common displacement vector?

The target color ranked first among six candidates in 1,944 of 1,944 natural forwards. This checks task performance under movement. No intervention or unrestricted generation was evaluated.

| Feature | Rank at 90% | Top two | XY | Row + column | Distance r | Same interval | Other interval | Same edge across scenes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L15 referent |6.21|.623|.591|.912|.880|.524|.098|.497|
| L21 last |4.58|.636|.602|.932|.888|.586|.104|.605|
| Q |4.08|.665|.633|.948|.894|.656|.150|.675|
| Fixed K |3.08|.823|.796|.968|.929|.727|.319|.751|
| Image K |56.17|.219|.197|.538|.821|.135|−.020|.387|
| Visual attention |60.13|.106|.085|.367|.486|.077|−.020|.545|

All multi-head rows concatenate heads. The final three columns are one-patch increment cosines. See [geometry](geometry.png) for pooling and held-out prediction and [steps](steps.png) for where the alignment decays.

Natural Q has substantial position structure before pairing. Its categorical additive fit explains 31.5 percentage points more energy than linear XY. On unseen scenes the donor additive map predicts .753 of the centered Q energy, close to .757 using the entire donor map and above .523 using XY. Reconstructing off-axis Q from the two axes within scene explains .883 relative to the center. Neither test establishes continuous coordinates.

The fixed reference increases the XY fraction. It is a particular feature metric and averaging over reference images may suppress local changes. Using each image's own K produces a much higher-dimensional trajectory. A constant increment predicts .157 of held-out unit-step Q energy and .324 for fixed scores. Affine prediction yields .081 and .318 respectively, rising to .632 and .743 for three patches. The affine fit can fail badly (−1.306 for pooled image scores at one patch). Failure of this regularized estimator cannot exclude other translation models.

## Exploratory frame comparison

[Field increments](frames.png) show two example starts averaged over test scenes, the full image-frame average and a target-centered crop. For distinct along-axis starts, compare pooled unit-step increments within each of 16 test scenes. Use the overlapping area under translation by the difference between starts. Absolute cosine averages both unshifted crops. The reverse control exchanges the crops. No wraparound is used.

| Field | Absolute | Aligned | Reverse | Paired gain, 95% interval |
|---|---:|---:|---:|---:|
| Fixed scores |.441|.491|.069|.050 [−.008, .108]|
| Image scores |−.027|.268|−.010|.295 [.281, .310]|
| Visual attention |−.025|.706|−.010|.731 [.685, .777]|

This analysis was added after observing the absolute cosines. It uses known target locations. Moving a local image feature can also produce alignment. There is no target-versus-distractor movement control here, and the result does not isolate Q, establish per-head equivariance or demonstrate causal use.

## Design and estimands

Each of four shapes in six colors traverses the same 9 × 9 lattice at 28 px spacing. Each of the 24 assignments has a fixed prompt asking for the color of the named shape, a background and three corner distractors. Scene generation uses `dw.image` with context enabled and seed 2026121606. Each combination occurs in just one context, so the split jointly changes target identity and scene. All results are conditional on this prompt family, scale and grid phase.

For scene $c$ and position $p$, let $z_c(p)$ be a feature column. We use the output residual of the shape token at L15 and the last prompt token at L21, and the last token's post-rotary queries in L16–27. These measurements overlap in depth. For each attention head we compute

$$
F_{c,p} = (I - \mathbf 1\mathbf 1^\top/256)K_{c,p}/\sqrt{128},\qquad
s_{c,p}=F_{c,p}q_{c,p},\qquad
a_{c,p}=\mathrm{softmax}(s_{c,p}).
$$

Here $K$ stacks 256 visual keys as rows. Fixed scores use the same natural query with the mean field from two separate 256-image balanced blocks (seed 2026121602). This reference may smooth spatial detail. The natural score change includes both K and Q movement. Visual attention conditions on attending to the image and discards total visual mass. Concatenation preserves head identity but weights high-energy heads more strongly. Pooled scores and probabilities are separate arithmetic averages over heads. Neither implements the model's OV readout.

For the matrix $Z$ whose columns are the 81 features centered within scene, we compute the energy fraction $\|ZP\|_F^2/\|Z\|_F^2$ for orthogonal projections onto physical XY and onto categorical row and column effects. The latter contains the former. Top-two energy fits an unrestricted plane. Distance is Pearson correlation across all unordered position pairs. Rectangle reconstruction uses $z(x,0)+z(0,y)-z(0,0)$ for all 64 off-axis points with the center as baseline. Cross-scene map prediction uses the mean of eight donor maps, optionally projected onto XY or row and column effects, to predict 16 centered test maps without rescaling.

For a positive axis step $d$, compare $z(p+d)-z(p)$ across all distinct valid starts. Same interval holds the along-axis starting coordinate fixed. Cross-scene cosine compares each test step with the donor mean at precisely the same edge. Prediction fits an intercept alone or

$$
\widehat{\Delta z}=b_d+M_d[z(p)-z(0)]
$$

on eight donor assignments and even-parity starts. Test assignments use odd-parity starts and supply their own center state. Endpoints can recur in other pairs. The ridge penalty is 0.01 times mean squared centered input norm, with an unpenalized intercept. The score is $1-\mathrm{SSE}/\sum_p\|\Delta z\|^2$. A negative value means predicting zero change does better. Separate operators for each axis and step do not test the group law.

Summary triples contain the mean and 95% percentile intervals from 3,000 scene resamples with the donor set fixed. Axes are averaged equally. These intervals describe variation across this panel, excluding uncertainty from donor selection or model training.

## Reproduction from repository root

The reference requires block0/1 and channels0 from the existing balanced-key-fields cache generated by shared_key_fields.py. Plotting uses the local data-visualization style package.

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/geometry/functional_geometry.py::collect
.venv/bin/python -m experiments.visual_binding.geometry.analyze_functional_geometry
.venv/bin/python -m experiments.visual_binding.geometry.align_functional_steps
.venv/bin/python -m experiments.visual_binding.geometry.plot_functional_geometry
.venv/bin/python -m pytest -q experiments/visual_binding/tests/test_functional_geometry.py
```

[Run metadata](run.json) gives checkpoint, environment, seed, assignment IDs, indexed split and grid. [Metrics](summary.json) include scene diagnostics and 1–3 patch tests. [Frame comparison](aligned.json) uses pooled arrays (local `pooled.npz`). The full feature Gram cache is local at `output/binding_circuit/functional-geometry/grams.npz`. It supports sample-space geometry but cannot separate individual heads. Tests cover coordinates, categorical IDs with quadratic matching, phase rotations and translated spots.

## Matched follow-up | Four physical features and relative matching

Do corresponding Q and K directions pair across inputs? How well does an offset kernel describe the scores available inside an image? The [paired estimates](paired.json) and [figure](paired.png) use a fresh collection for all four models on exactly the lattice, [assignment order, split and checkpoint](run.json) above. Each assignment has one background and distractor configuration. The train/test split holds out combinations of familiar shapes and colors. The instruction checkpoint and three random initializations processed 7,776 examples in batches of nine. No causal edit or generation test was performed.

### What is paired?

For one head in one scene, write $a$ for the physical target, $p$ for a candidate and $r$ for a visual token. $K_a(r)$ includes rotary position and the inverse square-root head scale. Let $m_p$ be the normalized coverage of that same target shape placed at $p$. Define

$$
 k(p)=\sum_r m_p(r)K_p(r),\quad
 C(a,p)=q(a)^\top k(p),\quad
 S(a,p)=q(a)^\top \sum_r m_p(r) K_a(r).
$$

Only the diagonal of $C$ uses partners from the same forward. Each row of $S$ samples one actual pre-softmax field with all 81 translated masks. The target moves between rows. The diagonal match was checked for every scene, model and head. Because physical coordinates are supplied, predictive fits cannot by themselves establish a learned translation operator.

### Four-direction analysis

Each column feature of $\phi=(x,y,x^2,y^2)^\top$ is centered and divided by its own grid standard deviation. The four scalar features are orthonormal under the uniform grid measure. For $z=q,k$, let $B_z=\mathbb E_p[z(p)\phi(p)^\top]$. Position fits remove the scene mean and concatenate head channels (48 KV groups or 336 query heads). Entries below are unweighted scene means. The additive fit includes arbitrary row and column effects.

| Model | Six-color hits / 1944 | Q linear | Q four | Q additive | K linear | K four | K additive |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trained |1944|.633|.909|.948|.713|.939|.977|
| 2026122201 |324|.127|.164|.304|.903|.976|.987|
| 2026122202 |243|.116|.153|.294|.908|.977|.987|
| 2026122203 |324|.115|.151|.292|.912|.979|.988|

The trained K four-feature fraction before the current rotary operation is .9385 versus .9387 after it. This comparison retains all upstream position effects. The K fits concern the moving mask, not arbitrary tokens of a fixed image.

For every head we verified $M=B_Q^\top B_K=\mathbb E_{a,p}[\phi(a)C(a,p)\phi(p)^\top]$ in float64. On 16 test scenes, the four diagonal terms account for 88.8% of the double-centered crossed energy and the entire matrix accounts for 95.4%. These are descriptive projections using all 81 locations in each test scene. Energy sums squared coefficients before pooling. Mean diagonal direction cosines are .515, .494, .479 and .411. All three random models have absolute mean diagonal cosines below .003. Each trained diagonal is positive after averaging scenes in 92.3–96.7% of heads. Quadratic matches are inconsistent with an exact negative squared-distance kernel alone, which has only linear matches after double centering.

![Matched spatial pairing and transfer](paired.png)

### Offset prediction and controls

For each head, least squares fits eight donor scenes at the 41 even-parity query locations and tests the 16 remaining scenes at the other 40. All 81 candidate positions remain available. Offset fits one scalar per signed $p-a$ without wraparound. We use a pseudoinverse on the projected design. Row centering removes a constant over candidates. Double centering additionally removes the fixed candidate preference separately on each split, including in the prediction. This second score assesses interaction only. Test means enter the metric, never the fit. Score is one minus squared error divided by target energy across the 336 heads, averaged across scenes. Summaries include a separate pooled score and per-head scores, which aggregate scene energies within head.

| Target and predictor | Crossed C | Same-image S | Random C range | Random S range |
|---|---:|---:|---:|---:|
| Row centered, absolute candidate |.431|.070|.530 to .597|.668 to .713|
| Row centered, offset |.638|.649|.508 to .571|.707 to .747|
| Interaction, exact coincidence |.035|.059|.000 to .0001|.165 to .179|
| Interaction, x-x and y-y only |.749|.265|.002 to .006|.044 to .048|
| Interaction, full four-by-four |.886|.396|−.007 to −.002|.081 to .087|
| Interaction, offset |.857|.679|−.008 to −.004|.389 to .421|

The trained offset scores have 95% scene bootstrap intervals [.835, .876] and [.671, .687] for the two interaction tests. Corresponding four-by-four scores have intervals [.865, .904] and [.388, .404]. Transferring the crossed offset predictor to same-image interaction without scale adjustment gives .189. A full lookup tests unseen scenes only, with no query-position holdout. Its interaction scores are .907 and .708. The crossed interaction is only 32.6% of row-centered energy for the checkpoint and about 0.05% at initialization. A relative fit on row-centered scores can capture an absolute linear gradient as well. Comparing both targets avoids interpreting that fit alone as a relative reader.

### What moves inside one image?

As an offline check on $S$, write $q_a=\bar q+\delta q_a$ and $K_a=\bar K+\delta K_a$ with trajectory means over 81 targets. Mask sampling and double centering remove the constant term. Decompose the remaining scores into $\bar q^\top\delta K_a$, $\delta q_a^\top\bar K$ and $\delta q_a^\top\delta K_a$. Their signed inner products with the full interaction divided by its squared norm are .908, .030 and .062 on the 16 test scenes. They sum to one. Using just the first term yields a reconstruction score of .978 [.975, .981] for the checkpoint and .997 for each random seed. This score has a different denominator from the signed shares and uses the full test trajectory to obtain its means. The mean query retains identity and prompt information. Small score changes can still matter for behavior. No inference about necessity follows from this check.

### Data and reproduction

The Modal volume `sae-visual-binding-runs` stores 96 files under `functional-geometry/{model}-{assignment}.pt`. Each contains the grid of L15 referent and L21 last-token residuals, unscaled pre/post-rotation Q and all visual K, normalized masks, visual conditional attention, visual mass including competition with text, token IDs, six candidate logits and scaled pooled K. Head order is layer, KV group, query within group. Every file was read back. CPU replay with a different matrix multiplication batch produced attention differences up to about 0.00024 on early checks. Repeating the original FP32 score calculation on H100 with batches of nine reproduced the stored conditional probabilities exactly across all files. These probabilities are reconstructed from Q and K. They are not exported weights of a fused attention kernel. Trained candidate logits matched the prior run exactly and masks matched across models.

Local extracts in `output/binding_circuit/functional-geometry/paired-*.npz` contain BF16 query bits, pooled keys, masks, mass, logits and same-image scores. The check archive holds Gram matrices of the three terms and the full interaction. The paired collection skips existing model extracts. The first two commands below require the original model cache and the run volume. The analysis reads the local extracts and prior run metadata.

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/geometry/functional_geometry.py::paired_collect
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/geometry/functional_geometry.py::check_fields
.venv/bin/python -m experiments.visual_binding.geometry.matched_qk
.venv/bin/python -c 'from experiments.visual_binding.geometry.plot_functional_geometry import paired; paired()'
.venv/bin/python -m pytest -q experiments/visual_binding/tests/test_functional_geometry.py
```

## Fixed-image follow-up | Switch the referring noun

How much of a change in natural attention can the four moving-object directions predict when every visual key stays fixed? On the new layouts, direct transfer explains **23.3% of conditional attention change** and **17.7% of visual attention change including mass**. Calibrating one scalar on other layouts raises these scores to 40.8% and 31.4%. The earlier 88.6% refers to a different target, the double-centered crossed score matrix. It does not estimate within-image attention transfer.

![Referent-switch predictions and descriptive fits](switch.png)

### Fixed inputs and independent prediction

The trained checkpoint processed 96 new 448 px scenes (seed 2026122401) and the 48 historical grids from native-duality (seed 2026121901). The 24 new layouts cover all 81 original sites with at least three patches of Chebyshev separation between objects. Each layout has four cyclic assignments of its four shape/color pairs. The new objects match the movement radius of 0.047 image widths. Historical objects have radius 0.09, grid lines, and outer centers at 149/28 patches, beyond the movement range. The older grids test these changes jointly.

Each image has four natural prompts asking for the color of a named shape. Only the noun token at offset −12 differs. The final prompt rotary table is the same as in the donor run. All post-rotation visual keys at L16–27 were bitwise identical across the four prompts in each batch. All 576 prompts ranked the correct color first among six. No accuracy filter was used. All 12 ordered source-to-target switches per image enter the analysis (1,728 total). Objects stay fixed but the noun, selected shape, color and position covary within a switch. The four assignments balance shapes and colors by site within each new layout.

Let $s_i$ be one head's actual 256 visual logits for the source prompt, $T_i$ its log-sum-exp over nonvisual tokens and $F_I$ the image key matrix scaled by the inverse square root of head width. Use the mean $B_Q$ from only the eight original movement donors and their original four standardized physical features. Given the two known object positions, predict

$$
\widehat s_j=s_i+F_I B_Q[\phi(p_j)-\phi(p_i)],\qquad
\widehat A_j=\operatorname{softmax}(\widehat s_j),\qquad
\widehat W_j=\widehat A_j\,\sigma(\operatorname{LSE}(\widehat s_j)-T_i).
$$

$A$ conditions on visual tokens. $W$ retains competition with text. The natural target uses $T_j$. The prediction fixes $T_i$ and does not see the new text logits. Attention is calculated from recorded Q and K using FP32. Recomputed natural mass was checked against mass captured from the complete prompt scores. Each change score is $1-\sum\|\widehat z_j-z_j\|^2/\sum\|z_j-z_i\|^2$ summed over ordered pairs, 336 heads and patches per image, then averaged equally over images. Only the logit metric subtracts spatial means. Zero copies the source. Negative values are retained. The metrics use the actual source state, so they measure change prediction, not reconstruction from position alone.

### Transfer, calibration and fitting

| Method | New logits | New A | New W | Grid logits | Grid A | Grid W |
|---|---:|---:|---:|---:|---:|---:|
| Frozen XY |.325|.190|.169|.331|.195|.176|
| Frozen four |.368|.233|.177|.386|.305|.203|
| Frozen four, swap x/y |−.058|−.007|−.148|−.118|−.008|−.203|
| One gain |.523|.408|.314|.443|.455|.329|
| Four gains |.544|.427|.338|.552|.515|.402|
| Refit XY |.572|.475|.374|.622|.545|.444|
| Refit four |.656|.582|.481|.637|.662|.524|
| Oracle XY |.621|.564|.453|.631|.597|.501|
| Oracle four |.726|.698|.566|.724|.722|.606|
| Oracle four per head |.775|.741|.598|.770|.762|.643|

* **Transfer** uses the original Q basis and the actual fixed image K. On new layouts the four-minus-XY difference is +4.24 percentage points for A (95% interval +3.31 to +5.18) and +0.82 for W (−0.47 to +2.11). The latter is inconclusive. The frozen four scores for A and W have intervals [.214, .253] and [.157, .196]. Averaging heads before evaluation instead gives .304 and .347.
* **Calibration** uses least squares on within-image centered natural Q. Each fold excludes all four assignments of the tested layout. The grid evaluation uses only new images for estimation. One scalar scales the entire donor prediction (mean 1.705). Four scalars rescale the original directions separately (mean 1.773, 2.095, 1.152 and 1.038 in feature order). The single scalar increases A by 17.5 points [16.2, 18.9]. The gains are descriptive of this transfer, with different distractor layouts and prompt contrasts.
* **Refit** uses the same folds and physical features but estimates new Q vectors. Its four-minus-XY gains on new layouts are +10.7 points for A [8.9, 12.4] and +10.7 for W [8.6, 12.9]. This evaluates the four-feature hypothesis separately from the original vectors.
* **Oracle** fits coefficients in the original score-field span using the true target scores, either jointly over heads or independently per head. It minimizes centered logit error. The probability scores after softmax are descriptive and do not bound every probability-space fit. These estimates cannot be used as held-out predictions.

Bootstrap triples in [switch.json](switch.json) resample 24 layout clusters or 48 historical images 3,000 times, holding fitted models fixed. The latter intervals describe variation among images within four recurring configurations. Neither split tests new shape vocabulary.

### The literal paired matrix and visual mass

A separate test transfers $M=\mathbb E_c[B_{Q,c}^\top B_{K,c}]$ from the eight movement donors. It predicts $\Delta\phi^\top M\phi(r)$ on the original 81 candidate sites. Observed responses sample the same-image logit change at these sites with the donor-average translated coverage masks. This is a smoothed logit test. The two linear diagonal entries, four diagonal entries and full matrix explain .258, .308 and .308 on new layouts and .088, .353 and .348 on historical grids. Using all four Q directions paired with the actual image keys instead reaches .415 and .442 on these same samples. This distinction matters for interpreting a transfer of the paired matrix versus a transfer of the query directions.

Visual mass alone is poorly predicted when nonvisual logits stay at the source. Even supplying the true visual logit increment gives a negative mass score (−1.24) on new layouts while recovering A exactly and scoring .828 on W. As an alternative baseline, keeping source visual mass and predicting only A gives W scores of .187 for frozen four, .383 for one gain and .572 for refit four. Supplying target mass instead gives .216, .412 and .600. With exact target A and source mass the score is .973. Mass can therefore change little in absolute terms while being hard to predict relative to its own changes. There is no causal edit, generation test or claim of necessity here.

The local cache is `output/binding_circuit/functional-geometry/switch.npz`. It holds one visual K per image, all four post-rotation queries, nonvisual normalizers, visual masses, tokens, positions, masks, labels and logits. The analysis also reads `paired-trained.npz`. Run from repository root.

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/geometry/referent_switch.py::switch
.venv/bin/python -m experiments.visual_binding.geometry.referent_switch
.venv/bin/python -c 'from experiments.visual_binding.geometry.plot_functional_geometry import switch; switch()'
```
