# Spectral filtering of spatial query changes

Do the visual keys favor spatial query changes, suppress differences between two learned bases, and produce stable responses across images? These are three different tests. The checkpoint shows selective amplification. The discrepancy between the two bases retains substantial gain, especially in the horizontal quadratic direction.

![Gain spectra and basis comparisons](spectrum.png)

## P0-1. Where is the spatial signal?

For each of 336 final-prompt query heads in layers 16–27, let $F$ be its post-rotation visual key matrix (256 rows, 128 columns) divided by $\sqrt{128}$ and centered across patches. Seven heads share one KV group. Define

$$
G=\mathbb E[F^\top F],\quad S=\mathbb E[F]^\top\mathbb E[F],\quad
H=\mathbb E[F^\top(\mathrm{diag}(\pi)-\pi\pi^\top)F],
$$

where $\pi$ is the observed conditional softmax over visual tokens. The expectations use all 81 positions of each of 16 test assignments per model. $G$ describes the vertically stacked image operators. $H$ describes local Fisher sensitivity, excluding competition with text. For eigenpairs $(\lambda_j,v_j)$ of $G$, raw and score spectral energies of a query change $u$ are $(v_j^\top u)^2$ and $\lambda_j(v_j^\top u)^2$. Fisher curves diagonalize $H$ separately. Rank orders modes within each head. Curves pool energies before normalization. Rank does not measure spatial frequency.

| Trained component | Q in first 8 | Score in first 8 | Fisher in first 8 | Relative score gain | Relative Fisher gain | Shared fraction |
|---|---:|---:|---:|---:|---:|---:|
| Motion prediction |26.1%|69.4%|63.0%|2.91|2.33|47.2%|
| Motion residual |14.9%|64.5%|67.6%|2.20|1.99|35.8%|
| Referent prediction |40.3%|80.1%|68.4%|3.97|2.74|50.2%|
| Referent residual |12.3%|57.8%|59.4%|2.16|1.83|25.5%|
| K derivative dual X |19.7%|52.9%|61.9%|2.48|2.40|48.8%|
| K derivative dual Y |39.8%|80.4%|81.0%|4.24|3.98|59.7%|
| K radial dual |26.3%|73.9%|81.6%|2.99|3.46|49.8%|

The largest modes alone miss much of the effect. For referent predictions, ranks 1–4 carry 42.7% of score energy versus 43.4% expected under isotropic directions. Ranks 5–12 carry 50.4% versus 27.5%. This band was chosen after inspecting the curves. Uniform head-local directions have 8/128 raw energy in the first eight ranks. The null for output energy uses the actual input energy of each head times its operator trace divided by 128.

### Check on the actual unchanged image

For the 96 new switch images, predict centered Q from the four features on other layouts. Use every ordered pair of prompts to form $d=p+e$ (actual change, predicted spatial change, prediction error). Apply that image's own $F$ to both terms. Compute Fisher energy as the variance of each logit change under the source prompt's conditional probabilities. Pool sums across images, switches and heads before forming ratios.

| Metric | Raw Q | Centered scores | Source Fisher |
|---|---:|---:|---:|
| Gain of p relative to e |1|1.91 [1.81, 2.00]|1.78 [1.68, 1.88]|
| Same ratio excluding L27 |1|1.86|1.73|
| $1-E(e)/E(d)$ |42.2%|66.2%|67.6%|
| Signed cross term / total |−1.3%|17.6%|24.2%|

Here gain is metric energy divided by raw Q energy. The cross term is $[E(d)-E(p)-E(e)]/E(d)$. Ignoring it would overestimate the relative gain. Fisher is a local quadratic metric, not the fraction of finite changes in attention probabilities. Pooling differs from the previous per-image mean of 65.6% for scores. Intervals resample the 24 layout clusters with all four assignments together 3,000 times, holding the fitted predictions fixed (seed 2026122501).

## P0-2. Does the difference disappear?

Fit motion coefficients on eight donor trajectories and referent coefficients on all 96 switch images. For each corresponding pair set $a=\langle b_{ref},b_{mov}\rangle/\|b_{mov}\|^2$ and $e=b_{ref}-a b_{mov}$. Directional gain is $\sum_h u_h^\top G_h u_h/\sum_h\|u_h\|^2$. Report the gain of each component separately.

| Feature | Scale a | Motion gain | Reference gain | Difference gain | Difference / isotropic |
|---|---:|---:|---:|---:|---:|
| x |1.766|6.59|8.28|5.66|2.53|
| y |2.097|8.50|10.76|5.28|2.36|
| x² |1.141|4.67|7.23|10.44|4.61|
| y² |1.070|4.41|5.99|6.13|2.68|

Pooled across the four axes the scaled motion term has gain 7.30 and the difference 6.15. Their first eight score modes carry 73.1% and 72.3% respectively. The difference has 42.6% shared response. The horizontal quadratic discrepancy remains strong without L27 (gain 10.63). Thus the broader claim that the discrepancy lies in a weakly sensed subspace fails for the full field. Object pooling or head averaging can erase additional differences.

## P0-3. Gain and stability

Relative gain divides total score energy by its head-norm-matched isotropic expectation. Shared fraction is $\sum_h u_h^\top S_hu_h/\sum_h u_h^\top G_hu_h$. The isotropic reference is the ratio of corresponding expected energies. A wrong pairing cyclically shifts the four KV groups inside each layer by 1, 2 or 3 and recomputes the trace baseline.

| Motion prediction | Relative gain | Wrong groups | Shared fraction | Isotropic shared | Q in first 8 |
|---|---:|---:|---:|---:|---:|
| Trained |2.906|1.66–1.73|47.2%|33.3%|26.1%|
| Init 0 |1.063|.98–1.03|79.3%|78.3%|6.4%|
| Init 1 |.994|.93–1.00|77.4%|77.4%|6.2%|
| Init 2 |1.019|.99–1.06|81.3%|81.0%|6.2%|

For the trained referent prediction, relative gain falls from 3.97 to 1.66–1.71 under wrong groups. Removing L27 leaves 3.96. The median head has 2.80 times isotropic gain. The random models have higher absolute sharing and strong output concentration even with nearly isotropic query alignment. The trained model shows stronger alignment relative to its own operator. The comparison cannot assign this difference to training Q alone or K alone. Random controls use motion data only.

## Scope and reproduction

Reanalysis of the [matched collection](../functional-geometry/README.md), [checkpoint and grid](../functional-geometry/run.json) and [switch data](../functional-geometry/switch.json). Motion uses centered position variation, eight fit and 16 held-out assignments. The four standardized features are x, y, x² and y². Referent prediction excludes all four cyclic permutations of each test layout. The residual includes modeling error and changes in semantics and context. The fixed operator analysis applies averaged moments to each vector independently of its originating image. Only the unchanged-image check pairs each change with the actual field. This restricted distribution shares corner distractors within trajectories and is different from the earlier balanced 512-image distribution. The controls reuse initialization seeds 2026122201–03. No steering, causal removal or fresh model forward was run.

[Metrics](metrics.json) include cumulative curves, per-head energy totals (raw, score, shared, Fisher, isotropic score and isotropic Fisher), layer exclusion, and wrong-group controls. The generalized spectrum solves $Sv=\lambda Gv$ by whitening G. The shared curve orders modes by this eigenvalue and accumulates G energy. Calculations check positivity, $S\preceq G$, and raw, score, Fisher and shared energy reconstruction. Model moments accumulated in float64 on H100 are cached in float32. Local decompositions use float64. The same-image switch energy archive has axes image, component (prediction/error/total), metric (raw/score/Fisher), head.

Run at repository root. The first command reads 64 existing files on the original Modal volume and skips local moment caches already present. Other commands require the archived local extracts and the data-visualization style package.

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/spectral/spectral_filter.py::collect
.venv/bin/python -m experiments.visual_binding.spectral.spectral_filter
.venv/bin/python -c 'from experiments.visual_binding.spectral.spectral_filter import plot; plot()'
```

## Follow-up | Strict Euclidean orthogonal complement

For each of the 1,152 ordered switches in 96 images, project the observed post-rotation query difference onto a single four-column basis in the 43,008-dimensional stacked space using thin QR. The reference basis excludes the tested layout and all its permutations. The motion basis uses eight movement donors. Coefficients use the actual difference, so this measures transmission of natural components rather than prediction from coordinates. The no-L27 control recomputes the projector after truncation. Orthogonality was checked before K. Ratios pool energies and resample 24 layouts as above.

| Basis | Q energy in span | Score gain ratio | Fisher gain ratio | Conditional softmax Jacobian gain ratio |
|---|---:|---:|---:|---:|
| Reference |47.75%|2.084|1.958|1.921|
| Motion |39.23%|1.468|1.459|1.460|
| Reference excluding L27 |48.69%|2.028|1.899|1.875|

For the reference basis, parallel and orthogonal score gains are 12.628 and 6.059. The score cross term accounts for 23.76% of total score energy. The parallel term alone contributes 49.99% and the orthogonal term 26.25%. Fisher and conditional probability Jacobian energies use the source prompt and are local. Run `.venv/bin/python -m experiments.visual_binding.spectral.orthogonal_gain` for [metrics and cluster energies](orthogonal.json).

## Spectral maps | Which spatial functions do the modes carry?

[Data](maps.json) · Fields and coefficients (local `maps.npz`) · [Analysis](../../spectral/spectral_maps.py)

### P0-1. Right eigenvectors in image space

Use the trained G from the same 16 held-out trajectories. For each group and rank j, apply the fixed unit right eigenvector to each centered visual field. The resulting maps need not be orthogonal on one image. The [example](responses.png) uses the first KV group in L22 and the first held-out trajectory at the first grid position. Signs follow the largest absolute shared response. Subtraction uses the same sign and scale. The older balanced-field atlas used a different ensemble and operator.

Project each map on the centered x, y, x², y² columns evaluated at all 256 patch centers. Sum squares over the 48 groups and ranks within each band before taking ratios. Full energy equals mean-field energy plus the energy of deviations. Compute the latter by subtraction for each orthogonal physical projection as well. These rank cuts are exploratory.

| Ranks | Fraction of total operator energy | XY within full | Four within full | XY within mean | Four within mean | Four within deviations |
|---|---:|---:|---:|---:|---:|---:|
| 1–4 |43.1%|8.5%|16.9%|17.5%|36.1%|3.5%|
| 5–12 |26.7%|10.4%|15.8%|24.2%|35.1%|4.8%|
| 13–128 |30.2%|3.0%|5.7%|6.4%|10.7%|4.4%|

Ranks 5–12 show more linear structure in the mean field. They have no advantage over ranks 1–4 on the full four-feature projection. Spatial frequency is not defined by spectral rank.

### P0-2. Reconstructing motion, referent and K-derived responses

[Reconstruction](rebuild.png) uses the eight donor movement fit, all 96 new switch images for a descriptive reference fit and the archived XY and radial derivative dual. For each direction b and group right basis V, project onto each band J. Maps show the mean over heads of the signed mean-field response to the projected direction. Bar fractions use the eigenvalue-weighted squared coefficients pooled over heads, including field variation across images. Head averaging can cancel opposing responses. The map sum was checked against direct multiplication. The saved coefficient array uses the figure's row order, then KV group, group-local head and descending rank. The three fractions in each JSON row follow the columns of the figure.

X draws 72.5%, 72.6% and 64.1% of score energy from ranks 5–12 for motion, reference and derivative dual. Y draws 53.1%, 52.0% and 50.4% from ranks 1–4. These are descriptive anisotropies within this checkpoint. The analysis does not isolate their architectural source.

### P0-3. Localizing the interaction

[Target-relative fields](interaction.png) reuse the prior orthogonal projection, excluding each tested layout and its permutations from the reference fit. For all 1,152 ordered switches form centered logit changes h and e from the parallel and orthogonal query components. Average signed fields after aligning to the destination. Compute the cross term as twice the pointwise product before pooling heads. The first three maps share a scale. The fourth has its own scale. Region sums use the complete 16 × 16 lattice.

All entries below are percentage points of total squared logit change. Brackets resample 24 layouts 3,000 times. Source and destination totals coincide by reversal symmetry of the ordered pairs.

| Region | Patches | Cross contribution | Per patch |
|---|---:|---:|---:|
| Destination |4|2.80 [2.72, 2.87]|.70|
| Source |4|2.80 [2.72, 2.87]|.70|
| Other objects |8|−.81 [−.96, −.65]|−.10|
| Background |240|18.98 [18.11, 19.80]|.079|

Among background patches, the first and second Chebyshev rings around the nearer switched object contribute 8.87 and 2.72 points. The remaining background contributes 7.40. Ring sizes average 23.28, 32.43 and 184.28 patches. Aggregate cross terms are positive in 302/336 heads. The total is 23.76 points, or 23.94 excluding L27. The four regions reproduce the independent orthogonal analysis. Centering can spread effects over background. The result is a signed score interaction, not evidence of causal redundancy or an attention probability decomposition.

Reproduce after the spectral moments and orthogonal analysis above. The Modal step reads the same 16 trained archives and caches physical projections. No new model inference is required.

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/spectral/spectral_maps.py::collect_modes
.venv/bin/python -m experiments.visual_binding.spectral.spectral_maps
.venv/bin/python -c 'from experiments.visual_binding.spectral.spectral_maps import plot; plot()'
```

### Individual ranks

All 128 ranks and head controls (local `ranks.html`) · [Overview of ranks 1–16](ranks.png). The original three bands remain available in the reconstruction above. A tile for direction b and rank j shows the selected-head mean of $(v_j^\top b) F v_j$. Its sign is invariant to the eigensolver sign convention. Each group ranks its own eigenvectors. To see a single contribution choose layer, KV group and query head. Close eigenvalues can make individual directions less stable than their span. Row scaling uses all 128 ranks. Tile scaling is for morphology only. The percentages always pool individual score energies before averaging, using the full ensemble. The three band sums were checked against the original maps. Rebuild with `.venv/bin/python -c 'from experiments.visual_binding.spectral.spectral_maps import individual; individual()'` from repository root.

## Effective dimension of referent switches

[Results](dimension.json) from `python -m experiments.visual_binding.spectral.referent_dimension` on the original 96 new switch images. Subtract each image's four-prompt mean before measuring total variation. Q has participation ratio 8.23 and ranks 3, 7, 10, 15 for 50%, 80%, 90%, 95%. The layout-average Q retains 94.05% of its own variation in four PCs. The spectrum of the output maps stacks absolute patch coordinates across images.

Six folds hold out four entire layouts each. For each basis, project the observed changes in the 43,008-dimensional Q space and replay them on the unchanged image K from each source prompt. Fold columns measure Q, centered logits, and conditional visual probability reconstruction across all ordered switches. These use target coefficients and do not predict the answer. PCA-8 gives .829/.945/.945. Four position, three noun and five color directions together give .926/.974/.976. Those directions come from separate feature fits, whose spans are then combined. The separate label regression uses joint fitting and no observed target Q to set coefficients, scoring .853 on Q including the known answer color. Shape and noun are confounded. The 12-feature result is conditional on this synthetic vocabulary and may reflect information already read from the image. No intervention or necessity test was performed.
