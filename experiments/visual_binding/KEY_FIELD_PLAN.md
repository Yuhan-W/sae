# How visual inputs change the space of key fields

Proposed study A and B | Qwen2-VL-7B-Instruct | No new model results

**A.** What spatial patterns can a query produce on a uniform image? Which patterns survive changes in brightness, texture and object content?

**B.** When pixels change locally, does the representation change locally, move with the object, or reorganize across the image? Can the changes from two objects be predicted from the two isolated objects?

The primary comparison is a matched sequence of images. Complexity denotes specific construction steps. Noise, stripes and objects are separate branches, with no assumed ordering by complexity. A larger effective rank is one possible outcome. Sharpening or reweighting existing modes could decrease it.

## 1. What each picture measures

For one layer and KV group, let the columns of \(K_I\in\mathbb R^{128\times256}\) be visual keys in raster order. Work in a fixed coordinate frame within a group. Define

$$
H=I_N-\mathbf 1\mathbf 1^\top/N,\quad N=256,\qquad
F_I=HK_I^\top/\sqrt{128}=V_I\Sigma_I U_I^\top.
$$

Use the compact SVD. A column of \(V_I\) is a unit spatial pattern, a column of \(U_I\) is a unit key-space direction. A fixed probe \(u\) generates the signed field \(F_Iu\). Archive the spatial mean key and its change separately. Centering removes a constant image score that can affect image versus text attention. These fields are pre-softmax scores. They have no direct probability or behavioral interpretation.

| Question | Measurement | What can change independently? |
|---|---|---|
| How are the 256 patch vectors arranged? | Raw patch distances, centered Gram matrix \(F_IF_I^\top\), fixed-frame projection | Distances can stay constant under a common rotation of all keys. |
| Which spatial patterns are available at unit query norm? | Singular spectrum and spatial modes, including amplitude | The same spatial subspace can have different gains. |
| Can the same coefficients reproduce a field? | Apply identical probe vectors to every input | A rotation on the key-channel side can preserve the Gram matrix while changing the fixed-probe fields. |
| Where did an input edit register? | Raw patchwise key differences and signed field differences | Spatial centering alone can spread a local change across all patches. |

**Reorientation check.** For a reference field \(f=F_0u\), compare its error under frozen \(F_Iu\) with its best reconstruction in the top-r spatial subspace of \(F_I\). Use the same rank truncation on both operators in this comparison. Report the minimum coefficient norm needed via the truncated pseudoinverse alongside the error. Small reconstruction error with large norm indicates expensive access. Also retain the full frozen response. Do both directions. Suppress ratios for negligible reference fields.

## 2. Inputs and matched contrasts

Use a 448 × 448 RGB canvas, 28 px merged token pitch, coordinates relative to image center, positive y down. Store exact pixel masks, fractional token coverage, raster order and RGB hashes. Use the palette from [dataset.py](dataset.py) and pixel-center sampling from [query_function.py](spectral/query_function.py). Extend rendering to support a zero-object mask of shape (0, 256), area-matched squares and patterned backgrounds. Never insert an invisible dummy object.

### Shared design and splits

Use NumPy PCG64 with SeedSequence([2026121601, split, group, stream]). Split 0 has 12 development groups. Splits 1 and 2 each contain 24 new groups, analyzed separately. Each block of 12 crosses six primary colors with two neutral background levels (192 and 224 per channel). Randomize the order within blocks. Assign a distinct secondary color by a balanced cyclic offset from 1 through 5 across blocks. Draw a common integer origin jitter in each axis from −13 through 13 px, without replacement within a color/background cell across all splits. Balance horizontal reflection and vertical reflection across groups. Record the complete manifest before inference.

Groups are matched rendering configurations. Repeated uniform anchors are fixed stimuli, never additional replicates. Deduplicate RGB-identical images globally and link all contrasts to the same cache. Reject accidental scene overlap across splits before inference. Prevent reuse of noise or shuffle seeds. The two evaluation splits assess repeatability under this generator, with limited diversity in shape and palette.

### A0. Uniform anchors and layout controls

Render gray levels 0, 64, 128, 192, 224, 255 and the six solid palette colors once each. Display all twelve without sampling intervals. Compare pre- and post-rotation geometry at the same physical positions. Measure central versus boundary rows and columns, horizontal versus vertical neighbors and the raster seam between the last patch of one row and the first of the next. The seam has no non-seam match at the identical displacement on this grid. Show it alongside opposite-boundary pairs at the same distance with reversed horizontal displacement and treat the comparison descriptively.

For uniform images, inspect the input to the first decoder block and its unrotated keys as implementation controls. A constant grid can acquire structure from rotation, contextual processing and prefix tokens. Do not infer that all structure comes from positional encoding. Check whether any centered signal exceeds numerical replay variation before plotting normalized quantities.

### A1. Spatial structure without object identity

At each group's gray level, use gray ±24 with exactly half the pixels at each level. Render horizontal and vertical square waves with periods 28, 56 and 112 px, plus one pixel permutation and one balanced random assignment of whole merged tiles. Use matched phases for each orientation, seeded per group. These eight conditions share the same histogram. Reused deterministic patterns are fixed anchors. Summarize unique patterns and paired orientation differences by phase. Compare the processed pixel tensors and merged-tile means as well as model fields. A 28 px period can alias at the merged grid.

### A2. The main sequence

For each group render the following sequence on its uniform gray background. Coordinates below precede jitter and reflection. Use radius 22 px unless otherwise specified.

| Stage | Added item | Center in pixels |
|---|---|---|
| 0 | Uniform background | — |
| 1 | Primary circle A | (−56, −56) |
| 2 | Secondary square B, half-side 19.5 px | (56, −56) |
| 3 | Third-color circle C | (−56, 56) |
| 4 | Fourth-color square D | (56, 56) |

Choose the remaining colors in cyclic order, skipping used colors. Render the reverse addition order D, C, B, A as a paired control, sharing the endpoints. At each nonempty forward stage add a pixel permutation of the complete image and an independent permutation of its 28 px tiles. Compare organized content with the same pixel histogram and with preserved tile interiors. Verify the histograms and measure changed boundaries. The controls introduce edges and alter local statistics.

Also render A and AB over the group's whole-tile random background. Compare against that exact empty texture. This tests whether the incremental object response transfers to another background.

### B1. Single-object motion and geometry

Use the same isolated A and its exact blank. Draw a 5 × 5 grid with offsets {−112, −56, 0, 56, 112} px per axis around the jittered origin. At all 25 centers cross primary/secondary color with circle/square. Include all four cells per position. Analyze adjacent translations in both axes, and diagonal steps separately. Keep outermost rows and columns out of any fitted translation model. Report interpolation on a withheld inner cross and extrapolation to the outer ring separately if fitting a predictor.

At the jittered origin add horizontal and vertical scans at ±7, ±14, ±21 and ±28 px for the primary circle. Compare increments of identical length at different token phases. At that origin and at A's original center add radii 14 and 30 px and area-preserving ellipses of nominal radius 22, aspect ratio 2.25 at 0°, 45°, 90° and 135°. Include a square with half-side 22 as an equal-extent sensitivity check. Log raster area and bounding box for every comparison. Rotation of a circle is a renderer null. All primary integer-token comparisons use crop intersections without wrapping. Treat fractional shifts separately, showing raw grid samples and interpolation sensitivity.

### B2. Two-object interaction

Use the A2 anchor A. Place B at offsets (84,0), (112,0), (168,0), (0,84), (0,112), (0,168) under the same reflections. For each offset cross circle/square with primary/secondary color for B. Render B alone and AB with exactly the same B pixels. Reuse A and the blank. The (112,0) square in the secondary color links directly to stage 2. Require disjoint pixel masks, disjoint occupied merged tiles and an exactly zero pixel interaction after conversion to signed integers. Also verify the processed tensor interaction. Keep the two orientations paired at each distance. Coincident and occluded objects require separate controls and are outside this first run.

## 3. Capture and validation

- Pin Qwen/Qwen2-VL-7B-Instruct revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, BF16 inference, evaluation mode, slow processor, fixed image-first chat template and the same system prefix. Use “What color is the circle? Answer with one word.” for compatibility with the existing probe positions. This is a capture template even when no circle exists. Do not score answers. Verify that a different suffix with the same prefix preserves image keys on a pilot subset.
- Reuse the hooks in [competition_audit.py](steering/competition_audit.py) and the rotation and reconstruction checks in [query_fields.py](key_fields/query_fields.py). Save unrotated image K for zero-based L0, 4, 8, 12 and L16–27, all four KV groups, plus exact rotary tables, token positions and grid metadata. Reconstruct rotated K offline. The primary panel covers all 48 late layer/group pairs, with early layers as formation diagnostics. Do not count seven query heads sharing K as independent key observations.
- Capture final-token Q and reference visual scores on the pilot and a seeded 5% audit sample per split. Verify native score reconstruction at the existing absolute/relative tolerances 0.002/0.0003. Verify all 256 token positions with a tile-index image. Recheck archive hashes for the existing horizontal, vertical and SVD 3–8 probes. Apply their archived global normalization and final-token rotation. Retain slice norms and all 336 late head maps. Do not relabel SVD 1–2 as the fitted axes.
- Run a pilot on all uniform anchors and two development groups. Repeat a blank, A, B and AB across identical and reordered batches, including singleton inference. Quantify raw and centered error floors per layer/group. Use the maximum replay discrepancy times five as a descriptive sensitivity threshold, report values below it, and leave unstable ratios undefined. Recheck a subset with FP32 rotation. Stop on grid, hash, reconstruction, clipping or mask failures. Freeze batch size, software versions, seeds, thresholds and display choices before evaluation.
- Budget up to 200 non-anchor image slots per group (8 texture, 17 sequence and controls, 129 additional single-object and 46 additional two-object slots after explicit reuse). With 60 groups and 12 anchors this is at most 12,012 images, about 46.9 GiB for raw K alone. Before launching, materialize the unique-image count and disk estimate. Raw K costs 16 × 4 × 128 × 256 × 2 bytes = 4 MiB per unique image before compression. Stream by group, cache by RGB hash plus model/processor configuration, compute summaries in float64 and store audit examples. Keep manifests, masks, split IDs, hashes, failures and configuration with the results.

## 4. Measurements and decision rules

**A. Spectrum and shared patterns.** Show raw mean-key norm, centered energy, singular values, effective rank \((\sum_i\sigma_i^2)^2/\sum_i\sigma_i^4\) and ranks reaching 90% and 99% energy. Near-zero centered fields have undefined effective rank. At r = 2, 4, 8, 16, 32 compare spatial subspaces using principal angles and reference coverage

$$
C_r(I\mid J)=\frac{\|V_{J,r}^\top F_I\|_F^2}{\|F_I\|_F^2}.
$$

Report the gap to the input's own rank-r coverage. Use the matched blank, a development-only shared basis from the mean trace-normalized spatial Gram of A2 stages 0–4 with equal stage weights, and a shuffled-grid reference with the same rank. Exclude degenerate anchors and report exclusions. Do not fill null directions with arbitrary SVD vectors. Inspect singular gaps, compare tied clusters by projectors and avoid naming individual near-tied modes. Report r = 8 first and the complete curves. A coverage gap can reflect redistribution of gain. Also measure projection outside the numerically supported reference span and vary its cutoff.

**B. Locality and translation.** Compute raw \(D_A=K_A-K_0\). Map \(\|D_A(:,i)\|_2\) for every token. Report squared energy share and energy per tile in occupied tiles, the one-tile outer ring and remaining background. Match background samples by boundary distance and earlier/later raster position where possible. For a translation, compare \(D_{A'}\) with the shifted \(D_A\) and with unshifted \(D_A\) on identical valid support. Report cosine and relative error on the full intersection, destination footprint plus ring, and distant background. Include a wrong-direction equal-length shift. Compare pre-rotation, post-rotation and the original keys re-rotated at destination positions. The latter isolates the final known rotary transform. Do not infer whole-model equivariance from this correction.

**B. Attribute dependence.** For color and shape separately, compute the difference of position increments across attribute levels. Compare its norm with the sum of the two increment norms. Repeat on coverage-pooled object keys, background-subtracted full grids and aligned local windows. A moving mask alone can create a full-grid interaction under additive object codes. Use translated raster pixels and a synthetic additive object-code fixture to calibrate this distinction.

**B. Composition.** Predict \(K_{AB}\) by \(K_A+K_B-K_0\). Map the residual \(R=K_{AB}-K_A-K_B+K_0\) and report

$$
\eta=\frac{\|R\|_F}{\sqrt{\|D_A\|_F^2+\|D_B\|_F^2}}.
$$

Evaluate raw, centered and fixed-probe residuals. Report absolute magnitudes and separate A, B, ring and far regions. Compare near versus far at matched orientation and attribute combination, then same versus different color and shape. An interaction indicates non-additivity of the measured representation. It does not identify semantic competition.

**Evidence.** Primary paired outcomes are the rank-8 blank coverage gap from A to AB, aligned versus unaligned error for 56 px translations, and near-minus-far interaction at 84 versus 168 px. Show all conditions, including nulls. Within each group average matched conditions equally, then summarize the median across the 48 late layer/group pairs and retain the full layer grid. Report group means and 95% paired bootstrap intervals with 10,000 group resamples per evaluation split, preserving each scene family. Report fixed anchors individually. No independent sampling claim for tokens, layers or repeated anchors. Treat additional factor contrasts as exploratory. If the blank lacks eight stable modes, mark that comparison unavailable and show the supported ranks plus the shared-basis analysis separately. No claims about answer necessity or natural query use in A/B.

## 5. Figure storyboard

Every main plate uses the same evaluation group (split 1, group 0), L21 KV group 0 and its first query head as an illustrative default, fixed before inspecting data. Show the full 16 × 4 layer/group summary and a complete example index. Late probe panels are unavailable for early layers. Hold color scales fixed across matched inputs and disclose clipping. A common scale for each row preserves magnitude. A separately labeled unit-norm view reveals shape. Use a zero-centered diverging scale for signed fields and a sequential scale for norms. Draw 16 × 16 cells without smoothing, y downward, with thin coverage contours. Label raw versus centered quantities.

1. **From blank to four objects.** Columns are A2 stages 0–4. Rows show RGB, patch geometry, raw change from blank, a fixed blank-derived direction, frozen horizontal, vertical and SVD 5 fields, and the singular spectrum. Put the incremental change from the preceding stage directly below each field in a companion plate. The texture branch gets a matched plate. If a blank mode is unstable, leave it unavailable and show a separate shared-direction row.
2. **Geometry linked to the image.** Fit a single PCA frame on development keys per layer/group with equal stage weights and a common center. Project all 256 keys with the same frame, axes and limits. Connect original horizontal and vertical neighbors, color by original row and column using a common 2D spatial legend, and outline occupied tokens. Show PC1–2 and PC3–4 with retained energy per image. Pair with a 256 × 256 distance matrix and horizontal/vertical neighbor-distance maps. Use the spatially centered patch vectors for the main frame and show mean-key displacement separately. A selected patch should be identifiable by its row and column in every view. Do not interpret crossings in a projection as high-dimensional collapse.
3. **Available patterns versus fixed coefficients.** For each input show its own first four spatial modes with singular values, the same four reference directions evaluated on that input, and their signed differences from the reference. Use the development mean trace-normalized channel Gram (the average of \(F_I^\top F_I/\|F_I\|_F^2\) with equal stage weights) to obtain shared reference directions. Align signs to a reference only for display. Show a cluster energy map for tied modes. Add coverage curves, principal angles and reconstruction cost below.
4. **Move one object.** For three adjacent positions show input, raw change magnitude, signed fixed-probe response, object-aligned response and residual after shifting. Plot translation error against step length and phase, separating whole-tile from fractional movement. Include color, shape, scale and orientation small multiples.
5. **Add two objects.** Show blank, A, B, observed AB, additive prediction and residual side by side for each probe. Use a separate norm row for K. Compute the prediction before taking norms. Summarize residual versus distance by orientation, color and shape. Include the pixel residual as a zero control.
6. **Where the effect appears.** Show layer × KV group heatmaps for energy, coverage gap, motion error and interaction, with paired pre/post views. Put per-group observations and uncertainty beside aggregate curves. Keep development, evaluation and replication visibly distinct.

Export source arrays, scales, denominators, rank cutoffs and example IDs with each figure. Verify that displayed probe maps equal direct matrix products, that a pure channel rotation preserves the spatial Gram, that a synthetic local additive input yields zero interaction and that a known integer shift gives zero aligned error. Review the final figures at reading size. A linked explorer can reuse the same arrays after the static figures are validated.
