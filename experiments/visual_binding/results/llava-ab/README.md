# Spatial matching in LLaVA-1.5-7B

[Motion](motion.json) · [Operators](operator.json) · [Referent switches](switch.json) · [Paired checks](checks.json) · [Code](../../llava)

A horizontal signal is weak in the smoothest pooled key fields but contributes to natural visual selection. Both horizontal and vertical motion features transfer to changes of referent. The interaction is strongly anisotropic. These results support functional alignment in a decoder without M-RoPE. The comparison changes the vision encoder, grid, decoder and training data together, so it cannot isolate the effect of positional encoding.

![Geometry, local alignment, gain and fixed-image reconstruction](summary.png)

## A. Moving objects

The same 24 shape–color assignments and 81 locations as [the original motion study](../functional-geometry/README.md) give 1,944 prompts with three fixed distractors per assignment. The underlying 448 px scenes are resized to 336 px. Coverage integrates each original object mask over the 24 by 24 patch grid. Keys are post-rotation, weighted by normalized coverage and divided by the square root of head width. All results use decoder blocks 20–31, the last twelve, with 32 heads each. The Qwen2 reference uses its own last twelve blocks. Relative depth differs.

![Axial projections](trajectories.png)

Each panel projects axis-averaged trajectories onto the first two PCs of their across-assignment mean. Orientations are chosen for display. Panels have different scales. The following fits use full-dimensional data after subtracting each trajectory mean.

| Representation | Linear | Linear and squares | Arbitrary additive | Additive transfer | Lookup transfer |
|---|---:|---:|---:|---:|---:|
| Query | .603 | .808 | .900 | .531 | .531 |
| Object key | .367 | .536 | .865 | .719 | .805 |

The first three columns average within-assignment fits. The last two predict centered trajectories on 16 assignments from eight donors. The horizontal linear feature alone explains 2.45% of K variation, compared with 34.24% for the vertical feature. Both axes nevertheless enter the crossed interaction.

**Matching.** Double-center the query-by-candidate score matrix within head and assignment. In descriptive projections on the 16 test assignments, diagonal terms capture 81.88% of its energy and the full four-by-four interaction captures 88.25%. The x–x and y–y terms alone contribute 19.67% and 59.09%. The two quadratic diagonal terms together contribute only 3.13%.

Fit each head on 41 even-parity query positions of the eight donors. Predict all 81 candidates for 40 odd-parity queries on each held-out assignment. Mean interaction scores are .607 for the two matched linear terms, .670 for the full matrix and .657 for relative offsets. Full minus linear is +.063 [.048, .078]. Full minus offset is +.013 [−.004, .032]. The latter difference is inconclusive. The first comparison adds off-diagonal terms as well as curvature.

**Local pairing.** At 49 interior anchors, measure central differences with endpoints one lattice step away (28 original pixels, 1.5 LLaVA patches). Average query–key products across heads before testing the minimum eigenvalue of the symmetric part. Cyclic identity shifts pass at 99.57% of matched anchors versus 72.19% after a seeded anchor permutation. Across every ordered pair differing in both shape and color, positivity falls from 99.38% at zero distance to 0.07% beyond eight lattice steps. The last bin contains only opposite corners. Repeated anchors are dependent. Distance also changes the distribution of absolute positions. The earlier Qwen local experiment used a different lattice.

### Spectrum and graph modes

Evaluate both motion predictions and leave-one-layout-out referent predictions in the motion test operator. The isotropic comparison preserves the energy of each query head. Wrong-head controls roll operators within each layer by one, two or three heads.

| Prediction | Relative score gain | Wrong head | Relative Fisher gain | Top eight raw | Top eight score |
|---|---:|---:|---:|---:|---:|
| Motion | 3.95 | 0.97–1.06 | 3.95 | 30.2% | 86.5% |
| Referent | 3.53 | 0.92–1.04 | 3.88 | 29.6% | 84.0% |

![Mean score fields on held-out scenes](fields.png)

Extract four graph-smooth directions per head from the fit fields by whitening with the score Gram matrix. Pool with the leading four right singular vectors of the concatenated mean response maps. Fit a coordinate readout using donor masks and locations only after extraction. Held-out object R² in x, y, x², y² order is .013, .998, .003, .990. This constrains the leading pooled smooth span under this extraction rule, not the full operator. The top row shows those modes in singular-value order with arbitrary sign. The bottom row shows actual motion fit directions. Each map has its own symmetric color range.

## B. Fixed-image switches

The 24 layouts have four assignments each and four questions per image. Identical visual keys were verified for all four prompts, yielding 1,152 ordered contrasts. Predict from an observed source query and physical feature displacement. Evaluate the fraction of squared change explained relative to copying the source, pooling within image then averaging images. Conditional attention normalizes over visual tokens. The visual column includes competition with text using the source text partition for predictions.

| Predictor | Raw Q | Centered scores | Conditional attention | Visual attention |
|---|---:|---:|---:|---:|
| Swapped axes | −.175 | −.328 | −.086 | −.183 |
| Frozen linear | .149 | .369 | .432 | .437 |
| Frozen four | .163 | .431 | .481 | .487 |
| One calibrated gain | .163 | .436 | .498 | .502 |
| Refit four | .201 | .471 | .549 | .544 |

Calibration and refitting exclude all permutations of each tested layout. Frozen four improves on linear by .049 [.039, .059] in conditional attention. In a post hoc axis check, horizontal features alone give .229 and vertical features .266. Adding horizontal features to vertical improves prediction by .214 [.188, .241]. The coordinates come from the annotated scene. This evaluation does not ask the model to locate the object from scratch.

**Transmission.** Project the observed query change onto the leave-one-layout-out referent span. It contains 27.32% of pooled query energy. Relative to the Euclidean remainder, its score gain is 4.42 [4.27, 4.56] and its source-conditional Fisher gain is 4.05 [3.82, 4.27]. The signed score cross term is 4.99% of total energy. This ratio uses a different denominator from the isotropic spectral comparison.

**Reconstruction.** Six folds hold out four entire layouts each. Project observed target changes onto position, position plus noun, and position plus noun and color spans. Conditional attention reconstruction averages 71.2%, 90.2% and 95.8% across folds, versus 81.4%, 89.3% and 95.8% for matched PCA. Nouns covary with identity. Answer information may already have entered late queries. These descriptive fits establish neither uniqueness nor independent causal roles.

### Checks and limitations

The six-color first-token ranking gives 1,883/1,944 and 314/384 hits. Purple uses two tokens, with a distinct first token among the six. These are restricted candidate scores, not free-generation accuracy. Red accounts for 40/61 and 36/70 errors. All examples remain in the main estimates. On the 19 perfect motion assignments, additive fits are .900 for Q and .865 for K. On the 41 perfect switch images, frozen prediction gives .463 and nested reconstruction pooled on that subset reaches .956. These are post hoc restrictions without refitting.

Intervals are percentile 95% bootstraps with fits fixed. Resample test assignments in A and full layouts in B. Use 5,000 draws for paired differences and 3,000 for individual estimates or transmission. The checks use the same donors and repeated scenes. No random initialization, intervention, photo evaluation or additional model was run here.

## Reproduction

[Smoke test](https://modal.com/apps/cnwangyuhan/main/ap-VA50msAVOszUejj89Cq5Ij) · [Collection](https://modal.com/apps/cnwangyuhan/main/ap-V2YKR9LRlUMv1TIl7vCOQm)

Run from the repository root. The local cache uses about 6.5 GiB. To reuse existing shards, run the panel generator and skip the three Modal run commands. GPU stages request one L40S only. The model revision, layer range, token IDs, seed-derived assignments and panel metadata digest are recorded in motion.json and the source. Use a fresh volume prefix and local directory for changed experiments.

```bash
.venv/bin/python -m experiments.visual_binding.llava.panels
.venv/bin/modal run experiments/visual_binding/llava/collect.py::prefetch
.venv/bin/modal run experiments/visual_binding/llava/collect.py::collect
.venv/bin/modal run experiments/visual_binding/llava/collect.py::collect --no-smoke
.venv/bin/python -m experiments.visual_binding.llava.download
export VECLIB_MAXIMUM_THREADS=4
for stage in geometry operator switch check plot; do
    .venv/bin/python -m experiments.visual_binding.llava.$stage || exit 1
done
```

The smoke test reconstructed the last-token attention output including values and output projection with maximum layerwise relative error .00317 against BF16 SDPA. Every batch checked visual mass from the text and image partitions. Full collection took 221.1 seconds after 10.2 seconds of setup, peaking at 18.79 GB allocated CUDA memory. These timings exclude scheduling and are not billing records. Motion moments were accumulated during collection. Local CPU analyses used compact motion shards and one full key field per switch image.

## Follow-up on the missing horizontal axis

[Projection data](laplace.json) · [Signed fields](laplace_fields.npz) · [Analysis](../../llava/laplace.py)

![Gain and smoothness ranks for motion and referent directions](laplace.png)

Use the eight motion donors to form G and R. For each head solve Rv = λGv in ascending order, with VᵀGV = I. For each direction q, square the coefficients VᵀGq, sum across heads by rank, and divide by the total score energy. The plotted gain comparison uses the same G metric and donors, with singular directions sorted from highest gain. Motion fits the eight donors and Referent fits all fixed-image switches for this descriptive comparison. The two query families share the same operator. Ranks are head-local and do not identify one common vector. The held-out band maps sum signed contributions across heads. Neither the plot nor the energy shares are causal measurements.

The peak smoothness ranks in feature order x, y, x², y² are 12, 1, 9, 2 for both families. The gain ranks are 7, 2, 3, 3. Ranks 9–16 account for 67.3% of motion x and 68.7% of referent x. The truncation error in the separate test Gram matrix leaves 81.3% and 81.6% of x energy explained by the first 16 modes. The grid-only check applies an orthonormal DCT-II to each head's held-out mean score map before summing squared coefficients. For both families the peak frequency pairs (horizontal, vertical) are (1,0), (0,1), (2,0), (0,2). The equal-frequency x and y modes on the square grid are degenerate. Their different generalized ranks depend on the key fields.

| Modes per head | Global SVD dimensions | Held-out x | y | x² | y² |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | .013 | .998 | .003 | .990 |
| 4 | 16 | .710 | .999 | .236 | .996 |
| 16 | 4 | .030 | .998 | .000 | .983 |
| 16 | 16 | .915 | .999 | .761 | .996 |

These are exploratory widths evaluated on reused assignments. Each row fits a separate physical readout on donors. Increasing the global output dimension changes capacity. The scan is not a held-out selection of an optimal spectral cutoff. The original 4 × 4 result was reproduced to within 1e-5. Code checks both Gram identities, exact reconstruction and energy conservation.

Run locally after downloading the shards.

```bash
.venv/bin/python -m experiments.visual_binding.llava.laplace
.venv/bin/python -m experiments.visual_binding.llava.plot_laplace
```
