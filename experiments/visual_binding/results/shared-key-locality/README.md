# Does the shared field localize a referent?

A retrospective analysis of 2026-12-16-shared-key-fields and native-duality, plus fresh K collection for the 48 native-duality grids. No new answer intervention. All 192 six-color baseline logit vectors matched the saved checks exactly. Footprint-averaged keys agreed within numerical precision (atol 3e-6, rtol 1e-6).

![Spatial score contrasts](locality.png)

## Spatial scale of the old decomposition

Two blocks of 256 images balance the marginal locations of three one-patch objects. Identity, color and background are fixed. Use the original spatially centered, rotated K divided by the square root of head dimension. Within each of 48 layer–KV groups compute the Gram matrix of the mean and subtract it from the mean Gram matrix to obtain the varying component. Normalize each Gram entry by the geometric mean of the two corresponding diagonal entries. The average neighbor correlations are .710 shared and .214 varying. The varying term includes noise and input-dependent changes at individual patches. Its short correlation range alone does not imply useful localized attention.

For each group average half the squared pairwise difference over pairs at a fixed axial offset. Divide the component average by the total average, then average ratios across groups. Shared energy is 24.62% by trace, 12.41% at one patch and 22.71% at eight patches. A symmetric cross-block mean product gives 12.29% at one patch. These are spatial differences within images. Earlier movement experiments tracked an object across different renders.

## Fixed queries on changed key fields

For each native grid subtract the four-prompt mean Q from each last-token Q. Rotate and pair with each candidate K grid, averaging scaled scores across zero-based L16–27 and all 28 heads per layer. Raw Q is also reported. Centering K per image changes neither peak nor within-image score contrasts. This is an equal-weight mean of pre-softmax scores. Softmax, text competition, value projections and answer logits are outside the diagnostic.

Each trial uses the original target's touched patches. Object hit means that target has highest mean score among the four original footprints. Peak hit means the highest scoring patch among all 256 falls in the target footprint. Gap is mean target footprint score minus the average of the other three. Evaluate after averaging donor fields. Donors recur and questions share images.

| K reference | Contrast object hits | Contrast peak hits | Contrast gap | Raw Q peak hits |
|---|---:|---:|---:|---:|
| Old balanced mean | 192 | 22 | .333 | 0 |
| Four grid layouts equally weighted | 189 | 26 | .531 | 0 |
| Opposite quadrant layout | 32 | 19 | −.073 | 0 |
| Same layout with target shape and color both changed | 189 | 85 | 1.319 | 49 |
| Same layout | 192 | 124 | 1.447 | 56 |
| Original grid | 192 | 176 | 2.157 | 168 |

Each row has 192 trials. The four-layout mean averages the other 11 images of the same quadrant and 12 in each remaining quadrant with equal layout weight. The opposite quadrant retains the center. Changed-identity selection uses a smaller subset of same-layout donors. Scores use receiver masks throughout. The separate native section in summary.json pools donor keys with donor masks before comparison and gives a slightly different same-layout gap. The full section supplies the table.

The plot averages the 12 lower-right grids with common color limits. Boxes bound the union of target footprints. The 48 grids use larger objects and a different background from the original balanced study. The grid-wide mean helps control for this difference. The grid distribution always fills the center. Same-layout and original-image differences can reflect shape, color, mask extent, background and interaction with distractors. They cannot be attributed to semantic matching alone.

## Reproduction

Run from the project root with the original balanced-key-fields and native-duality caches. Model revision eed13092ef92e448dd6875b2a00151bd3f7db0ac and native-duality seed 2026121901. The new full-grid cache lives in output/binding_circuit/grid-key-fields.

```bash
export PYTHONPATH=.
.venv/bin/modal run experiments/visual_binding/key_fields/grid_key_fields.py::collect
.venv/bin/python -m experiments.visual_binding.key_fields.revisit_shared_fields
.venv/bin/python -m experiments.visual_binding.key_fields.plot_shared_locality
```
