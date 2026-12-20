# When do spatial directions compose?

Two questions require different measurements. Can two fixed query covectors track movement in other directions and elsewhere in an image? Can those same directions control the answer through a single residual addition?

## Movement geometry

![Transport maps](transport.png)

For an object moving at position p, let J be the two-column derivative of its coverage-weighted rotated key, scaled by the square root of head width. We estimate derivatives with a one-patch central difference on each side. For each KV group U has two columns in key-dual coordinates. G averages the two-by-two products U-transpose times J over heads and layers. The effective address is defined by this same pooled projection. All directions below are column vectors.

- For fixed keys, linear query combinations give exact linear combinations of score increments. This identity alone does not establish which physical direction a command selects.
- Under a differentiable approximation the directional response to motion along command d is the quadratic form of G at d. Only the symmetric part S contributes. A strictly positive smallest eigenvalue of S is necessary and sufficient for a positive first-order response in every nonzero matched direction. This allows shear. To recover arbitrary coordinates accurately, one can additionally require G close to a common positive scalar times identity in operator norm. A relative error below one guarantees positivity. For a fixed change of command coordinates, apply the same test to the transformed pairing.
- A uniform lower bound on a continuous straight segment integrates to a positive lower bound on the corresponding endpoint score difference for that moving object. The sampled finite differences do not certify the continuous condition. Neither local nor pathwise monotonicity guarantees a win over other objects. Even for a single linear object score the command must overcome each competitor's baseline advantage. Different tokens, gain, nonlinear transport, softmax competition and downstream readout add further constraints.

The new sweep uses 45 offsets spaced by 56 px, spanning ±168 on each axis with the four corners removed. Eight scene assignments are measured both alone and with three fixed corner distractors. Each layout tracks one fixed object across positions. Offsets are relative to image center with y increasing downward. There are 104 unique axial endpoint images per assignment and context. The original dual comes from 48 prior movement groups at offsets within ±84. Additional fits use 18 anchors and the first four new assignments with distractors, leaving the last four for evaluation. The distributed subset spans the grid in row-major order. The pre and post conditions refit the same procedure separately using keys before and after the current layer's rotary transform. Earlier layers still use position encoding. Relative map differences are 1.39%, 1.41% and 1.32% for left, right and distributed fits.

We also rendered true diagonal displacements of one patch on each axis, dividing by the diagonal step length. Four held-out assignments, two contexts, 45 anchors and two diagonal orientations give 720 measurements, with substantial within-scene dependence. For the original dual the axial prediction correlates at 0.976 with measured diagonal responses and predicts 701/720 signs. Of 277 anchor-context instances with positive definite S, 276 have positive responses on both diagonals. Of the other 83, 63 fail at least one. The native directions give 249/250 and 79 failures in the other 110. A distributed fit yields 718/720 positive diagonal responses, compared with 653/720 for a left fit and 671/720 for a right fit. See oblique.json for full results. Positive definiteness of the average does not certify each head.

## Single residual addition

![Write scale and competing targets](composition.png)

The original K dual uses the prior movement experiment's ridge solution and the inverse rotation at the fixed last prompt position. Each raw query direction stacks 28 heads per layer. For each axis the static write sums the transpose of each L22–27 query projection applied to its matching direction, multiplied elementwise by that layer's input RMSNorm weights. We normalize each resulting 3,584-vector independently. This approximates transport by identity skip paths and ignores the RMS denominator and its derivative. The next-layer variant retains only L22. The Jacobian variant instead averages normalized vector-Jacobian products on 16 training images at the final prompt token. Its reproduced Q differs by at most 0.37% in relative norm. The static variants need no activation gradients. The direction fit uses object support and movement labels. Gain selection uses answers on separate cardinal tasks.

Intervention occurs once after zero-based block 21 on the last prompt token before generating an answer. Test-time writes use two fixed vectors, signed command coefficients and gain. All subsequent attention and residual computation runs normally. No object masks, receiver gradients, donor activations or score replacement enter these single-write arms. Multi-query replay is a separate comparison. All reported answers are first-token argmax over six colors, with strict margins stored separately.

| Test | Static | Jacobian | Next layer | Earlier gradient write |
|---|---:|---:|---:|---:|
| Grid H, V, D out of 48 each | 25, 33, 44 | 29, 34, 45 | 23, 38, 43 | 26, 42, 47 |
| Grid removed and two target shapes changed | 31, 29, 46 | 34, 27, 46 | 28, 32, 45 | 30, 35, 46 |
| Same-quadrant targets at 25, 45 and 65 degrees | 15, 27, 28 | 17, 25, 28 | 15, 24, 29 | 16, 20, 35 |

Groups 228–243 selected gains on horizontal and vertical commands only. Groups 244–291 test normalized residual commands across three paired layouts. The static axes have dot product 0.006. The static write at gain 64 reaches 44/48 diagonals compared with 19/48 when adding both full-strength axes. A new set of groups 292–339 fixes the two diagonal coefficients at signed 1/sqrt(2), obtaining 44/48 versus 17/48 for the full sum. Random axes at matched gain obtain 0/144. The independent commands produce all three grid answers correctly in only 15/48 scenes, versus 30/48 for the multi-query comparison. Four-vs-four sign tests below address the unique-corner shortcut.

On groups 244–291 we recorded Q without changing it, comparing a diagonal response against the sum of its exact two component responses. The mean cosine of centered L22–27 score changes is 0.999 at norm 16 and 0.979 at norm 64, with relative errors of 4.4% and 20.6%. The latter field has mean cosine 0.765 with the downstream portion of the requested multi-query edit. Repeated diagonal logits differed by up to 0.0625 from the original batch with zero winner changes across the three comparable methods. The test of spatial support on groups 292–339 yields 28, 18 and 43 diagonal hits for left, right and distributed static fits at equal training counts. Even the distributed fit reaches only 14/48 horizontal targets.

## A stronger test of sign composition

![Four competing corners](corners.png)

The same input asks about the center in every trial. Each of four sign combinations requests a different corner, all present in that image with distinct colors. The signed sum uses fixed coefficients with magnitude equal to the scale divided by the square root of two. This keeps both axes linear in the command. All Q and residual directions remain frozen.

The original grid calibration transfers poorly to groups 340–387. The six-layer static direction at 64 produces 44/192 correct with 143 center answers. The next-layer direction at scale approximately 90.51 gives 115/192. To test whether cardinal calibration with equal competitor count helps, groups 388–403 place one competitor in each cardinal direction. We select gain by cardinal accuracy, breaking ties by mean margin and then smaller gain. Groups 404–451 are fresh four-corner scenes. The table includes previous fixed settings and an exploratory multi-query strength sweep.

| Method | Scale | Correct / 192 | All four / 48 |
|---|---:|---:|---:|
| Static | 64 | 32 | 0 |
| Static, recalibrated | 80 | 19 | 0 |
| Jacobian | 64 | 67 | 0 |
| Next layer, recalibrated | 80 | 108 | 1 |
| Next layer | 90.51 | 111 | 2 |
| Multi-query | 300 | 16 | 0 |
| Multi-query | 450 | 141 | 11 |
| Multi-query | 600 | 182 | 38 |

The recalibrated next-layer write at 80 has 82 center answers and two incorrect corners. Its scene-bootstrap 95% interval for six-color accuracy is 50–62.5%. A diagnostic that ranks only the four corner colors gives 175/192, including 35/48 images with all four ranked correctly. The matched question still names the center. Excluding the center and absent color changes the scoring task and cannot be used as actual answer accuracy. The random-direction control ranks 53/192 correctly among corners. These scores show separable relative preference and center competition. They cannot locate where the center preference arises. The strongest tested multi-query arm uses a different intervention and budget. No universal impossibility claim follows for other single-write constructions.

## Reproduction

From the repository root with the project environment and configured Modal profile, retain the earlier address-space movement files, angular fit, field-experiment axes and balanced-key-fields rotary tables. Run the stages sequentially.

```bash
export PYTHONPATH=.
for stage in geometry diagonal fit evaluate diagnostic confirm corners gain
do
  .venv/bin/modal run experiments/visual_binding/duality/dual_write.py::$stage
done
.venv/bin/python -m experiments.visual_binding.duality.analyze_dual_write
.venv/bin/python -m experiments.visual_binding.duality.plot_dual_write
```

The figures use the existing local data-visualization helpers. Seed 2026121606 controls the new movement sweep and corner permutations. Assignment IDs use field seed 2026121604. Earlier movement data use 2026121605. Model revision eed13092ef92e448dd6875b2a00151bd3f7db0ac, H100, Torch 2.8 and Transformers 4.57.1. Raw motion and diagonal files contain finite differences. The JSON files retain six-color logits, selections and environment metadata. Summary and behavior files include tie-sensitive checks. No labels or gradients from evaluation images are used to construct the frozen direction. Baseline, replay and read-only diagnostic passes are separate from the single-write inference path.
