# Do natural queries implement the spatial dual?

The fixed key-derived axes capture a transferable part of the native spatial response. The remaining response also transfers between identities at matched locations. Its direction changes substantially with distance between locations. A fixed downstream readout detects location early in text states, but its causal effect on the late query increases much later.

## Natural pairing

![Local pairing and transport](pairing.png)

Qwen2-VL-7B-Instruct, revision eed13092ef92e448dd6875b2a00151bd3f7db0ac, 448 px images, one merged patch per 28 px, positive y down. All answers use the first-token argmax over six color logits. Block numbers start at zero. Natural runs scored 1,440/1,440 moving-object images and 192/192 same-image prompts.

With three fixed distractors per assignment, move a fixed object through the same 60 offsets for each of the 24 shape × color combinations. Use axial central differences at 25 anchors in the central ±4 patches, with endpoints one patch away. Both the image and Q change. The measured K tracks the moving object's coverage-weighted rotated key divided by the square root of head width. For each head use the last prompt query after rotation. Average the two-by-two products over 336 heads in blocks 16–27, repeating each KV group across seven queries.

$$
G_{IJ}(p,r)=\operatorname{mean}_{h}\ J_{q,I,h}(p)^\top J_{k,J,h}(r).
$$

The test is positivity of the smaller eigenvalue of the symmetric part. Each matrix has command axes in rows and movement axes in columns. This tests sampled secants of two representations. It does not certify a continuous derivative, a peak at the target or a correct answer.

All 600 within-assignment matrices pass. A cyclic change of shape and color at fixed anchors gives 600/600, 567/600 after functional removal of all three axes. Swapping the two K axes gives 0/600. Permuting anchors gives 44.2%. The extended distance comparison uses every receiver differing in both shape and color, 15 per source. The 8,999/9,000 same-anchor successes are dependent observations. Both identities and locations recur. Each source assignment has a single background and distractor configuration. Intervals in the cyclic comparison resample source rows with receivers fixed.

| Anchor distance in patches | Natural | XY component | XY + radial | Remaining |
|---|---:|---:|---:|---:|
| 0 | 99.99% | 96.02% | 99.20% | 94.30% |
| (0,2] | 99.75% | 96.64% | 98.28% | 88.18% |
| (2,4] | 81.82% | 97.12% | 96.12% | 52.14% |
| (4,6] | 44.30% | 96.86% | 86.98% | 11.51% |
| (6,8] | 6.24% | 95.38% | 59.91% | 1.60% |
| >8 | 2.20% | 91.49% | 21.62% | 0.90% |

The XY component uses natural coefficients. The unit artificial XY directions alone pass everywhere on this grid. Matrix gains add across complementary components, positive fractions do not. Distance bins also change the distribution of absolute locations and orientations.

The second test uses 48 four-object grids, four equally represented quadrants and four prompts per image. In each quadrant each slot sees each shape three times and each color twice. Shapes, colors and distractors are coupled within each assignment. The two signed edge pairs per grid compare horizontal and vertical differences anchored at the center and at the opposite corner, oriented along positive image axes. The keys average touched patches. All 96 within-image matrices pass. These are finite object contrasts with different words and colors, not motion derivatives. The additional grid cross test shifts assignments by seven, changing quadrant too.

## Reading the coefficients

Use the frozen XY and residualized radial directions from radial-control as columns of U in pre-rotation coordinates. The block metric M uses per-KV centered key covariance from 512 prior balanced images pulled back through the fixed query rotation. For a query difference and its induced score field use

$$
W=(U^\top M U)^{-1}U^\top M,\qquad c=W\Delta q,\qquad \Delta q_{\rm rem}=(I-UW)\Delta q.
$$

Within-assignment centered energy explained is 8.36% and 7.29% in Euclidean Q coordinates and 27.39% and 26.33% in the reference score metric for movement and grids respectively. Euclidean fits evaluated in that same score metric explain 20.59% and 18.89%. Functional coefficient correlations with x, y and squared radius are (.951, .951, .786) and (.925, .977, .812). Grid radial coefficients rise 22.41 from center to average edge and another 15.59 to the corner. This does not establish pure distance coding.

![Token traces](trace.png)

Split W into query-layer blocks. Apply a fixed three-row readout to every post-block residual, using an identity skip approximation through blocks 22–27 and folding RMSNorm weights into the readout.

$$
B=\sum_{l=22}^{27} W_l W_{Q,l}\operatorname{diag}(g_l),\qquad
\hat c(h)=Bh/\sqrt{\|h\|^2/3584+10^{-6}}.
$$

This is a probe, applied even outside its construction layers. Correlations center each assignment separately. Zero-variance cells are drawn at zero. The moving image itself reveals position before the shape word. Only the fixed-image condition isolates changing reference. In it, last-token XY correlations reach .83/.88 by L9, but the within-image RMS spread is 3.02/2.55 versus 33.72/34.97 at L21. Early correlation can reflect a weak signal.

## Removal and restoration

![Ablation effects](ablation.png)

Use target minus center differences and 144 peripheral questions, with mean original margin 9.585. Q intervention holds visual scores at native plus the requested field change, leaving text scores live. Residual interventions change one last-token state after L21 with all later computation live. Project raw residual differences onto either the previous steering span (next-layer XY and Jacobian radial) or the row space of B using a pseudoinverse. Their principal cosines are .760, .680 and .542. Individual terms use simultaneous coefficients. The probe trace normalizes states, whereas the intervention acts on raw differences.

| Intervention | Joint loss, logits [95%] | Hits | Equal-norm native remainder loss | Norm-random loss | Field-random loss | Hits after full removal then restoring only the projection |
|---|---:|---:|---:|---:|---:|---:|
| Visual Q | 2.53 [2.33, 2.75] | 144 | 7.27 | .73 | 1.09 | 1 |
| Steering span | 1.32 [1.17, 1.48] | 144 | 2.88 | .00 | .51 | 0 |
| Readout span | 4.52 [4.04, 4.99] | 134 | 3.78 | .04 | 2.64 | 20 |

Full removal alone gives zero hits for all three. Exact cancellation of the projection edit recovers baseline, an implementation check. The native remainder matches raw norm, not field magnitude. Random directions lie in the corresponding complement, three per trial. Match centered field norm on the current image over L16–27 for Q and measured L22–27 Q changes for residual writes. Two rescaling iterations give field ratios (5th, median, 95th percentile) of (.956, .993, 1.001) for steering and (.807, .925, .991) for readout. The latter control undershoots and needs mean norm 224 versus 24.7, so interpret cautiously. The two residual spans also have different native projection norms. Intervals use 4,000 paired scene bootstrap draws.

An independent forward at each site removes the B row-space component at that single token. Measure the signed projection of the change back toward the center on the original L22–27 coefficient contrast, pooling three prompts within image before averaging. Overshoot can exceed 100%.

| Site | Late contrast removed | Margin loss | Equal-norm remainder loss | Full state contrast loss |
|---|---:|---:|---:|---:|
| L15 shape | 6.9% | .43 | .25 | 15.18 |
| L19 question mark | 7.2% | .24 | .28 | 2.30 |
| L18 last | 22.1% | .60 | .73 | 7.24 |
| L21 last | 103.4% | 4.52 | 3.78 | 17.29 |

Removing the L21 steering projection instead removes 54.2% of that signed contrast. All unedited logits agree exactly across the four-question check and the single-prompt intervention baseline. The initial grid cache saved only the first baseline prompt. All four were collected in the independent check, which supplies the reported baseline. The collector now also saves the complete baseline.

These tests do not distinguish copying, recomputation or an earlier change of basis. The L21 readout can erase the measured signed projection without eliminating most correct answers. No claim of a unique three-coordinate mechanism follows.

## Reproduction

Run from the repository root with the previous radial-control, dual-write and balanced-key-fields artifacts and the configured Modal profile. Seed 2026121901, movement scene generator seed 2026121606. H100, torch 2.8.0, transformers 4.57.1. Movement resumes existing per-assignment files. Use a fresh cache directory for independent runs.

```bash
export PYTHONPATH=.
for stage in movement prompts check
do
  .venv/bin/modal run experiments/visual_binding/duality/native_duality.py::$stage
done
.venv/bin/python -m experiments.visual_binding.duality.analyze_native_duality
.venv/bin/python -m experiments.visual_binding.duality.plot_native_duality
```

Raw activations live under output/binding_circuit/native-duality. Movement and grid NPZ files here contain matrices, coefficient traces, within-assignment spread and coordinates. JSON summaries record the estimates. Interventions contain logits, sizes, coefficients, labels and environments. In checks.npz site order follows the table and condition order is baseline, projection removal, matched remainder removal, full removal, projection-only restoration.
