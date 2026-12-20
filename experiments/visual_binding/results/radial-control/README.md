# Can a third spatial command select distance or release the center?

## Independent single-write test

![Corner confusion matrices](corners.png)

Freeze the two previous L22-transpose axes as columns of V. Normalize each signed combination a = Vz / ||Vz||. Pull the new key-derived radial query back through the L22–27 raw-query Jacobian at the final prompt position after block 21. Average unit gradients over eight training receivers and normalize to obtain b. Add 80 (a + 0.75 b) / ||a + 0.75 b|| **once** to that position. Test inputs use no target masks, gradients, donors or downstream intervention. The center question remains unchanged. The signed coefficients are the only inputs specifying the requested corner.

| Command | Grid /192 | Plain /192 | Same quadrant /144 |
|---|---:|---:|---:|
| XY, norm 80 | 104 | 131 | 72 |
| XY plus radial, norm 80 | 184 | 189 | 70 |
| Residual radial orthogonalized against XY | 185 | 188 | 70 |
| Unnormalized sum | 185 | 189 | 69 |
| XY matched to unnormalized sum norm | 102 | 119 | 74 |
| L22 weights alone for radial, coefficient 0.4 | 171 | 178 | 70 |
| Negative radial coefficient | 5 | 4 | 8 |
| Three random Jacobian controls | 47, 36, 45 | 58, 55, 56 | 60, 53, 66 |

The 48 assignments (544–591) are shared across layouts. The plain version removes the grid. The angular version uses three smaller targets at 25, 45 and 65 degrees, radius 164 px. Baseline center hits were 48/48 in each. Six-color top-1 uses the stored candidate order. Strict wins for XY and XYZ on the grid were 103 and 183. All four commands succeeded on 4 versus 41 images with grid and 13 versus 45 without. Paired changes in hit rate in percentage points (5,000 scene bootstrap draws) were +41.7 [34.9, 48.4], +30.2 [24.0, 36.5] and −1.4 [−6.9, 4.2]. On grid XYZ all eight errors were center answers. Among the four corners alone the correct color ranked first 192/192 times, versus 180/192 for XY. The result establishes a useful fixed offset for this family of center questions. It does not establish arbitrary location control.

## Direction construction

![Radial geometry](geometry.png)

Use the previous four training assignments with distractors, 45 anchors each, to fit a ridge dual per KV group. Coordinates p are in patches. For t(p) = ||p||² / 36 the desired derivative is 2p / 36. For each group stack the two measured key derivatives per anchor as columns of X, with corresponding derivative targets y. Minimize ||Xᵀu − y||² + λ||u||² with λ the mean squared column norm. The solution is (XXᵀ + λI)⁻¹ Xy. Keys include rotary position and division by √128. Invert the last-prompt rotation and repeat over seven heads per group. Axial derivatives were observed at off-axis anchors as well.

For comparison, 24 additional assignments each move the same queried object over 21 positions. All 504 native prompts were answered correctly. The first 16 supply center and axial samples for within-scene key regression, outer-minus-center contrast at six patches, and symmetric native Q and L21 residual differences. We average the two opposite displacements minus twice the center over axes and radii 2, 4 and 6 patches, up to normalization. The remaining eight test the fields, including diagonal probes. Native differences include context changes. They do not isolate a pure quadratic mode.

For each query candidate remove U (UᵀMU)⁻¹ UᵀMu, where U contains the frozen XY axes and M is the blockwise mean channel Gram of the centered key operator from 512 balanced images in raw-query coordinates. This definition of independence is distribution specific. The radial candidate retains 95.5% of its metric energy. Pooled moving-object score correlations with squared radius are .945 for radial, .931 for position regression, .918 for outer contrast, .803 for native Q and .707 for the third native singular vector. Functional cosine of radial with native Q is only .223. Across 512 per-head norm-matched random directions projected off XY, median absolute correlation was .309 and maximum .854. The fitted score slope was 4.47 versus maximum absolute random slope .094. The summed response over heads is descriptive. It is not a single softmax or proof of a globally quadratic basis.

## Development, selection and ray tests

Groups 452–467 calibrate coefficients by hits then mean margin, one balanced corner per image and each of three distances on rays. Groups 468–499 compare all candidates. At fixed norm on corners, Jacobian XYZ gives 121/128 versus XY 71/128. This comparison informed the independent test above. Multi-query XYZ gives 119/128 before normalization and 114/128 after, versus baseline 91/128 and gain-tuned XY 127/128. Multi-query arms edit only the visual scores of the last prompt token in L16–27 relative to the baseline, keeping live text scores. Their strength units differ from residual writes.

![Ray sweep](ray.png)

A ray carries three objects at 60, 120 and 180 px from the center. Fixed XY plus γ times the third axis uses base norm 450 for multi-Q or 80 for single L21. The main ray scan uses the L22-transpose radial write for L21. Fifteen coefficients from −2.5 to 1 in increments of .25 are evaluated on each of 32 test scenes.

| Number of images admitting all three answers somewhere in 15 trials | Multi-Q | L21 |
|---|---:|---:|
| XY gains from .25 to 2.75 | 0 | 1 |
| XY gains matched to XYZ norms | 0 | 1 |
| Radial | 14 | 1 |
| Radial, fixed total norm | 6 | 1 |
| Native Q second difference | 10 | 3 |
| Native singular direction 3 | 2 | 1 |
| Random | 4 | 0 |
| Jacobian radial | n/a | 2 |

Only scenes 469, 472 and 473 traverse all four answers monotonically in multi-Q. The plot deliberately shows one success. XY and radial changed jointly over 75 commands reach all three in 21/32 and 4/32 scenes respectively for multi-Q and single write. This is a search upper bound. Freezing one γ per distance on the 15-step development sweep yields 46/96 and 42/96 hits, with all three correct on 3 and 1 scenes. A separate geometric rule fits mean linear and quadratic slopes A and B on training key fields and uses γ = −A/(2Br) for radius r in units of 168 px. It gives 38/96 and 24/96. The latter transfers query coefficients directly to residual space without correcting the downstream gain. No universal distance calibration emerged. See selection.json and summary.json for the other coefficient sweep and controls.

## Same image, four questions

On 24 new four-object grid images (520–543), use each shape question in turn. All 96 unedited answers are correct. Apply only the positive or negative third term with magnitude .75 times the method budget. Score statistics average over L22–27, heads and touched patches per object. Compare the change in the mean of the three peripheral scores minus the center. Separately compare each object's score change when named versus when the other three objects are named.

With positive Jacobian radial, the former rises by 1.655 [1.495, 1.818] scores. By queried position the means are 2.125, 1.621, 1.508 and 1.363. The named-object effect is −.474 [−.485, −.462]. Average visual mass changes by −1.52 percentage points. Reversing the sign gives −2.321 and +1.225 for the two score contrasts. The direct radial Q increment has +3.122 and zero by construction with fixed visual keys and prompt frame. These are standalone third-axis probes, distinct from the combined four-corner intervention. Evidence supports a spatial effect and prompt-dependent transport. It does not identify a unique binding or inhibition circuit.

## Reproduction

Qwen2-VL-7B-Instruct, revision eed13092ef92e448dd6875b2a00151bd3f7db0ac. H100, torch 2.8, transformers 4.57.1. Random seed 2026121801 plus offsets 1 and 11 for controls. Assignment generators reuse seeds 2026121604 and 2026121606. Inputs include dual-write motion summaries and writes, original address-space axes, balanced channel caches and query-function basis. Raw moving-object captures are in output/binding_circuit/radial-control. From the repository root with the existing project and Modal environment run

```bash
export PYTHONPATH=.
for stage in collect dev test prompts scan controls confirm
do
  .venv/bin/modal run experiments/visual_binding/duality/radial_control.py::$stage
done
.venv/bin/python -m experiments.visual_binding.duality.analyze_radial
.venv/bin/python -m experiments.visual_binding.duality.plot_radial
```

Each replay batch checks zero edits against its baseline. Ray zero-third-axis logits match the separate test and matched sweep. The three figures use the local plotting helpers. The saved plots illustrate pooled measurements. The subset of post hoc examples is not an estimate of population frequency.
