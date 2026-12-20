# Can two directions address different scenes?

We test three claims separately. Does a local two-coordinate map describe the score field? Can it predict answer changes? Can a fixed pair of queries extract the same displacement from different objects?

## Reading the maps

![Address atlas](atlas.png)

Images 44 and 45 revisit prior observations. Group 16 illustrates a change from failure to success somewhere on the scan for the purple star. The dot shows a particular command, which can still fail. The answer map displays candidate colors on a discrete grid. An off-grid command can disagree with its nearest displayed cell. Image coordinates and command coordinates increase downwards. Labels on images are offset for visibility.

For each head and patch the address is a column with two score derivatives. Frozen Q uses the exact two pre-rotary query edits with the matching rotary transforms and attention scale. Local L21 uses central differences at ±0.25 in the fixed residual plane with scale 48. It subtracts the log partition of text and other nonvisual tokens from each visual logit. Removing the spatial mean for display cancels that offset. Gray edges connect physical neighbors. Each object label uses pixel coverage weights. The displayed fields average 336 frozen or 168 downstream local heads with different score scales. They do not describe a single softmax. Relative centered score error of the local approximation on axial probes was 24.7% at step 1 and 27.6% at 1.75, pooling squared errors across 192 scenes, heads and patches. These checks do not test oblique commands.

![Two previously inspected heads](heads.png)

At 75 degrees the log blue/green attention mass ratio changes from −7.35 to −2.54 in H3 and from −1.95 to +2.97 in H19. Their centered two-axis map cosines are 0.992 for frozen Q and 0.993 for the local write. This example suggests a large role for the initial preference. It does not establish which head controls the answer. Masks count any patch containing object pixels. Case heatmaps use the archived exact angles. The new area maps use the original scenes. Using rounded pixel displacements for the three extra endpoint probes and a different batch changed logits by at most 0.125 with no winner changes across six comparisons.

## How stable is the pairing?

![Pairing and norm sweep](pairing.png)

Each of 96 scenes holds identity, background and three corner objects fixed while the queried object moves by ±28 pixels on each axis. The 16 anchors span offsets −84, −28, 28 and 84 on each axis, with six independently sampled sets of attributes and distractors. Per KV group, the columns of J (128 by 2) are positive minus negative coverage-weighted post-rotary object keys divided by twice the square root of 128, in units of one patch. This tracks the moving support and includes context and rotary effects. It is a finite secant, not an infinitesimal tangent.

The first 48 scenes train a ridge dual per group against the corresponding identity columns. The penalty is the mean squared row norm of the stacked design. We invert the last-token rotation and replicate each dual across seven query heads. Mean movement uses the average columns of J with the same conversion. Neither uses native Q, answers or gradients for direction fitting. The comparison uses a Euclidean metric in the model coordinates. The ridge solution is one regularized dual among many.

On the remaining 48 scenes we measure squared Frobenius norm of the mean divided by mean squared Frobenius norm. K movement retains 29.3%. For the two-by-two query pairing averaged over heads this is 81.7% native, 83.5% mean movement, 96.4% ridge dual and 45.2% for one norm-matched random pair. Keeping heads separate gives 76.8% native and 94.9% dual. Projection changes dimension and metric. This ratio alone cannot establish functional use. Native diagonal responses are positive in 46 and 48 scenes and dominate the absolute off-axis response in 45 and 46. Both dual counts are 48 on both axes.

Checkerboard holdout gives 95.9% dual stability with both signs correct throughout. A left-half fit predicts only 24/48 horizontal signs correctly on the right. All four far-column anchor means are negative. A right-half fit mirrors this reversal. These exploratory refits use different training sets. Generalization depends on the spatial support.

### Multi-query causal replay

We freeze baseline visual logits and add the projected score change in L16–27 with live nonvisual logits, using the previous replay implementation. Evaluate the three physical commands per scene with six candidate colors. No test-time target mask enters a query. Grid images have larger objects and grid lines. Angular images use 25, 45 and 65 degrees within one quadrant. Attributes are new assignments in the same vocabulary.

| Direction | Grid 150 | Grid 300 | Angle 150 | Angle 300 |
|---|---:|---:|---:|---:|
| Native | 125 | 116 | 70 | 68 |
| Mean movement | 8 | 116 | 15 | 68 |
| Ridge dual | 0 | 66 | 4 | 57 |
| Prior K contrast | 60 | 120 | 46 | 61 |
| Random | 0 | 0 | 0 | 0 |

Each column has 144 commands on groups 108–155. After inspecting a separate sweep on groups 156–179 we fixed 150 for native and 450 for K-derived and random directions on groups 180–227. Native gives 118/144 grid and 70/144 angular. Dual gives 121/144 and 81/144, including 43/48 grid diagonals vs native 48/48. Mean movement gives 115/144 and 54/144. Random gives zero on both. Paired 95% percentile bootstrap intervals for dual minus native over 48 groups are −6.3 to +9.7 and approximately 0 to +15.3 percentage points. These data do not establish superiority or equal efficiency. This test edits multiple queries. The L21 experiment uses the earlier frozen write.

## Can geometry predict behavior?

The first 12 assignments in each of five existing layouts fit a linear ridge readout on within-scene centered object logits. The last 12 test assignment transfer. A second test uses 12 new groups across six layouts with no tuning on those groups. This is an exploratory held-out analysis. The earlier scans and aggregate failures were already known.

We score the 15 by 15 command grid with each coordinate from −1.75 to 1.75. The budget is a box. We maximize each predicted target margin over this finite grid. All six color logits determine actual success, including colors absent from the image. Predictions compare only present objects. AUC ranks noncentral targets by their maximum predicted margin against strictly positive observed margin anywhere on the scan. A selected command succeeds only if its measured margin is positive. Ties use the first maximum in row-major order. Accuracy compares predicted and measured winner excluding the five commands needed for the local derivative and baseline. The other metrics include the full grid. Prediction requires probe forwards on the test image and uses known masks. This is not blind inference from pixels alone.

| Predictor | Assignment accuracy | New layouts accuracy | New layouts AUC | Successful selected commands / 228 |
|---|---:|---:|---:|---:|
| Physical positions | 48.1% | 42.4% | .775 | 21 |
| Physical + baseline | 68.7% | 68.6% | .655 | 18 |
| Mean local address | 47.7% | 42.2% | .865 | 22 |
| Mean address + baseline | 68.3% | 66.8% | .713 | 15 |
| Pooled mass | 63.7% | 60.7% | .924 | 35 |
| Per-head mass | 70.9% | 72.6% | .867 | 108 |
| Shared baseline | 73.3% | 71.1% | .907 | 75 |
| Shared response | 73.2% | 69.9% | .859 | 64 |

Physical and mean address use direct dot products. Strict separability without a baseline corresponds to exposed vertices for unrestricted directions. Here directions are sampled and ties possible. Adding baseline fits two coefficients using the mean object score relative to the nonvisual partition. Mass models apply softmax to all 256 predicted token logits plus a single zero for the nonvisual partition. They sum over touched patches, then use one mean or 168 features. The last two models average either intercepts or slopes across heads before softmax and refit the same readout. All fits use a penalty equal to 0.01 times the average Gram diagonal. The models approximate routing and omit values and downstream computation. Shared variants are predictive comparisons, not causal ablations.

The best per-head command finds 79 of 133 reachable targets in assignment transfer and 108 of 177 on new layouts. See prediction.json for median angular and minimum norm errors conditional on both models finding positive margins. These conditional metrics exclude many misses and can depend on ties.

Holding a target at 96 px and shifting both flanks to 70, 96, 120 and 140 px gives 11, 9, 6 and 6 reachable targets out of 12. Swapping two identities at 120 gives 5. Surrounding the target on four sides gives 2. The last condition also adds an object. This scan does not prove impossibility outside the sampled box.

## Reproduction

Run from the repository root using the project environment and configured Modal account. The exact revision is stored in grid.json. Inputs include the prior angular fit and exact-angle attention, field-experiment axes, contrast and scans, and balanced-key-fields/channels0.npz for the prompt rotation. Movement seed is 2026121605, extra layouts add one, and the prior scene generator uses 2026121604. GPU runs used H100, Torch 2.8.0 and Transformers 4.57.1.

```bash
export PYTHONPATH=.
for stage in move trace test strength confirm
do
  .venv/bin/modal run experiments/visual_binding/addressing/address_space.py::$stage
done
.venv/bin/modal run experiments/visual_binding/addressing/address_space.py::trace --extend
.venv/bin/python -m experiments.visual_binding.addressing.analyze_address
.venv/bin/python -m experiments.visual_binding.addressing.plot_address
```

The plot script uses the local data-visualization Matplotlib helpers. Full traces live under output/binding_circuit/address-space, outside version control. The 13 common axial and zero probes matched all scanned logits exactly on the 192 evaluation scenes and the two selected cases. The existing 27,000 grid measurements are reused. The new layouts add 16,200 commands and the two cases add 450. Movement summaries, fitted axes, per-condition logits, audit results, predictor coefficients and individual decisions are stored here.
