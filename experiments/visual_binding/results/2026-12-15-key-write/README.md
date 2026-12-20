# Can a visual key difference redirect the answer?

A direction computed from the destination and source visual keys, pulled back to the final prompt token after L21, redirected all 72 queries in each of two scene sets. Its cosine with the native L21 state difference was about .52. The analogous local gradient at the L15 referring word had cosine .06 and no fixed-scale hits. The results distinguish a late control direction from a model of how that direction was written.

## Task and data split

Qwen2-VL-7B-Instruct reads the color of the center shape. Each test asks whether a single edit makes the model report the color of the horizontal, vertical or diagonal neighbor instead. The four grid objects have distinct shapes and colors. The experimenter supplies the source and desired destination masks. Grid quadrants are balanced. The score is top-1 among six single-token colors, with candidate order breaking exact ties. Margins are destination minus center logits.

Seed 20261215, groups 0–3 for fixed norms, 4–27 for the initial comparison and 28–51 for a follow-up designed after the early results. Each evaluation set has 24 scenes with three destinations per scene. All 52 layouts including object assignments and backgrounds were distinct. Native four-question predictions were correct on 96/96 in each evaluation set. The unedited receiver selected the center throughout. This is same-distribution replication.

## A, B and C

Use pre-rotation Q coordinates. Effective visual keys include the key rotation, inverse query rotation and attention scaling. Average keys equally over each binary object footprint. The contrast is the target mean minus the center mean. It is the score gradient of the difference in mean log probabilities over the two footprints. It cancels a shared key offset exactly.

- **A** clamps the final token's visual Q to the original center Q plus the proposed edit at each of L16–27. Text scores stay live. A pre-output-projection hook adds the change in weighted V to the native attention output. This tests a repeated clamp, not a single residual write.
- **B** adds one vector to the final prompt token after L21. Compute the vector by multiplying the stacked L22–27 query Jacobian transpose by the contrast, including downstream computation and normalization. The separate local test uses only the L22 input-normalization and Q-projection Jacobian across 28 heads.
- **C** does the same at the last token of the referring shape after L15, using the L16–27 final-token Q Jacobian. Backpropagation includes all available downstream paths. No answer logits enter the objective. The derivative is local to the center prompt. It does not isolate a specific relay.

All three directions use the receiver's actual visual keys. Fixed norms use only the average native contrast length on the four development scenes (A 136.04, B 55.48, C 41.99). The target prompt is unnecessary for this test-time construction. Norm matching, KL matching, native projection and removal use reference activations and are diagnostic.

## Initial comparison

Destination hits out of 72. Rows through the random control use per-trial native norms. The KL column instead matches the native mean forward attention KL across layers and heads, evaluated on frozen center scores with text fixed. Actual downstream live attention may differ.

| Direction | A | A matched KL | B | C |
|---|---:|---:|---:|---:|
| Target mean key | 0 | 0 | 0 | 0 |
| Target minus source | 61 | 62 | 72 | 0 |
| Target minus full-attention-weighted visual key sum | 0 | 0 | 0 | 0 |
| Damped Fisher inverse applied to preceding gradient | 0 | 0 | 0 | 0 |
| Frozen coordinate direction | 58 | 58 | — | — |
| Random | 0 | 1 | 0 | 0 |
| Target minus source at fixed norm | 58 | — | 72 | 0 |
| Native state difference | 72 | — | 72 | 72 |
| Same-word shape swap difference | 62 | — | 70 | 59 |

The gradient includes the visual/text allocation term. The preconditioner uses each head's full softmax Fisher for visual-only score edits with a common ridge of 0.1 times the scene's mean per-coordinate curvature. These choices do not test every possible conditioned gradient or damping. At matched native norm the average frozen KL was 1.10 for contrast, 79.31 for gradient and 53.00 for natural gradient (native 2.28). The gradient controls also failed under matched KL. At fixed norm A did not beat the coordinate baseline (58 vs 59 hits, margin difference −1.68 [−2.21, −1.16]). The gradient-based L22 transpose and ridge fits yielded 37 and 0 hits at native norms.

## Native differences and individual block writes

On the same image change the queried shape from center to destination and subtract the center state from the destination state. For residual outputs also subtract the preceding layer difference to measure the **increment added by that block**. For the same-word control keep the question and colors fixed and exchange the two shapes on the image. This removes the lexical change but modifies visual content. It cannot independently isolate position.

| Cosine with target-minus-source direction | Same image | Same word | Block increment | Same-word increment |
|---|---:|---:|---:|---:|
| A · Q | .570 | .508 | — | — |
| B · L21 last | .523 | .465 | .220 | .191 |
| C · L15 referring | .065 | .134 | −.054 | −.056 |

Cosines use the unscaled constructed directions. Natural raw difference norms averaged 136.43, 55.48 and 43.11. The raw target-minus-source norms were 19.18, 1.52 and 2.66, respectively. The latter two use a unit-length upstream query direction. Scaling is substantive.

## Independent follow-up

| Intervention | A | B | C |
|---|---:|---:|---:|
| Zero / native difference | 0 / 72 | 0 / 72 | 0 / 72 |
| Half / fixed / double scale | 0 / 62 / 72 | 14 / 72 / 72 | 1 / 0 / 0 |
| Wrong destination, scored on intended target | 1 | 0 | 0 |
| Wrong destination, scored on supplied target | 62 | 72 | 0 |
| Reverse contrast | 0 | 0 | 0 |
| Native projection only | 2 | 19 | 0 |
| Native difference minus projection | 42 | 17 | 72 |
| Native difference minus matched random direction | 72 | 72 | 72 |
| Remove only projected block increment | — | 72 | 72 |

For each trial, project the native difference onto its own unit contrast direction. The control subtracts a random vector orthogonal to that direction, matched to the projection norm. Removal tests a native-difference transplant into a center receiver. It does not directly ablate an unmodified destination-prompt run.

At L21 mean cosine was .518 [.511, .526] vs .240 for a cyclic wrong target, and .222 for the L21 increment. The projection accounted for 27.0% of native squared change. Removing it cost 10.07 [9.04, 11.06] margin logits versus matched removal. Removing only the L21 increment's projection reduced margin from 7.97 to 7.41. At L15 the cosine was .062 [.055, .068] and −.058 for the increment. Removal improved the margin by .50 relative to random. Fixed-scale L15 contrast improved the baseline margin by 4.62 but remained negative at −4.69. At B the fixed-scale L22-only transpose also gave 72 hits, versus 5 for ridge inversion. The local ridge is 0.1 times the mean diagonal of the Jacobian Gram matrix.

Therefore the successful fixed-scale edit amplifies a real component. The unamplified projection alone does not recover most answers. The observed direction could reflect shared spatial geometry. These results do not establish that the model explicitly subtracts keys, inverts a metric, or forms its selection at L21.

## Checks and reproduction

The suffix used for gradients reproduced the original Q stack within 0.41% relative L2. BF16 and batch changes matter. Maximum absolute zero-edit versus original candidate-logit discrepancies were 1.50 for A, 0.125 for B and 0.25 for C across runs. Zero edits preserved every center choice. A applies a float correction to BF16 output. Initial fixed A contrast had two tied maxima, follow-up fixed A had one, and A removal had three. Fixed B/C contrasts had none. [Metrics](metrics.json) include all tie counts, splits and 10,000 whole-scene bootstrap intervals in mean, lower, upper order. No trials were filtered. [Raw rows](rows.json.gz) retain rendered-scene specifications, logits, alignment statistics, fixed budgets, environment and driver hashes.

Run from the repository root with the pinned model volume and existing frozen spatial fit. The first two commands use an L40S. The final command summarizes locally.

```sh
.venv/bin/modal run -m experiments.visual_binding.circuits.key_write
.venv/bin/modal run -m experiments.visual_binding.circuits.key_write_confirm::verify_all
.venv/bin/python -m experiments.visual_binding.circuits.analyze_key_write
```

[Initial experiment](../../circuits/key_write.py) · [Follow-up](../../circuits/key_write_confirm.py) · [Analysis](../../circuits/analyze_key_write.py) · [Gradient and rotation tests](../../tests/test_key_write.py)
