# Does a scene-matched query suppress a particular distractor?

**The matched query's advantage replicated. Its selectivity depended on the layout.** When the distractor moved closer on the same ray, the circle gained over both alternatives. We found little additional disadvantage for the moving object relative to the fixed one. Moving a triangle between a row and column at the same radius gave a much larger selective effect.

## Held-out crossover

Each number is the query-by-receiver interaction in logits. Positive means the scene-matched query favored the first named role over the second. The last column is the sum of the first two. Intervals are paired scene bootstraps.

| Change of layout | Target over fixed | Fixed over moving | Target over moving |
|---|---:|---:|---:|
| Original diagonal to axial | 2.89 [2.64, 3.17] | 0.88 [0.62, 1.17] | 3.78 [3.34, 4.25] |
| Same ray, 168 to 84 px | 1.67 [1.45, 1.89] | 0.07 [−0.07, 0.22] | 1.74 [1.51, 1.97] |
| Same ray, triangle moves | 1.71 | 0.05 | 1.77 |
| Same ray, square moves | 1.63 | 0.09 | 1.72 |
| Same ray, 168 to 126 px | 1.35 | −0.01 | 1.34 |
| Same ray, 126 to 84 px | 1.27 | −0.02 | 1.25 |
| Same radius, row to column (follow-up) | 4.55 [3.92, 5.17] | 2.63 [1.96, 3.33] | 7.17 [5.95, 8.40] |

For the same-ray comparison the target also gained 1.78 [1.55, 2.02] over the mean absent color. The absent-minus-moving change was −0.04 [−0.18, 0.10]. The shape assignment difference in fixed-over-moving adaptation was −0.04 [−0.15, 0.06]. The near receiver alone showed a +0.22 fixed-over-moving shift, but a similar +0.15 was present on the far receiver. A near-only contrast would overstate the evidence for layout-specific suppression.

## Two components of the effect

![Contributions from image mass and conditional attention profile](mass.png)

At matched batch size, the 1.74 same-ray target-over-moving effect divides into 1.48 [1.27, 1.69] from image mass and 0.26 [0.20, 0.32] from the within-image profile. Changing mass alone from the far baseline gives 1.42 and changing profile alone gives 0.21, with a 0.11 interaction. The corresponding average contributions for the same-radius comparison are 2.35 and 4.82. Of its 2.63 fixed-over-moving effect, 2.43 [1.83, 3.07] comes from the profile. The relative importance of the two operations changes with the manipulation.

## Which paths matter on the same ray?

![Subset transfer and removal across visual regions and head sets](paths.png)

For the same-ray crossover, attention mass interactions at T, R and C were +0.188, −0.007 and −0.015 percentage points, respectively. The fixed-to-moving log attention mass ratio increased by 0.054 [0.034, 0.074], averaged over heads and layers. Thus attention did change relative to the fixed distractor even where the corresponding answer margin interaction remained uncertain. Attention redistribution and score changes measure different outcomes.

In target-over-moving logits, target patch scores alone recover 0.58 and removing them costs 0.89. For the moving object's scores these figures are 0.19 and 0.47. The moving-only advantage over a count-matched empty patch intervention was −0.03 [−0.12, 0.06]. Background scores alone recover 0.83 and removing them costs 1.12, but this region covers many more tokens. The selected 32 heads exceed the mean layer-matched random set by 0.29 [0.20, 0.37] in isolation and 0.29 [0.14, 0.49] on removal. They carry only part of the effect.

Exchanging the non-image weighted value contribution alone gives 1.11 [0.91, 1.31], and removing it costs 1.16 [0.96, 1.35]. The moving object's corresponding values are 0.06 and 0.07. The former result motivated the normalized mass/profile follow-up. It does not show that a text value vector independently encodes the distractor.

## Design

![One held-out group, showing the original diagonal far position, three positions on one ray and a role exchange](layouts.png)

The question always asks for the color of the circle. T is that fixed target. R is a second, fixed object. C is the moving object. We keep the colors assigned to these three roles fixed within group. We exchange the square and triangle shapes of R and C in a paired condition. The role exchange tests shape dependence. It does not exchange their colors. We balance all six colors independently at each role across groups.

The [earlier study](../2026-12-14-query-function/README.md) moved the third object between a diagonal offset of (±128, ±128) pixels and an axial offset of 84 px. Both distance and direction varied. We repeated that layout family with fresh images, averaging the two near axes. The primary comparison moves C from 168 to 84 px along a fixed ray, averaging the two shape assignments. A 126 px middle position gives separate pairwise comparisons. These use different donor pairs, not a dose sweep of one edit. The fixed reference is 112 px from the circle. The moving ray and reference axis are balanced across the four horizontal/vertical combinations. Direction signs follow that layout schedule. We do not estimate independent effects of every orientation.

We used 48 groups, with 12 for head screening and 36 for testing. The 384 rendered 448 px images are distinct from one another and from the previous 24 groups' three source layouts. Boundaries, pixel overlap and shared object-token support are checked. The initial scene generator allowed some objects to leave the image. That attempt was stopped before collecting data. The corrected generator draws target offsets within 28 px of center. No test row was excluded.

### Score contrasts

On each receiver, compute near-Q minus far-Q for a given answer margin. The interaction is this change on the near image minus the change on the far image. Positive values indicate an advantage of the layout-matched query. The target-over-moving interaction equals target-over-fixed plus fixed-over-moving. The latter measures an additional disadvantage of C relative to R. It is zero if both alternatives lose equally. This score identity does not partition causal mechanisms. We also compare with the mean of the three absent colors.

The experimental unit is a group. We resample 36 whole groups 10,000 times using seed 2026121404, preserving pairing across all layouts and interventions. Brackets give percentile 95% intervals, conditional on the frozen selection. Comparisons are exploratory with no adjustment for multiplicity. All logits are from six candidate color tokens. Every unedited question and both full query conditions selected the target on the held-out endpoint tests. The measured effects describe margins, not improved accuracy.

### Interventions

For each of L16–27 in Qwen2-VL-7B-Instruct, the last prompt token receives visual scores computed with a donor's pre-rotation query, the receiver's mRoPE and the receiver's visual keys. Text scores remain live. We use cached output of block 15 for the receiver prefix, then run the remaining blocks. The two endpoints and all regional edits share the same receiver batch. We intervene on both sides of each same-ray comparison.

- **Only** gives near scores to a subset and far scores elsewhere on visual edges. **Loss on removal** is the full near result minus the result after returning just that subset to far scores. Both renormalize the entire row. Nonlinearity and overlapping paths mean the effects need not sum to the full interaction.
- A region includes every merged token touched by its mask. Background means the complement of all three supports and covers many more tokens than an object. Empty controls randomly sample as many background tokens as C occupies. For descriptive attention statistics we instead weight by fractional coverage. Regional log odds average log mass differences across heads and layers.
- We ranked 336 layer/head pairs on the development groups by their **signed** target-minus-moving attention mass interaction with a fixed native text denominator contribution. The top 32 were frozen before the test intervention. Three seeded random sets matched counts within layers. These are group interventions. They do not individually establish a particular head's necessity.
- The value-path diagnostic combines near and far **post-softmax weighted contributions** on a subset before the output projection. It keeps V live. The hybrid weights need not sum to one. Non-image includes text, special tokens and the last token itself. A visual-score change alters those weights through the denominator even with the text logits fixed. These tests do not identify a specific V feature or decompose the weight matrices.

### Image mass versus spatial profile

The non-image value result motivated an additional test after viewing initial effects. At each head, decompose the final row's image probabilities into total image mass and a conditional spatial distribution. To change mass only, add the near-minus-far difference in visual log-sum-exp to every far visual score. To change profile only, shift the near visual scores to the far log-sum-exp. All non-image logits remain live. The shifts give the intended mass conditional on the current text scores at that layer. Later layers recompute normally. For each factor we average its marginal effect at both settings of the other factor. These two contributions sum to the joint margin change by construction. They need not be independent.

The follow-up also crossed row and column at the same 84 px radius, moving only the triangle. This comparison is exploratory. It also changes the triangle's relation to the fixed square and its image position. It does not isolate a pure angular variable. The original diagonal arm has a far radius of approximately 181 px, slightly greater than the axial 168 px far radius.

### Reproduction and numerical checks

[Native collection](https://modal.com/apps/cnwangyuhan/main/ap-WkFjnHIYIHZvFfFe1pfKtR) · [Score and value interventions](https://modal.com/apps/cnwangyuhan/main/ap-SA3s3GJ4lPw3tRGOHpg4iQ) · [Mass and profile follow-up](https://modal.com/apps/cnwangyuhan/main/ap-USnSIJ1TSdJNwpjKZCuWXt) · [Metrics](metrics.json) · [Driver](../../steering/competition_audit.py) · [Analysis](../../steering/analyze_competition_audit.py)

The model revision, seed, split, selected heads and hashes are in the metrics. Each native shard retains pre-rotation last Q, unexpanded K and V, rotation tables, object-word and final residuals after L15–27, and per-head scores and attention. BF16 arrays are stored via int16 bit views. The analysis reconstructs native visual scores from Q and K. Replay holds the donor and receiver geometry fixed within each batch. We checked six candidate logits against the unedited path and the original full visual Q swap in each held-out group's triangle-near primary test.

Native donors use batch 8. In the original comparison we used batch 33 for the two same-ray endpoint pairs and 3 otherwise. Across these tests, using a receiver's own cached donor Q versus a live self row changed a candidate logit by at most 1.50 (mean absolute difference 0.121). Native versus prefix replay self rows differed by at most 0.25. We repeated all primary endpoints in matched batches of 8, where own-Q versus live self agreed exactly. The same-ray interaction was unchanged. We did not repeat every individual path in a second batch size. The native and initial intervention jobs timed out fetching final logs after saving their outputs. All 48 native, 36 intervention and 36 follow-up shards were received. The reconstructed post-rotation scores passed the numerical checks. The stored live attention rows agreed exactly between the native and intervention runs on the two primary pairs.

Commands use the repository environment. The first three run on Modal. Raw output is in `output/binding_circuit/competition-audit/`. Collection and regional intervention skip existing group files. Use a clean output directory if changing the experiment. The last GPU command replaces the follow-up outputs.

```sh
.venv/bin/modal run -m experiments.visual_binding.steering.competition_audit::collect
.venv/bin/modal run -m experiments.visual_binding.steering.competition_audit::intervene
.venv/bin/modal run -m experiments.visual_binding.steering.competition_audit::mass
.venv/bin/python -m experiments.visual_binding.steering.analyze_competition_audit
.venv/bin/python -m pytest -q experiments/visual_binding/tests
```
