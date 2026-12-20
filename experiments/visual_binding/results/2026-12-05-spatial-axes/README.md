# Held-out composition of spatial query directions

This test follows the [clean query interchange experiments](../2026-12-04-readout-closure/README.md). It asks whether two linearly composed changes to visual attention queries can move a readout to a corner that was never a fitting or calibration target.

The [frozen-axis follow-up](GENERALIZATION.md) tests new scene groups, variable layouts, and norm-matched composition controls.
The [two-dimensional response scan](RESPONSE.md) measures image attention, color decisions, and complete native queries across the frozen plane.

## Design

Qwen2-VL-7B-Instruct at revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac` runs in BF16 on Modal L40S. A 448 × 448 image shows a lightly marked 3 × 3 grid. Four uniquely colored shapes occupy the center, one horizontal neighbor, one vertical neighbor, and their common corner. Layouts balance the four sign combinations. Colors, shapes, and backgrounds vary across scene groups.

The 24 fitting groups each contribute four cyclic assignments of the same objects to the same cells. Each image contributes native shape questions for the three noncorner targets. This balances the question's shape identity and answer color across cell assignments within a group. The five possible fitting targets are center and the four cardinal neighbors. A corner can be visible as a distractor. Its target query is never collected in the fitting or validation splits.

Queries are the pre-mRoPE final-prompt states of every head in decoder blocks 16–27. Each trial is a column vector formed by concatenating layers, heads, and channels. Fit the two columns of the linear map from `(x, y)` to Q by least squares on within-group centered coordinates and query vectors. Validation uses eight additional groups and only the two cardinal movements. The scale is selected from 0.5, 1, 2, and 4 by correct target rank, then the mean target-color margin in a tie. The corner outcomes are computed for 24 independent test groups.

Each test receiver starts with a normal center question. The horizontal, vertical, and corner tests add the relevant signed directional displacement to the receiver's native Q at the same scale. Q is converted back to BF16 before applying the receiver's mRoPE. The intervention recomputes only pairwise scores on visual attention edges. The image keys and values remain native. All three moves are measured on the same image.

Controls include exact self-replacement, a full-Q interchange from the same image's natural question at the target, the best rank-one approximation of the fitted axes, and a random rank-two span orthogonal to the learned span with matched displacement norms and angles. Both the native shape questions and explicit grid-cell questions are scored. The axes are always fitted from shape questions. Target rank is measured among six candidate color tokens. Attention summaries report the mean weighted mass at the rendered object masks across all edited heads and layers.

## Results

Only the five noncorner cells occur as fitted targets. In validation, scales 2 and 4 both reach 13/16 cardinal targets, with scale 2 giving the higher mean target margin (+2.76 versus +2.45). Scale 2 is the reference for the test counts.

| Receiver task and intervention | Horizontal | Vertical | Held-out corner | All three in one scene |
| --- | ---: | ---: | ---: | ---: |
| Shape question, native center Q | 0/24 | 0/24 | 0/24 | 0/24 |
| Shape question, fitted two axes | 18/24 | 21/24 | 24/24 | 17/24 |
| Shape question, directly interchange the full target Q | 24/24 | 24/24 | 24/24 | 24/24 |
| Shape question, norm-matched random span | 0/24 | 0/24 | 0/24 | 0/24 |
| Shape question, truncated rank-one fit | 0/24 | 12/24 | 12/24 | 0/24 |
| Grid-cell question, fitted two axes | 18/24 | 20/24 | 23/24 | 14/24 |

Native shape questions are correct on all 96 target questions. The one-axis shape interventions have four horizontal and three vertical errors that read the corner, along with two horizontal interventions that keep reading the center. The full learned corner edit increases mean attention on the corner object from 0.5% to 19.5%, and the corner color margin against the strongest other present color changes from −10.03 to +6.81. At scale 1, learned-axis corner accuracy is already 20/24 but cardinal moves are weaker. At scale 4, corner accuracy stays at 24/24 and cardinal accuracy drops.

The grid-cell center baseline is correct in 22/24 scenes. Its horizontal, vertical, and corner native questions are correct in 11/24, 24/24, and 16/24. Among the 22 scenes with a correct center baseline, the learned corner edit succeeds on 21. This prompt condition tests transfer of the shape-fitted edit to a different receiver and has weaker native grounding. The direct grid-cell target Q is a limited reference in that condition.

Projecting native shape-question Q onto the fitted axes and rounding to the nearest grid cell identifies both coordinates of the held-out corner in 10/24 scenes. The directional intervention is stronger than this absolute-coordinate decoder. The fit identifies an effective two-dimensional steering family in the tested layout. It does not establish that the entire natural position representation is two-dimensional, that the learned span is necessary, or that its coordinates are absolute. The rank-one comparison truncates the fit and does not match each displacement norm.

The self-query interchange matches candidate logits exactly in every completed test scene. The initial shakedown identified an extra rounding difference if Q was kept in FP32 through mRoPE and a batching offset from unequal prompt token lengths. The completed run casts Q before the receiver's mRoPE and uses equal-length numeric row and column prompts for the grid-cell condition.

[Completed Modal run](https://modal.com/apps/cnwangyuhan/main/ap-Dp9BogzuiZct3FrrRNY0PO)

## Reproduction

```bash
PYTHONPATH=. modal run experiments/visual_binding/steering/spatial_axes.py
```

The driver uses seed `20261205` and writes raw logits, per-object attention masses, and coordinate projections to `output/binding_circuit/spatial-axes.json.gz`. The two fitted vectors and their intercept are written to `output/binding_circuit/spatial-axes-fit.npz`.
