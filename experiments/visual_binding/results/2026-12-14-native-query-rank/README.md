# How many native query directions recover a change in visual readout?

Four directions retain 73.1% of held-out squared change and remove 80.7% of the start-to-end margin error. Sixteen directions remove 94.3%. The original spatial plane restores behavior better than the first two singular directions despite capturing less natural change. A single global plane misses strong location dependence on this grid.

![Increment spectra, cross-fitted recovery and causal errors](rank.png)

Panel A shows the full-sample spectrum on a logarithmic scale. Panels B and C use held-out measurements. Shading shows paired group bootstrap intervals. The dashed line is the original two-axis projection of the measured change.

## Recovery using the measured increment

The energy column covers all 384 mover-query increments. Behavioral columns cover 64 receiver trials. The switch column counts the 23 reference switches retained. Extra counts destination choices absent at the full endpoint. Agreement compares six-color argmax with that endpoint. See below for the separate coordinate prediction test.

| Rank or condition | Energy | Error reduction | Margin MAE | Attention TV | Switch /23 | Extra | Agree /64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start | 0% | 0.0% | 2.874 | 0.0393 | 0 | 0 | 41 |
| Frozen spatial plane | 36.3% | 70.7% | 0.843 | 0.0178 | 15 | 0 | 56 |
| 1 | 25.4% | 22.2% | 2.237 | 0.0293 | 1 | 1 | 41 |
| 2 | 45.7% | 45.0% | 1.581 | 0.0223 | 6 | 0 | 47 |
| 3 | 61.8% | 78.7% | 0.612 | 0.0147 | 16 | 3 | 54 |
| 4 | 73.1% | 80.7% | 0.556 | 0.0140 | 19 | 3 | 57 |
| 6 | 78.9% | 85.0% | 0.431 | 0.0114 | 19 | 0 | 60 |
| 8 | 82.6% | 89.2% | 0.312 | 0.0093 | 21 | 2 | 60 |
| 16 | 88.1% | 94.3% | 0.164 | 0.0063 | 20 | 0 | 61 |
| 32 | 90.9% | 94.7% | 0.153 | 0.0042 | 21 | 0 | 62 |
| 64 | 92.9% | 95.9% | 0.117 | 0.0032 | 22 | 0 | 63 |
| 128 | 94.3% | 96.2% | 0.108 | 0.0025 | 22 | 0 | 63 |
| 192 | 94.8% | 96.5% | 0.101 | 0.0022 | 22 | 0 | 63 |
| Full endpoint | 100% | 100.0% | 0.000 | 0.0000 | 23 | 0 | 64 |

At rank 2 the spatial plane reduced mean absolute error by 0.738 logits [0.486, 1.020] relative to SVD. SVD improved sharply between ranks 2 and 3. Rank 4 had 99.1% of the mean native margin gain, yet it missed four native switches and introduced three extra destination choices. Average gain can obscure trial-level errors. Even the rank-192 matched random control recovered only one switch, with MAE 2.694. The maximum post-rounding norm mismatch was 1.63%.

Full endpoints switched 23/64 times in each new batch versus 22/64 in the earlier archive. For the common self, start and endpoint rows, maximum absolute candidate-logit differences versus the archive were 1.25 for rank replay and 0.438 for coordinate replay. Each comparison uses only its own batch. All self and duplicate endpoint checks passed. Small high-rank differences should be read in light of BF16 and batch sensitivity.

## Recovery using only position to predict the edit

Here the same donor start is available, but the predicted increment uses only the start and end coordinates and training fits. The native endpoint is for evaluation. The second run uses its own start MAE of 2.825 logits.

| Coordinate features | Margin MAE | Switch /23 | Extra | Agree /64 |
|---|---:|---:|---:|---:|
| Linear | 1.308 | 12 | 2 | 51 |
| Linear and separate squares | 1.108 | 16 | 4 | 53 |
| Full quadratic | 1.101 | 16 | 4 | 53 |
| Grid lookup | 1.044 | 16 | 5 | 52 |
| Separate squares, matched norm | 1.246 | 13 | 2 | 52 |
| Full quadratic, matched norm | 1.239 | 12 | 2 | 51 |
| Grid lookup, matched norm | 1.169 | 12 | 2 | 51 |

Adding separate squares reduced error by 0.199 logits [0.072, 0.328]. Matching the linear edit norm reduced this advantage to 0.062 [−0.037, 0.156]. There is little evidence that the additional interaction term helps. The norm comparison leaves room for position-dependent amplitude to explain part of the gain. Neither replay establishes an intrinsic dimension, a minimum sufficient rank, or control on unseen coordinates.

## Data and estimation

We reanalyzed [the December 6 archive](../2026-12-06-native-query-translation/README.md) at its pinned Qwen2-VL-7B-Instruct revision. No new donor Q was collected. At each of nine positions on a marked 3 × 3 grid we have the final prompt token's pre-mRoPE Q, stacked over L16–27 and 28 heads into a 43,008-dimensional column. Six rightward and six downward steps per layout and group give 384 differences of 84 pixels each. Two layouts share 16 groups. We also examined questions about a stationary distractor and the moving-minus-stationary prompt contrast on identical images.

For the descriptive spectrum, stack signed increments as columns and take an uncentered SVD. Subtracting the mean increment would remove part of the motion signal. There are at most eight independent contrasts per nine-position grid, so the pooled rank cannot exceed 256. The first 2, 4 and 8 components account for 46.7%, 74.6% and 84.7% of squared change in sample. The first ranks to reach 50%, 80%, 90% and 95% are 3, 6, 15 and 38.

Four folds each hold out four consecutive groups and both of their layouts, retaining all four distractor rotations in each fold. A training fold has at most 192 independent contrasts. For the held-out incremental query $d$ the projection is $U_k U_k^\top d$. These measurements need the observed endpoint, so they test compression. The coordinate-only fits below do not receive the held-out endpoint when predicting the edit. Uncertainty uses 10,000 paired group bootstrap draws (seed 2026121402), conditional on fitted folds. These draws do not refit the bases. Ranks are a descriptive sweep.

## Local geometry on the observed grid

At each of the four cell centers we take the two derivatives of the cell's bilinear interpolant, averaging opposite parallel edges, and orthonormalize them. The singular values of the cross-product of two such bases give the cosines of their principal angles. Across adjacent cells the two mean angles were 16.8° and 80.6°. Shared edges can affect similarity. Using independent group halves to form two mean grids gave 9.9° and 12.1° for the same cell across halves, versus 13.1° and 80.9° for adjacent cells across halves. One direction changes substantially with location.

Along each row or column, measure the turn between the first and second displacement. For the center row and column only, we also project the second difference onto the normal complement of the two central secants and divide its norm by the sum of the two step lengths. This dimensionless bending statistic vanishes on affine grids. Mean turns were 91.9° horizontally and 82.6° vertically, with normalized center bends 0.748 and 0.640. The stationary prompt also exhibited turns of 92.8° and 86.4°, despite only 41.0% of the mover's RMS change. Angle alone does not identify a target-specific mechanism. Three samples per axis do not resolve differential curvature or distinguish smooth curvature from discrete grid, token or rendering effects.

### Can location predict these increments on new groups?

Fit the differences of coordinate features by least squares to training-group Q increments, pooling layouts. The score is one minus pooled held-out squared error divided by pooled squared change. The grid model uses nine indicators, giving at most eight independent differences.

| Prompt contrast | Linear x,y | Add x²,y² | Also add xy | Grid lookup |
|---|---:|---:|---:|---:|
| Moving object | 34.6% | 61.6% | 61.9% | 63.2% |
| Stationary object | 11.1% | 20.2% | 21.6% | 23.2% |
| Moving minus stationary | 33.6% | 59.0% | 59.6% | 61.0% |

The quadratic gain over the linear model is 27.4 percentage points [24.0, 30.4] for mover questions. On three levels, a constant, linear term and square can express **any** one-axis lookup. The small gain from interactions supports approximate separability on the grid, without identifying a quadratic law between sampled locations.

## Intervention design

We rebuilt the original 64 two-object receivers (one horizontal and one vertical edge per group and layout). The donor and receiver palettes are disjoint. Each receiver asks for the origin object's color. We replace the query used for visual edges with the donor start query plus an edit, retaining live keys, values and text scores. We compare with the full donor end on that receiver, including trials where the full endpoint does not change the answer. Each new GPU run checks exact self-replacement and a repeated full endpoint within the same batch.

The [rank replay](https://modal.com/apps/cnwangyuhan/main/ap-dAxNvAtFDifETRlHtBC6MB) uses a batch of 28 including the frozen spatial projection and the layout-specific mean training edge. The random control rotates the fitted basis by a seeded signed permutation of channels per fold, projects the same held-out change and matches its norm to the fitted projection at each rank before BF16 rounding. The [coordinate replay](https://modal.com/apps/cnwangyuhan/main/ap-NEUVHU4bdiQ9YyJgwrMLOI) uses a separate batch of 11 and includes versions matched to the linear prediction's norm. This second comparison was added after inspecting the coordinate fits. Endpoints are measured within each run because batch shape can change BF16 results.

Margin is destination minus origin logit. Error reduction is one minus the mean absolute error to the full endpoint divided by the corresponding start error. Attention total variation uses the mean across heads and layers, with 256 image patches and one non-image bin. Native switches require the start to select the origin and the end to select the destination. Extra destination choices are counted separately.

## Reproduction

Keep the archived manifest, axes, original transfer and 32 NPZ shards in `output/binding_circuit/native-query-translation/`. From the repository root these commands replace local working files in `output/binding_circuit/native-query-rank/`. Both Modal jobs use a read-only weight cache. The last command writes [metrics](metrics.json) and the plot locally. See the [fitting and replay code](../../spectral/native_query_rank.py) and [analysis](../../spectral/analyze_native_query_rank.py).

```sh
.venv/bin/python -m experiments.visual_binding.spectral.native_query_rank
.venv/bin/modal run -m experiments.visual_binding.spectral.native_query_rank
.venv/bin/modal run -m experiments.visual_binding.spectral.native_query_rank::coordinates
.venv/bin/python -m experiments.visual_binding.spectral.analyze_native_query_rank
.venv/bin/python -m pytest -q experiments/visual_binding/tests
```
