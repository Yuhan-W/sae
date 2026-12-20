# What spatial fields do query directions induce?

![Mean signed fields](mean.png)

The horizontal direction favors a band right of center and the vertical direction favors the lower part of the grid. Both vary along the other axis as well. SVD 3 resembles the horizontal direction (map correlation .95). Its squared projection onto the original two-axis plane is .752, so this mode substantially overlaps the earlier fit. The two fits used different estimators.

SVD 5 and 6 produce opposing center and surround patterns (map correlation −.74). Correlations with squared distance from the image center are .69 and −.57. Only 1.3% and 3.8% of their squared Q norms lie in the original plane. The signs of singular vectors are arbitrary. None of these score maps alone establishes a causal focusing or suppression function.

## Check the averaging

- [Unoccupied patches](background.png) retain correlations of .96–.99 with the full maps. Each patch uses at least 40 scenes without any object pixels there. Surrounding objects can still affect its keys.
- [One head per direction](heads.png) uses the largest sum of squared centered responses on groups 0–11. The maps use groups 12–47. These heads illustrate strong responses and need not be typical. The earlier 32 screened heads averaged together correlate .96–1.00 with the full averages.
- [One scene](example.png) uses the same selected heads on the first evaluation scene, group 12, diagonal layout. Contours mark 10% patch coverage. Each sheet shares a symmetric scale across all eight panels. Limits differ across sheets.

## Method

For each of 288 renders in 36 evaluation groups, use the cached visual keys at the last prompt query in L16–27 of Qwen2-VL-7B. Retain the signs of the archived SVD vectors. Normalize each direction over the entire 43,008-dimensional concatenation. Keep the original horizontal and vertical columns without orthogonalization. For each head, rotate its slice at the last token, dot with each rotated patch key, divide by the square root of 128 and subtract the mean over 256 patches. Positions increase rightward and downward. Average the signed fields equally across heads and layouts. This describes relative pre-softmax scores. Heads have separate softmax operations, and a signed average can hide disagreement. It is not an attention probability or behavioral effect.

Run `.venv/bin/python -m experiments.visual_binding.key_fields.query_fields` with the local [competition audit](../2026-12-14-competition-audit/README.md) archives, [frozen axes and SVD basis](../2026-12-14-query-basis/README.md), and the local data-visualization skill for rendering. The script verifies hashes and native score reconstruction. An independent evaluation using the RQ1 averaged keys reproduced the mean fields to within 4e-13 absolute error.

[Source norms and direction cosines](source.json) · [Spatial statistics](metrics.json) · [Map arrays](fields.npz) · [Code](../../key_fields/query_fields.py)

Arrays follow the label order in source.json. Flattened patch index is 16 times row plus column. The head axis in head_means uses 28 times the layer offset from L16 plus the zero-based head number. Metrics r2 refers to correlation with squared radius. Per-group similarities use the pooled map including that group.
