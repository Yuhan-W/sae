# RQ2 · Which spatial score changes do low-rank queries recover?

Rank 8 recovers 74.0% of the within-image Fisher change for row versus column, compared with 45.4% for the frozen spatial plane. Both recover much less for a competitor moving along one ray. The strongest evidence for additional spatial structure in the angular contrast comes from separate squared coordinates. A strict division between a linear plane and exclusively higher-order residual directions is unsupported.

## Recovering the native score change

Percentage reduction in squared profile error relative to applying no edit, pooled over 336 query heads and both directions. The native edit scores 100% by definition. The constant component is excluded here.

| Query change | Radial uniform | Angular uniform | Radial Fisher | Angular Fisher | Square radial Fisher |
|---|---:|---:|---:|---:|---:|
| Frozen plane | 14.8 | 54.5 | 6.8 | 45.4 | 4.3 |
| SVD 2 | 17.2 | 41.9 | 10.9 | 42.9 | 6.9 |
| SVD 4 | 19.0 | 67.3 | 12.3 | 65.4 | 15.9 |
| SVD 8 | 33.6 | 73.5 | 25.4 | 74.0 | 23.0 |
| Native minus plane | 89.9 | 44.0 | 90.8 | 41.6 | 91.2 |

The rank-8 advantage over the plane was 18.6 points [15.4, 22.2] radially and 28.7 [23.2, 34.2] angularly. Rank 8 had smaller Fisher error in 35 of 36 groups for each triangle contrast. A norm-matched random rank-8 control scored −9.5% and −16.5%. The separate projections can interfere under the score metric, so their recovery percentages need not sum to 100.

- The 32 screened heads gave 7.1% → 25.8% radial and 42.7% → 76.2% angular. Omitting L27 gave 6.5% → 24.2% and 43.9% → 72.6%.
- The plane captured 4.5% of radial Q energy and 42.5% of angular Q energy. Rank 8 captured 22.8% and 62.7%. The gap is already visible before applying receiver keys.
- SVD 4 → 8 added 13.1 points radially and 8.7 angularly. SVD 2 → 4 added only 1.4 radially but 22.4 angularly. These nested comparisons avoid conflating the original plane with SVD 2.
- The visual/text allocation component dominates pooled total Fisher (98.7% radial, 92.0% angular). Its own recovery was only 0.7% → 16.8% radial and 6.4% → 22.3% angular. Profile recovery does not summarize whole-attention recovery.

## What accounts for the profile gain?

Shares of native Fisher profile energy (%) and contributions to rank-8 improvement over the frozen plane (percentage points). Shuffled gains use the identical edits with permuted grid labels. Rounding can affect totals.

| Component | Radial share | Angular share | Radial gain | Angular gain | Shuffled angular gain |
|---|---:|---:|---:|---:|---:|
| Linear | 13.9 | 14.3 | 2.2 | 3.7 | 2.2 |
| Separate squares | 14.1 | 19.6 | 1.8 | 9.2 | 2.1 |
| xy | 1.4 | 1.6 | 0.2 | 0.3 | 1.1 |
| Higher axial | 23.1 | 26.2 | 4.9 | 8.3 | 5.3 |
| Higher mixed | 8.8 | 7.6 | 1.7 | 1.6 | 4.8 |
| Object coverage | 5.2 | 4.1 | 1.4 | 0.6 | 0.8 |
| Remainder | 33.5 | 26.6 | 6.3 | 4.9 | 12.4 |

The angular square contribution was 9.2 points [7.3, 11.2]. Entering mixed powers before higher axial powers reduces the angular axial contribution from 8.3 to 5.5. The square block enters before both. These are sequential projections. An improvement in a quadratic score component alone cannot identify a change in attention width.

Both the plane and its complement carry nonlinear map structure. The degree-six polynomial captures 73.3% vs 61.5% of their respective radial Fisher profiles and 71.7% vs 71.8% angularly. The angular square shares are 20.1% vs 24.6%. Even the residual may influence low-order terms.

| Degree-six fit to native profile | Radial | Radial shuffled | Angular | Angular shuffled |
|---|---:|---:|---:|---:|
| Uniform | 41.2% | 10.7% | 44.2% | 10.7% |
| Fisher | 61.3% | 50.3% | 69.4% | 49.5% |

Concentrated attention leaves few heavily weighted patches. A flexible basis can fit much of the weighted variation even when position labels are shuffled. Treat these fits as descriptive. [RQ1](../2026-12-14-key-basis/README.md) tested cross-scene prediction of pooled moving-object keys. This analysis projects score increments across all visual patches in a fixed receiver and does not establish which basis the model internally implements.
## What was measured

The [competition audit](../2026-12-14-competition-audit/README.md) supplies cached last-prompt-token queries and receiver keys in Qwen2-VL-7B, layers 16–27. In 36 groups (12–47), the question always asks for the circle's color. A competitor moves. For triangles we compare 168 vs 84 px on the same ray and row vs column at 84 px radius. A second radial comparison moves the square and swaps the fixed shape. Each endpoint serves as receiver once. Angular displacement is longer (118.8 vs 84 px). No new model inference or answer intervention was run.

For each pair project the measured donor minus receiver Q in the full 43,008-dimensional pre-rotation space. Use the original [frozen plane](../2026-12-14-native-query-rank/README.md) and the [query function study](../2026-12-14-query-function/README.md) SVD basis from 384 mover-query increments. Those queries tracked a moving target, whereas the competitor moves here. The plane and rank-8 bases are not nested. SVD ranks 2, 4 and 8 are nested. Residual means native minus the frozen-plane projection. The matched random control applies one seeded signed permutation to the SVD basis and rescales projected changes to rank-8 norms. Absolute is the unedited receiver Q as a reference. Comparing absolute Q to a delta is not a recovery test.

At each head hold native receiver keys, text scores and attention weights fixed. Compute the visual score increment u from the rotated projected change and rotated keys, with the standard square-root scaling. Rotate Q changes in double precision to preserve additivity. Keys retain archived BF16 rotation. The code checks native scores, verifies the rounded reference against the [earlier Fisher audit](../2026-12-14-query-fisher/README.md), and checks that band 5–8 plus rank 4 gives rank 8.

Uniform profile energy is the variance of u over 256 patches. Fisher profile energy is visual mass m times the variance under the conditional visual probabilities p. The constant term is the squared mean for uniform weighting and m(1−m) times the squared conditional mean for Fisher. Only the latter measures the local visual/text allocation component. Keep this term outside the profile denominator. Recovery is one minus the summed profile energy of the difference from the native edit divided by summed native profile energy. Negative values mean more error than a zero edit. Contributions to recovery gains sum because the same receiver-specific orthogonal decomposition is used for all edits.

Fit each score map on its own grid via QR under uniform or conditional visual weights. Order the columns as constant, x and y, their squares, xy, separate powers of order 3–6, mixed monomials of total degree 3–6, then three object coverage masks. The rest is the orthogonal remainder. Reverse swaps the two higher-order blocks. Masks measure only incremental alignment after the polynomial terms. Neither a particular score term nor the remainder uniquely identifies a function such as shape adjustment or competition suppression. One seeded permutation per receiver shuffles all design rows jointly while preserving scores and weights. All map fits are descriptive and in sample.

Aggregate energies before taking ratios. Paired percentile intervals use 5,000 resamples of whole groups with seed 2026121404. The 32 heads were screened on the 12 development groups for radial target-versus-competitor mass changes. The same test groups informed earlier hypotheses, so these comparisons are exploratory.

## Reproduction

Run `.venv/bin/python -m experiments.visual_binding.spectral.analyze_query_basis` with local competition archives, frozen axes, the query-function basis and the prior Fisher cache. [Code](../../spectral/analyze_query_basis.py) checks SHA-256 hashes against archived manifests. [Metrics](metrics.json) records edit and part order. The share and gain arrays omit the constant. Reverse and shuffled checks use the first four edits only. [Group data](groups.npz) contains group × pair × edit × component × (energy, error to native) for each method and head set. The local cache under `output/binding_circuit/query-basis` also retains receiver directions and heads.
