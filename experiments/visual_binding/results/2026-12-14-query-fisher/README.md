# Does radial motion change visual attention mass more than angular motion?

H3 predicts a larger **fraction** of Fisher energy in total visual attention mass for radial changes. The pooled estimate supports that ordering, but three last-layer heads dominate it. The 32 heads screened for target-versus-competitor attention on development scenes show the opposite local ordering.

## Evidence

Each entry compares the same moving triangle on the same 36 groups. Radial motion spans 168 to 84 px along one axis. Angular motion switches row and column at radius 84 px. Percentages are ratios of summed components. Differences and paired 95% bootstrap intervals are in percentage points.

| Head set | Measure | Radial | Angular | Difference | Difference at shared receiver |
|---|---|---:|---:|---:|---:|
| L16–27 | Fisher | 98.7% | 92.0% | +6.7 [4.7, 9.6] | +6.0 [4.0, 8.7] |
| L16–26 | Fisher | 60.9% | 56.7% | +4.2 [0.3, 8.0] | −1.1 [−7.3, 5.2] |
| Screened 32 | Fisher | 54.1% | 64.1% | −10.0 [−14.5, −5.7] | −18.5 [−23.6, −13.5] |
| L16–27 | Full-step KL | 99.6% | 95.2% | +4.5 [3.1, 6.4] | +4.1 [2.6, 6.7] |
| L16–26 | Full-step KL | 59.6% | 39.8% | +19.8 [15.1, 24.3] | +13.9 [7.7, 20.3] |
| Screened 32 | Full-step KL | 53.1% | 43.7% | +9.4 [4.7, 13.8] | −0.8 [−6.2, 4.6] |

L27 heads 7, 8 and 9 together account for 95.9% of radial and 82.0% of angular Fisher energy. Excluding L27 is a post hoc sensitivity check. The shared receiver fixes the near scene, its keys and its native attention in both comparisons. The main estimate averages both transfer directions within group before pooling.

The [prior behavioral audit](../2026-12-14-competition-audit/README.md) measured answer margins after downstream computation. Here every layer uses its own native receiver state. Large score sensitivity need not imply large output effects. The screened set was chosen using radial scenes and is only a partial readout. Full query transfers can leave the local quadratic regime.

## Calculation

For each head let relatively scaled visual scores change by \(u_i = (q_d-q_r)^\top k_{r,i}/\sqrt{128}\) using rotated queries and keys. Text scores stay fixed. With native visual weights \(a_i\), define \(m=\sum_i a_i\), \(p_i=a_i/m\) and \(\mu=\sum_i p_i u_i\).

- Fisher mass and profile terms are \(m(1-m)\mu^2\) and \(m\operatorname{Var}_p(u)\). Half their sum approximates forward KL for small edits.
- For \(v=\log\sum_i p_i e^{u_i}\), the exact forward KL terms for the cached distribution are \(\log(1-m+me^v)-mv\) and \(m(v-\mu)\). These measure visual versus text allocation and conditional redistribution within vision.

Run `.venv/bin/python -m experiments.visual_binding.spectral.analyze_query_fisher` from the repository root with the local competition-audit archives. The script verifies source hashes and native score diagonals, checks the variance identity and resamples whole groups 10,000 times with seed 2026121404. Groups 0–11 were used for screening. Groups 12–47 informed the hypothesis in the earlier audit, so these intervals are exploratory. Displacements differ (84 vs 118.8 px), and only two angular positions were sampled.

[Metrics](metrics.json) store group means by pair, layer means by pair, and head means for radial then angular pairs. Head indices start at zero and layer offsets start at L16. The local cache under `output/binding_circuit/query-fisher` retains group, pair, receiver, layer, head and component axes.
