# Motion kernels at initialization

[All nine plates](initialization.pdf) · [Metrics as fractions](summary.csv) · [Cache provenance](../initialization/README.md)

## Main result

In both trained checkpoints, four coordinate functions capture most of the variation in crossed scores, and queries and keys pair corresponding coordinates. Neither holds in freshly initialized networks.

| Share of energy | Qwen2-VL trained | Qwen2-VL initial | LLaVA-1.5 trained | LLaVA-1.5 initial |
|---|---:|---:|---:|---:|
| x, y, x², y² in keys | 93.8% | 97.8% | 53.3% | 40.4% |
| x, y, x², y² in queries | 91.1% | 16.4% | 79.6% | 22.3% |
| x, y, x², y² in crossed scores | 97.3% | 16.5% | 92.0% | 22.3% |
| Best four functions in crossed scores | 98.2% | 16.7% | 96.3% | 37.3% |
| Matched coordinate pairs | 88.8% | 8.4% | 81.9% | 4.7% |

Initial columns average three seeds. Keys alone can mislead: the four functions describe nearly all key variation in initialized Qwen2-VL but only about one sixth of its score variation. Values come from the `object` rows of [summary.csv](summary.csv), with definitions under [Measurements](#measurements).

## Run

Run from the repository root with the local analysis environment and the original caches.

```sh
export PYTHONPATH=.:tmp/natural/deps VECLIB_MAXIMUM_THREADS=3
.venv/bin/python -m experiments.visual_binding.spectral.init_kernels
.venv/bin/python -m experiments.visual_binding.spectral.plot_init_kernels
```

## Design

Three independently initialized full networks per architecture (2026122201–03), one trained checkpoint each. Seed labels 1–3 follow that order. Same assignments, heads and 81 sites as the earlier initialization study. No new inference. Qwen uses output/binding_circuit/functional-geometry/paired-*.npz and smooth-*-{fit,test}.npz. LLaVA uses tmp/llava-init/*.npz. The object keys already include the attention scale. The kernel-transfer cross arrays and kernel-atlas object plots now apply this scale once. The previous extra division by sqrt(128) affected absolute units only.

## Measurements

* Object receiver. Each of the 81 receiver sites is a mask-pooled post-rotation key from a different render. Center each query and object trajectory across sites. Cross all 16 test query assignments with all 16 test receiver assignments, including the same-assignment cases. For each head form the score matrix S with target columns and receiver rows. Sum SᵀS across heads and assignment pairs, then divide by the total trace. This weights entries by score energy. The joint spectrum is over target positions. Key-only and query-only coverage also pool energies over the 16 test trajectories. Results differ from averages of individual trajectory ratios. Seed summaries average ratios computed separately in each network.
* Best 4 is the leading four eigenvalues' sum. Frozen 4 uses the leading position functions of the eight-donor mean query scored in the eight-donor receiver metric. Evaluate the frozen projector on the stacked test Gram. Axial 4 uses standardized x, y, x² and y². Horizontal and vertical include their respective squares. Mixed includes xy and all higher interactions. Seven orthogonal terms exhaust the centered grid. Effective rank is the inverse sum of squared normalized eigenvalues. Axis ratio uses the square root of the smaller-to-larger eigenvalue ratio on the two linear functions.
* Matched pairs restrict assignment pairs to the same assignment, still crossing all positions. Project on the four functions along both axes. Matched diagonal is the sum of squared corresponding coefficients divided by total double-centered energy before averaging heads or scenes. Signed coupling maps average coefficients instead. Head RMS precedes averaging. Signed mean RMS follows it. Axis correlations use the four donor sites at ±3, eight donor assignments and the mean receiver map over 16 assignments at 64 off-axis sites. They differ from pooling correlations over individual receivers.
* Object mosaics show the signed mean of 16 same-assignment matrices or the mean over eight donor and sixteen test assignment combinations. Full-grid Qwen mosaics use test mean queries and the test mean patch field. Quantitative Qwen grid spectra instead use the second moment of all test patch fields and preserve query trajectories. LLaVA initialization caches lack full patch fields and second moments. There is no single fixed-image initialization comparison here.
* Full numerical records include independent-receiver spectra (object), within-assignment spectra (matched), input spectra (query and key), Qwen grid spectra, signed maps and per-trajectory energy shares. Projections are checked for completeness and idempotence. Pair energies are checked against archived Qwen runs and trained LLaVA. Trained crossed matrices are checked against kernel-transfer.

The two trained checkpoints are compared with fresh architecture draws. This is not a longitudinal study. Leading modes with low energy can be unstable. Interpreting a mode's shape requires its energy share.

Regenerate the local cross matrices using the [kernel transfer instructions](../kernel-transfer/README.md) before rerunning the initialization analysis.
