# Effective addresses under smoothness truncation

[Four-site reader](natural.pdf) · [Motion reader](motion.pdf) · [Cutoff curves and behavioral comparison](comparison.pdf) · [All 128 cutoffs](summary.json)

![Natural address lattices](natural.png)

## Main result

In LLaVA the first eight modes per head produce an almost one-dimensional address. Admitting ranks 9–16 restores horizontal selectivity in both readers. Vertical correlation remains above .99 at both endpoints. In Qwen both directions already correlate above .94 with position at four modes. The two readers agree on this contrast, though their horizontal correlations differ at the transition.

| Reader | Model | Horizontal r at 8 | At 16 | Paired change, 95% interval | Axis balance at 8 → 16 |
|---|---|---:|---:|---:|---:|
| Four-site | Qwen2-VL | .981 | .987 | [.004, .007] | .599 → .630 |
| Four-site | LLaVA-1.5 | .249 | .946 | [.676, .717] | .037 → .434 |
| Motion | Qwen2-VL | .984 | .986 | [.001, .005] | .642 → .654 |
| Motion | LLaVA-1.5 | .377 | .958 | [.546, .614] | .038 → .454 |

For LLaVA the horizontal correlation increases in all 16 held-out assignments for both readers. With the four-site reader the change ranges from +.605 to +.764. A high correlation can precede recovery of response magnitude. At 12 modes the LLaVA four-site horizontal correlation reaches .932 but the horizontal slope is 68% of its full value. At 16 modes it reaches 88%. The observed transition spans multiple ranks.

![Comparison with archived steering](comparison.png)

The right column reproduces [previously measured steering](../direct-spectrum/README.md) at six cutoffs. LLaVA horizontal hits rise from 20/96 to 78/96 between 8 and 16 modes. Qwen horizontal hits at four modes are only 53/96 despite .949 motion correlation. Address transfer and steering use different receivers and observables. The trajectory pools signed scores over heads across images, while steering changes separate softmax inputs on a fixed scene at matched centered field norm. This analysis does not test mediation or necessity.

## Estimator and checks

Use the trained post-RoPE moving-object keys and the splits of the [initialization comparison](../initialization/README.md). The eight donors supply the score Gram G and roughness Gram R, and the readers. The four-site reader uses the two signed query differences at ±3 divided by six. Motion uses the first two columns of the four-function fit to all 81 positions. Both readers use the same trajectories. The four-site designation refers only to estimating the query differences.

For each group, solve Rb = λGb in ascending order with G-orthonormal columns B. Apply B_k B_kᵀ G to each head's reader with no rescaling. Average heads sharing a key and sum responses across groups. Center each of the 16 test lattices over its 81 positions. Plot their mean using the same isotropic scale across cutoffs within a row. Signed Pearson correlations pool the 64 off-axis sites per assignment without axis alignment. Fit a linear map from position to the mean lattice using all sites. Plot its diagonal slopes relative to the corresponding full-rank slopes. Axis balance is the smaller divided by the larger singular value of that map. It measures conditioning, not coordinate accuracy.

Intervals use 5,000 paired assignment bootstrap draws with seed 20261231, conditional on donor estimates. The 8-to-16 contrast follows the earlier spectrum study. All cutoffs reuse these data. The script checks full reader reconstruction, full natural lattices, correlations and balance against the earlier archive, and the two Motion columns against all six archived intervention cutoffs.

## Reproduction

Run from the repository root with the original paired Qwen trajectory and fitted moments, LLaVA trained initialization-panel replay, donor moments, and direct intervention inputs cached locally.

```sh
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python -m experiments.visual_binding.spectral.address_cutoffs
.venv/bin/python -m experiments.visual_binding.spectral.plot_address_cutoffs
```

Plotting requires only checked-in inputs plus this result directory. The NPZ files retain nine cutoffs by 16 assignments by 81 sites by four coordinates (four-site x, y, then Motion x, y). JSON slopes have output coordinates in rows. Energy gives cumulative donor score energy before averaging heads. The change intervals use raw slopes. The comparison plot normalizes each slope by its own full value. No model inference was run.
