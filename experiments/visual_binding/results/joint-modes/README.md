# Spatial functions in the joint QK spectrum

[Modes](modes.pdf) · [Overlap with the original basis](alignment.pdf) · [Fixed-image switch control](switch.pdf) · [Qwen2-VL](Qwen2-VL.json) · [LLaVA-1.5](LLaVA-1.5.json)

## Findings

The first two modes span both linear directions. Qwen mixes the axes, while LLaVA puts the vertical gradient first. The next directions include curvature along both axes and a contrast of the two curvatures. The leading four LLaVA modes recover the four-feature Motion span closely. In Qwen a fifth mode materially improves the weakest canonical cosine. The ranks differ from those of the headwise generalized Laplacian.

| Checkpoint | First four donor energy | First four held-out reconstruction | Top two coverage of Motion x / y | Weakest canonical cosine, top 4 / 5 |
|---|---:|---:|---:|---:|
| Qwen2-VL | 86.4% | 86.0% | 98.7% / 99.8% | .416 / .968 |
| LLaVA-1.5 | 90.4% | 88.8% | 98.5% / 99.6% | .973 / .973 |

Exchanging the eight and sixteen assignments in both moment estimation and query fitting gives weakest cosines .725 / .980 and .974 / .975 respectively. The exact split of Qwen curvature between ranks 4 and 5 varies. This is a sensitivity check on the same data.

## Joint operator

Use the trained motion panels in [Qwen](../qwen2-laplace/README.md) and [LLaVA](../llava-ab/README.md) with their original FIT and TEST split. Stack all last-token post-rotation heads across the 12 late blocks. Let X have one row per query after removing the mean of each 81-position trajectory. Fit on 8 × 81 queries. Let G be block diagonal with one expected centered visual score Gram per query head. Each of the seven heads sharing a Qwen key group uses its own copy of the same block. The expectation averages all visual fields from the eight donors. A direction is global across heads. Energy sums squares before pooling.

With C = XᵀX/n, diagonalize XGXᵀ/n. Its nonzero eigenvalues are those of CG. For eigenpair (λ,v) the query direction u = Xᵀv/√(nλ) satisfies uᵀGu = 1. The mode coefficient on a new centered query q is uᵀGq. The sign makes the largest absolute donor coefficient positive. No position, mask, ordering by direction, label, polynomial or grid Laplacian enters the eigensolver. Sampling, trajectory membership, query centering and the key ensemble remain design choices. The product of marginal moments evaluates all query and key-field combinations. It does not estimate same-image paired attention or causal effects.

## Evaluation

- Test on 16 assignments with frozen donor directions and coefficient map. Held-out reconstruction is one minus total squared error divided by total centered-query energy in the test G metric. The original Q varies freely across all channels. The four-term Motion fit is never used to learn the modes.
- Plot mean coefficients on the held-out 9 × 9 motion grid. Apply each frozen direction to centered pooled moving-object keys across renders, and separately to the held-out mean full patch field. Both score maps sum signed contributions across heads and can show cancellation. Display scales vary by tile. The repeatable fraction divides squared norm of the mean coefficient map by mean squared map norm.
- After discovery, compare with x, y, centered x² and centered y². The original Motion fit uses the same eight donors. The original Referent fit uses 96 fixed-image switch panels. Report individual signed G cosines, optimal squared projection fractions and principal-angle cosines under the test Gram. Coverage is a geometric comparison allowing mixing within the span. It is distinct from reconstruction with frozen coefficients.
- The Switch control replaces X with 96 × 4 within-image centered natural prompt queries and keeps the donor motion G. Its maps show new mode coefficients evaluated on held-out movement trajectories. Prompt changes include semantics. This tests sensitivity to query sampling and provides no independent estimate of the key metric.
- Checks include Gram symmetry, energy conservation, G orthogonality, exact donor coefficient identity, direct held-out rank-four residual reconstruction, monotone span coverage and bounded canonical cosines. Grid and object scores need not share the same shape as the query coefficient maps.

## Reproduction

Run locally with the original movement, operator and switch caches. The NPZ files contain 32 directions per fit, held-out trajectories, object and grid maps, and the motion eigenvalues. JSON arrays follow the listed cutoffs or descending mode order.

```sh
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python -m experiments.visual_binding.spectral.joint_modes
PYTHONPATH="$HOME/.codex/skills/data-visualization/scripts:." .venv/bin/python -m experiments.visual_binding.spectral.plot_joint_modes
```

## Raw motion PCA control

[Comparison](pca.pdf) · [Qwen](Qwen2-VL-pca.json) · [LLaVA](LLaVA-1.5-pca.json)

Fit all three methods on the same centered donor queries. PCA uses Euclidean axes and projection. PCA-G retains those axes and uses donor G for projection. Joint learns and projects in donor G. Evaluate ranks 1, 2, 3, 4, 5 and 8. At rank four the weakest canonical cosine with the original Motion span in the test metric is .980 for Qwen PCA versus .416 for Joint, and .978 versus .973 for LLaVA. The emergence of the four physical functions is already visible in raw Q.

Motion columns record raw and test-Gram energy reconstructed. The switch panel uses 1,152 ordered within-image prompt pairs. Add the projection of the observed destination-minus-source Q to source Q, then use the original image keys. Pool squared errors relative to copying the source for centered scores and conditional visual probabilities with per-head softmax. This tests reconstruction with observed coefficients, not coordinate prediction or answer behavior. The bootstrap draws 24 layouts with replacement 3,000 times with seed 20261230. Interval axes are percentile, control (PCA, PCA-G), rank and observable. The four-mode Joint advantage over PCA in conditional attention is 8.29 percentage points for Qwen and 1.83 for LLaVA. Relative to PCA-G the differences are 2.97 and −0.09 points. Results depend on rank.

Run with the same environment as the figures above using the module experiments.visual_binding.spectral.joint_pca_control, with local K00–K23 switch caches available for LLaVA.
