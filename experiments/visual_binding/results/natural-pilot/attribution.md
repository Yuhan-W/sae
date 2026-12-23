# Frozen prediction and scene modulation

Run `.venv/bin/python -m experiments.visual_binding.natural.attribution` from the repository root with the existing pilot caches. Each model's attribution JSON follows the order of panels.json.

For each photo subtract the frozen motion prediction from the observed query switch to define the residual. Use the other 47 photos to compute the shared centered key field. The varying field is the current field minus that mean. Each row's values array indexes subsets by a bitmask. Bits 1, 2, 4, 8 represent shared prediction, varying prediction, shared residual and varying residual. Columns measure centered score and conditional visual attention explained using the original bidirectional pilot metric. Mask 3 reproduces the archived frozen prediction. Mask 15 reconstructs the observed switch by construction. The allocation array is a four-player Shapley convention, not independent energy fractions or semantic labels.

| Model and metric | Shared alone | Varying alone | Interaction | Frozen total |
|---|---:|---:|---:|---:|
| Qwen score | 14.55 | 8.30 | −0.15 | 22.71 |
| LLaVA score | 24.70 | 6.15 | 0.08 | 30.93 |
| Qwen conditional attention | 7.29 | 2.70 | 4.67 | 14.66 |
| LLaVA conditional attention | 14.23 | 2.42 | 5.93 | 22.59 |

Entries are percentage points averaged over photos. Interaction equals value[3] minus value[1] minus value[2]. The oracle fits four coefficients separately per image to its observed centered score change by least squares. This is an in-sample upper bound on linear score reconstruction in the fixed span. It cannot bound nonlinear attention prediction. The shared_fraction array uses a different question and the mean over all 48 photos. For each fixed unit command x, y, x², y² it divides squared mean field norm by mean squared field norm, summing energies across heads.
