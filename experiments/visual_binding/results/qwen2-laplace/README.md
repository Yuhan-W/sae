# Spatial spectra in Qwen2-VL-7B-Instruct

[Rank curves and transfer scan](laplace.json) · [Signed band maps](laplace_fields.npz) · [LLaVA comparison](../llava-ab/README.md) · [Shared estimator](../../spectral/spatial_modes.py)

![Motion and referent projections](laplace.png)

The four physical features are x, y, centered x² and centered y², standardized on the motion lattice. On both query fits, peak ranks of generalized smoothness modes are **3, 1, 2, 2**. The corresponding LLaVA ranks are **12, 1, 9, 2**. Ranks identify within-head ordering pooled by energy, not a vector common to all heads. The first four smooth modes account for 37.3%, 45.4%, 32.8% and 40.1% of Qwen motion score energy. Ranks 9–16 contribute 9.0% for x, compared with 67.3% in LLaVA.

![Cross-model comparison](comparison.png)

| Query fit | Gain peaks | Motion-test score energy explained by the first 16 smooth modes |
|---|---|---|
| Motion | 8, 3, 1, 5 | 72.5%, 63.5%, 59.6%, 62.6% |
| Referent | 8, 3, 3, 1 | 75.5%, 68.2%, 71.8%, 68.5% |

Both models and both query fits peak at grid frequencies (1,0), (0,1), (2,0), (0,2) in the separable DCT-II convention. These are peaks of squared coefficients summed over heads on the held-out mean fields. A peak need not dominate the total energy. On a square grid the corresponding horizontal and vertical frequencies have degenerate Laplacian eigenvalues. Their orientation is defined by the chosen grid axes. Model, decoder position scheme, grid, depth, attention grouping and training differ together. This analysis does not identify which difference causes the spectral ordering.

## Estimators and verification

Reuse the [matched trajectories](../functional-geometry/README.md) and [smooth operator moments](../smooth-keys/README.md) of revision eed13092ef92e448dd6875b2a00151bd3f7db0ac. Blocks 16–27 provide 48 distinct layer–KV groups and 336 query heads. Use eight motion donors for motion directions and operator estimation, sixteen other assignments for transfer, and all 96 switch images to fit descriptive referent directions. The 48 extra grid images in the archive are excluded.

Each group contributes once to the shared-map SVD. For natural projections each of its seven query heads keeps its own coefficients. With G the donor score Gram matrix and R the scaled grid-difference Gram matrix, solve Rv = λGv and normalize VᵀGV = I. Sum squared VᵀGq coefficients across heads before normalization. The gain comparison orders the same donor Gram eigenvectors by descending eigenvalue and uses the same score metric. Test retention is one minus relative squared score error under the held-out Gram matrix. The signed maps sum heads after reconstruction. Spectral energy sums squared head responses before pooling.

The nested scan varies modes per group (4 through 128) separately from global singular dimensions (1 through 32). At 4 and 4 the coordinate R² values are .984, .995, .915, .915 and reproduce the prior analysis to within 1e-5. At 16 and 16 they are .983, .996, .960, .936. Pooled coordinate prediction and the energy fraction of natural directions are different measurements. These comparisons reuse the existing scenes. No independent replication or interventions were performed.

Checked G-orthogonality, diagonalized R, exact query reconstruction, energy conservation, band additivity and DCT orthogonality. The shared implementation reproduced all archived LLaVA JSON values and field arrays exactly. Run locally from the repository root with the existing caches.

```bash
.venv/bin/python -m experiments.visual_binding.spectral.qwen_laplace
.venv/bin/python -m experiments.visual_binding.spectral.plot_qwen_laplace
```
