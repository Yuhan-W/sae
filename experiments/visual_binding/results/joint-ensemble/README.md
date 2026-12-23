# Joint modes across key ensembles

[Mode maps on photos](modes.pdf) · [Maps on synthetic fields](synthetic-fields.pdf) · [Axis alignment](alignment.pdf) · [Stability and transfer](stability.pdf)

## Design

We reuse the [joint motion experiment](../joint-modes/README.md) and the [COCO pilot](../natural-pilot/README.md). Within each model, X contains the same 648 centered synthetic post-RoPE motion queries (eight trajectories of 81 positions) for every fit. Each query is stored as a row. The remaining 16 synthetic trajectories test the response. Each JSON contains the SHA-256 digest of X and the two photo folds.

For key ensemble D, let $G_D=\mathbb E_D[F_I^\top F_I]$ with centered visual score operators, using a separate block per query head. We diagonalize $XG_DX^\top/n$ and use $u_j=X^\top v_j/\sqrt{n\lambda_j}$. Synthetic fits use the original donor fields. Photo fits use the keys of 48 distinct COCO photographs, with one field per image. Only the sign of each photo mode is aligned to the same-rank synthetic mode in the fit metric. No axis labels, grid regularizer, rotations or permutations enter the fit. We check synthetic eigenvalues, directions and mean fields against the archived run, verify the four-axis reference against frozen Motion weights and verify the 96 natural key shards by hash.

## Reading the plots

- Upper maps show $u_j^\top G_D q(p)$ averaged over held-out motion trajectories. Lower maps sum centered per-head fields and average over the indicated image set. Map colors normalize each tile separately. Head cancellation can affect these illustrations. Energy calculations use sums of squared scores before pooling heads.
- In alignment, the first two matrices correlate held-out mean coefficients with x, y and centered squares. Reference directions B use the same donor queries as the joint fit. Comparison with B is descriptive. Axis coverage is squared projection length in the full photo metric divided by squared axis length. The two leftmost bars give the smallest canonical cosine between B and the first four or five modes.
- In stability, both subspaces are whitened in one common evaluation metric before taking singular values of the overlap. The left plot compares fits with each other. The photo metric here uses all photos. The synthetic metric uses held-out fields. The right plot evaluates independent photo halves grouped by category combination, averaging the two directions equally. Coefficients remain frozen at their fit values. Retention is one minus the relative squared error in held-out score fields, using held-out synthetic motion queries crossed with held-out photo keys.

## Findings

| Model | Minimum cosine across top 4 fits in photo metric | Top 5 | Top 4 retained on held-out photos, synthetic fit | Photo fit |
|---|---:|---:|---:|---:|
| Qwen2-VL | .722 | .956 | 85.8% | 88.8% |
| LLaVA-1.5 | .990 | .252 | 90.2% | 90.6% |

Qwen's fourth and fifth modes redistribute the vertical quadratic component. In the two independent photo folds the photo-fit top four cover 95.8% and 96.2% of that axis. LLaVA retains a four-dimensional span despite changes in the quadratic mixtures. The fifth mode is much less stable. Both fits share X, which restricts every solution to its span. The experiment measures sensitivity to the key ensemble with fixed motion covariance. It cannot establish recovery from natural queries, a universal intrinsic rank, gauge invariance by empirical test, or a causal effect on answers.

## Reproduce from the repository root

Use the original motion caches, tmp/direct weights, tmp/natural key shards and archived results linked above. No forward passes are needed.

```sh
export PYTHONPATH=. VECLIB_MAXIMUM_THREADS=4
.venv/bin/python -m experiments.visual_binding.natural.joint
.venv/bin/python -m experiments.visual_binding.natural.plot_joint
```
