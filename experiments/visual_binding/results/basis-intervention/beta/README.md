# Relative weight of quadratic query components

[Parent experiment](../README.md) · [Run](https://modal.com/apps/cnwangyuhan/main/ap-B2AV2UK8X5wE3qmbHOyFYf) · [Metrics](summary.json)

![Sweep](sweep.png)

This follow-up reuses the original 120 images, frozen bases and per-method norms after viewing the parent results. It measures sensitivity on the original panels. No independent replication was attempted.

Form the linear and quadratic parts of each original query command separately. Normalize each part to unit raw Q norm and add the quadratic part with weight 0, 0.25, 0.5, 0.75, 1, 2 or 4. For L21, pull the combined Q command back through the L22 transpose before final normalization. For both arms keep the parent intervention norm fixed within each method. Beta is defined in Q space. The original unbalanced command is an additional paired control. Choose among the seven weights on 24 cardinal images by hits then mean margin over the best rival. Intervals resample scenes 5,000 times conditional on that choice (seed 2026122703).

| Site | Basis | Norm | Beta | Cardinal /96 | Corner /192 | All corners /48 | Angular /144 |
|---|---|---:|---:|---:|---:|---:|---:|
| L21 | Motion | 80 | .75 | 75 | 133 | 4 | 88 |
| L21 | Referent | 48 | 1 | 81 | 180 | 36 | 89 |
| L21 | Smooth | 120 | .75 | 19 | 15 | 0 | 7 |
| L21 | Gain | 120 | 1 | 15 | 74 | 0 | 25 |
| L21 | Random | 120 | 2 | 0 | 0 | 0 | 0 |
| Direct Q | Motion | 300 | .25 | 96 | 187 | 44 | 90 |
| Direct Q | Referent | 300 | .25 | 96 | 188 | 44 | 77 |
| Direct Q | Smooth | 600 | 1 | 20 | 26 | 0 | 27 |
| Direct Q | Gain | 600 | .75 | 17 | 51 | 0 | 16 |
| Direct Q | Random | 600 | 0 | 0 | 0 | 0 | 0 |

All zero edits matched baseline logits. Direct Q original controls exactly reproduced archived logits. L21 now combines directions before projecting, whereas the prior run projected each direction before combining. L21 replay differed by up to 0.25 logits, with five changed answers among 2,160 original commands and one changed hit (Referent corners 117 to 116). Paired differences use the current original controls. Peripheral rankings break ties by object order. The complete six-color metric uses the original candidate order.

Run from the repository root with the parent results present.

```sh
PYTHONPATH=. .venv/bin/modal run experiments/visual_binding/spectral/beta_sweep.py::main
.venv/bin/python -m experiments.visual_binding.spectral.beta_sweep
.venv/bin/python -m experiments.visual_binding.spectral.plot_beta_sweep
```
