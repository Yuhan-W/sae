# Comparison with the selected reference results

Reference: Elhage et al., *Toy Models of Superposition* (2022), and the author notebook pinned in `reference/provenance.json`.

| Selected result | New evidence | Conclusion |
| --- | --- | --- |
| Sparse inputs enable ReLU-output superposition | At p=.01, all five seeds represent 10–12/20 features in five dimensions (norm >.5); dense inputs give five. Mean normalized error is .03244 versus .16694 for linear output. | Qualitatively supported across seeds. |
| Low-dimensional geometry illustrates shared directions | At n=5,m=2, dense inputs give two represented features in all five seeds; at p=.05, four seeds give five and one gives four. Directions and errors remain inspectable per run. | Qualitative geometry supported; no universal pentagon or identical arrangement claim. |
| Sparsity and importance govern learned phase regimes | The 9×9 grid shows sharing spreading as inputs become sparse, but at p=.01 and equal importance only 6/10 random starts learn the Shared category. | Partial reproduction of optimizer outcomes, not a verified optimal phase boundary. |

## Discrepancy investigation

The prespecified continuation audit extends 60 models to 20,000 total steps. Before and after checkpoints are evaluated on identical fresh samples. Four dense equal-importance phase runs change count or regime; all primary sparse ReLU endpoint counts are unchanged. At p=.01 and equal importance, all four operationally single-feature phase outcomes remain in that category.

A feasible antipodal candidate W=[1,-1], b=0 has exact MSE p²(1+r)/12 for I=[1,r]. This follows because its squared errors are min(U,V)² on co-occurrence only, with E[min(U,V)²]=1/6. The dedicated one-feature candidate predicts the omitted mean and has MSE min(1,r)(p/3-p²/4)/2. At p=.01,r=1, normalized errors are .00504 and .5 respectively. The actual threshold-classified one-feature solutions have small nonzero secondary weights and quadrature relative losses about .477–.478, still far above the feasible antipodal candidate. Thus these observed sparse outcomes are suboptimal; the threshold label is not a claim that their second weight is exactly zero.

A post-hoc antipodal-initialization diagnostic at this condition reaches Shared in 10/10 training-data streams. This supports initialization sensitivity and confirms a successful alternative is accessible. It does not uniquely identify an optimization mechanism, and does not replace random-start results or establish the whole phase diagram.

## Measurement and numerical limits

The primary loss uses 65,536 held-out draws. At p=.01 in two features, only about 6.6 co-occurrences are expected; shared-model Monte Carlo errors are visibly noisy. Supplementary deterministic quadrature integrates the four support patterns. Across all 810 phase models the maximum absolute weighted-loss change from 64 to 128 quadrature points per active coordinate is 1.83e-5; this is a convergence diagnostic, not a rigorous numerical error bound. Both estimates are retained. The sparse balanced single-feature/shared gap is much larger than this diagnostic difference.

Represented-feature counts use a prespecified norm threshold, with .25/.75 sensitivity available. Counts are not a proof of feature recovery. Main loss curves show means; the run table shows full seed ranges. This is descriptive variation, not a confidence interval. Near equal importance, dense representations can be degenerate and geometric labels are not evidence of a useful sparse-coding advantage.

## Differences from the reference

The main n=20,m=5 and importance curve follow the paper; the 5-to-2 example follows the notebook. Our phase grid and seeds are explicit new choices. We use batch 512 instead of the notebook default 1,024; per-model Xavier initialization instead of the author's whole-tensor Xavier call; CPU float32; and fresh local evaluation streams. AdamW weight decay .01 is explicit. We retain all phase seeds instead of dropping the worst run as in the paper's visual summary. The reference does not supply a numerical run table for exact pointwise reproduction.

The broader scientific finding is supported in the selected controlled setting. The precise phase boundary, complete optimization reliability, SAE recovery, and behavior in real vision models are not established.
