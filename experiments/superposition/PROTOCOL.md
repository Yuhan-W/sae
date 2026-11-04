# Protocol: selected Toy Models of Superposition results

Fixed before the main comparison on 2026-10-23. Issue: https://github.com/Yuhan-W/sae/issues/1.

## Questions and scope

1. Does output ReLU enable more than m features to be represented as input occurrence probability falls, compared with a trained linear baseline?
2. What geometry makes this observable in five features embedded in two dimensions?
3. How does relative importance change the learned regime in two features embedded in one dimension?

This is a qualitative reproduction of selected results, not a numerical reconstruction of published pixels or the entire paper. SAE recovery, real images, high-dimensional polytope taxonomy, and a separate capacity sweep are out of scope. Capacity is explicitly fixed and reported in each experiment.

## Model and objective

Use column vectors x in R^n, h = Wx in R^m, W in R^(m x n), and b in R^n. Predictions are W^T W x + b (linear) or ReLU(W^T W x + b). Input coordinates are independent: x_i = Bernoulli(p) * Uniform(0,1). Sparsity S = 1-p. The loss is E[sum_i I_i (prediction_i-x_i)^2 / n]. There is no hidden activation, encoder bias, or SAE.

The implementation stores sample rows and uses the equivalent transpose operations. See reference/provenance.json for the immutable author notebook revision. The notebook was inspected for implementation comparison; only its URL, revision and original-content hash are retained here.

## Fixed comparisons

- Main: n=20, m=5, I_i=0.7^i for zero-based i, as in the paper's basic-results section. Both model types at p=[1,.7,.4,.2,.1,.05,.02,.01]; five seeds 0..4.
- Geometry: n=5, m=2, I_i=0.9^i, ten p values geometrically spaced from 1 to .05, as in the author notebook; five seeds 0..4.
- Phase: n=2, m=1, I=[1,r], nine log-spaced p values from 1 to .01 and nine r values from .1 to 10; ten seeds 0..9 per cell. This is a finite-grid reproduction of the paper's importance/sparsity comparison. Retain every run; unlike the paper's displayed aggregation, do not discard the worst run.

All settings are in config.json. AdamW, learning rate .001, weight decay .01 (explicit equivalent of the author's optimizer default), constant learning rate, 10,000 steps, batch 512. The author notebook defaults to batch 1,024; the smaller batch is a documented compute tradeoff. Each model receives a separate random input stream within the batched tensor. Each seed resets initialization and the training generator; model types in the main comparison use paired seeds and input streams.

Initialization is Xavier normal per model matrix. The author's Xavier call acts on an entire instance tensor and therefore depends on its shape; ours intentionally avoids dependence on the number of sweep conditions. This difference prevents a bitwise reproduction. CPU float32 with deterministic algorithms, one thread; save package versions. No reference paper numeric result table is available for a pointwise tolerance comparison.

## Measurement

Use 65,536 fresh inputs per condition and seed, independent of training. Main linear and ReLU evaluations use paired test streams. Save weighted MSE, sampling SE, each feature's MSE, active/inactive conditional MSE, actual active counts, W, b, Gram matrix, norms, and interference. A conditional statistic with zero observations is unavailable, not evidence of zero error; active counts accompany those statistics.

The analytical optimal constant baseline is weighted mean variance: mean(I) * (p/3-p^2/4). Normalized loss divides test loss by this baseline; lower is better, 1 is the optimal constant predictor. The population-optimal linear benchmark drops all but the m highest-weight features and predicts omitted feature means: (p/3-p^2/4)*sum(I[m:])/n. These are analytical baselines, not learned empirical findings.

A feature is provisionally represented if ||W_i|| > .5. Report full norms and repeat counts at .25 and .75; thresholds are operational, not a theorem about recovered semantic features. Interference for nonzero W_i is sum_{j != i}(W_i/||W_i|| dot W_j)^2. Zero-norm columns receive zero and are not interpreted as successfully isolated features.

Phase categories: Shared if both norms exceed .5 and the scalar weights have opposite signs; Feature 1 or Feature 2 if only that norm exceeds .5; Other otherwise. Display the fraction of seeds in each category rather than suppressing mixed cells. A dense finite grid cannot prove a thermodynamic phase transition or locate a precise boundary.

Across-seed bands show the full min/max range and the mean, not confidence intervals. Never average weight vectors across unaligned rotations. The default geometry example is seed 0, declared in advance; all seeds are selectable. Display original weights without alignment.

## Checks and discrepancy policy

Before main runs: compare forward values, gradients and loss normalization against the author's einsum form; test the sampler, moment-based baseline, and exact representable/antipodal cases. Run a 100-step timing pilot separately; do not use it as evidence.

Retain training traces. Evaluate a prespecified continuation audit on all main seeds at p=1 and p=.01, all geometry seeds at those experiments' endpoints, and phase seeds 0..9 at r=1 and p in {1,.1,.01}: another 10,000 steps, saved optimizer moments, weights, and generator state. Slice the selected instances out of the batched optimizer; continuation draws are fresh and the smaller tensor layout differs from an uninterrupted full sweep. Save paired before/after metrics. Evaluate both checkpoints on identical fresh test inputs to distinguish training changes from Monte Carlo sampling variation. Material changes (over 5% relative normalized-loss improvement or a represented-count/regime change) are reported; do not replace original observations. Investigate specific failures with labeled supplementary runs, retaining all attempted outputs.

## Delivery and interpretation

Deliver executable code/configurations, independent-run results and checkpoints, implementation checks, continuation audit, source provenance, a concise comparison, and an interactive English report. Separate analytical baselines, implementation checks, empirical outcomes, and hypotheses. Training is finite-budget; no global-optimum claim. This work does not validate SAE recovery or establish behavior in real vision models.

## Recorded implementation and measurement clarifications

Primary configurations and seeds were fixed before main training. The continuation selection and training budget were unchanged. During implementation, continuation was implemented by restoring saved AdamW/RNG tensors rather than replaying training. During audit review, both before/after checkpoints were reevaluated on common fresh test samples to eliminate independent Monte Carlo noise from the comparison; the original primary test losses remain separately retained. These are disclosed implementation/measurement refinements, not changes to the primary grid or selection of favorable runs.

After observing the phase discrepancy, a separately labeled initialization diagnostic and 64/128-order two-feature quadrature were added. Their motivation and scope are in DIAGNOSTIC_PLAN.md and COMPARISON.md. None replaces a primary run.
