# Controlled SAE experiment: analysis protocol

Written before the main sweep. Pilot runs are implementation/timing checks only.

## Question
Does a better reconstruction–sparsity tradeoff imply more faithful recovery of known image generators and more selective feature-based editing?

## Data and representation
Six fixed, nonoverlapping, unit-L2 grayscale templates on 32×32 images. Each coefficient independently equals zero with probability 0.7, otherwise Uniform[0.5,1]. All factors have identical population statistics. Train/validation/calibration/test sizes: 65,536/8,192/8,192/32,768, with independent random seeds 101–104. Test is in distribution, not a compositional-OOD claim.

Compute six-dimensional centered PCA using training coefficients. Because the image templates are orthonormal, coefficient-space eigendecomposition is exactly equivalent to pixel-space PCA within the data span. All signal is retained and latent squared error equals pixel summed squared error. Empirical PCA eigenvalues can differ slightly although population covariance is isotropic. This is a lossless representation control, not a superposition or binding model.

## Training
Nonnegative TopK encoder and linear decoder, trainable encoder/decoder biases. Decoder columns unit norm; encoder initialized as decoder transpose; decoder initialized isotropically. Widths 6,12,24,48; k=1,2,3,4,6; five initializations each. 8,000 Adam steps, batch 256 sampled with replacement from the fixed training pool, learning rate 0.001 for 80% then linearly decayed to 0.00005. Identical sample-index stream across configurations. No auxiliary loss, resampling, or source-informed initialization. Validation every 500 steps; select minimum-validation-MSE checkpoint separately per run. Record dead latents; do not silently remove bad runs.

## Outcomes
1. Held-out NMSE = mean latent SSE / mean squared distance from training mean. Also report pixel MSE and actual L0.
2. Source recovery = maximum-weight one-to-one matching between six source directions and active decoder columns, using absolute cosine. Columns activating on fewer than 0.01% of test samples are excluded from matching. Also count sources with best active cosine ≥0.95.
3. Mixture score = fraction of individual latent contribution energy z_j²||d_j||² carried by columns with max squared source cosine <0.9. This is a descriptive index, not an additive explained-variance attribution when columns overlap.
4. Single-latent edit: on calibration data regress each latent on each source coefficient. For target amplitude 0.75, replace that latent with max(intercept+slope×0.75,0), retaining all other latents and the original SAE reconstruction residual. Pick the latent with lowest calibration full-image edit SSE for each factor. Freeze this choice and regression; evaluate on test. Score error relative to exact rendered target, normalized by the no-edit SSE. Decompose into target and other-factor error. This editor sees only the selected latent at test time; no target-image encoding is used. TopK is a training constraint, not reimposed after an edit.
5. Geometry-only single-direction edit: choose the best aligned active decoder column and project the true source direction onto it. Supply the true current source amplitude. This measures dictionary geometry and is analytically linked to cosine; it is not independent causal evidence.
6. Up-to-three-direction baseline: use OMP to select decoder columns spanning a source direction, fit a source readout from their activations on calibration data, then edit along their fitted joint direction. This is a supervised group control, not evidence for a single recovered feature; it may require signed coefficient adjustments.
7. Raw-space calibrated linear source readout and oracle source-direction edits serve as attainable references.

## Interpretation and convergence
Use across-initialization means and standard deviations, retain per-run results, and compare configurations at the same k before making capacity statements. Actual L0 may differ at identical k. Inspect learning curves; extend selected configurations if late progress or unexplained failures warrant it. Report extensions separately and retain the original sweep. No finite training run certifies a global optimum. Visual representatives selected by median NMSE within explicitly named configurations, not prettiest dictionaries.

Reconstruction quality alone does not establish source recovery, semantic uniqueness, or a causal computation mechanism. Fixed-template images are a deliberately limited baseline.
