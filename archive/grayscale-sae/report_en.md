# Dictionary Width and Single-Feature Editing in TopK SAEs

## A Controlled Experiment with Six Grayscale Image Generators

**Experimental report · 22 September 2026**  
**Scope:** 100 primary runs and 30 longer-budget runs; six known image generators; lossless six-dimensional PCA; five initialization seeds per configuration.

### Abstract

We tested whether improved sparse reconstruction implies better recovery of the image-generating factors and more selective feature-based interventions. Images were linear combinations of six disjoint grayscale templates with independently sampled presence and amplitude. A lossless orthonormal PCA representation removed information loss and latent-metric distortion as explanations. We trained nonnegative TopK sparse autoencoders (SAEs) across four dictionary widths and five activation budgets, then evaluated reconstruction, source-direction alignment, and calibrated interventions on independent data.

At a fixed TopK budget of two, increasing dictionary width from 12 to 48 reduced held-out normalized reconstruction error from **0.0901 to 0.0415** after 32,000 training steps, a **53.9% reduction**. However, error from the calibration-optimal single-latent overwrite increased from **0.2142 to 0.3665**, or **71.1%**. The direction of both changes held for all five seed-index comparisons. Template-like decoder columns could also be inactive when their corresponding generator was present. These results show a dissociation between reconstruction, dictionary geometry, and usability of an individual SAE coordinate in this controlled setting. They do not establish a universal tradeoff or a failure of unrestricted SAE-based editing.

![Main result](figures/02_fixed_budget.png)

### 1. Research question and rationale

The central question was not whether a linear latent space can reconstruct these images: exact reconstruction is known to be possible. Instead, we asked **which dictionary and coefficient-use patterns a trained SAE selects**, and whether good reconstruction is a reliable proxy for source recovery and selective editing.

The setup deliberately excludes nonlinear visual encoding, object motion, semantic ambiguity, and genuine dimension-limited superposition. This makes it a diagnostic baseline. The mathematical existence of a source-aligned solution does not establish that the training objective or optimizer selects it.

### 2. Data and representation

Each 32×32 image is `x = Σᵢ aᵢ gᵢ`, for six nonoverlapping unit-L2 templates. The templates depict a horizontal bar, vertical bar, ring, cross, diagonal, and small block. Each coefficient independently equals zero with probability 0.7; otherwise it is uniform on [0.5, 1]. The population mean coefficient is 0.225 and its variance is approximately 0.124375. Every source combination has nonzero probability. The test set contains an average of 1.7987 active generators per image.

Independent fixed datasets contain 65,536 training, 8,192 validation, 8,192 calibration, and 32,768 test images. Validation selects checkpoints; calibration selects editing rules; the test set is used only for evaluation. All seeds share these datasets. Reported standard deviations therefore measure initialization variability, not uncertainty across independently generated datasets. Evaluation is in distribution; no compositional out-of-distribution generalization is claimed.

![Data](figures/01_data.png)

We compute PCA from the training coefficients. With orthonormal rendering matrix P and PCA rotation Q, `h = (a − μ)Q`; the pixel decoder is `x = P(Qh + μ)` in column-vector notation. All six dimensions are retained. This coefficient-space computation is equivalent to pixel-space PCA within the signal span, without materializing every training image. PCA reconstruction maximum absolute error was below 10⁻⁶. Latent squared error equals pixel summed squared error. Because the population covariance is isotropic, PCA axes have no privileged source meaning; empirical covariance fixes a reproducible rotation.

### 3. SAE training and controls

The SAE uses `z = TopK(ReLU(E(h − b_d) + b_e))` and `h_hat = Dz + b_d`. Decoder columns are normalized to unit length, and their gradients are projected onto the tangent space before Adam updates. Decoder directions start isotropically; the encoder is initialized as their transpose. Biases start at zero. Encoder and decoder weights are subsequently independent. There is no auxiliary loss, dead-latent resampling, or source-informed initialization.

The primary grid is N ∈ {6, 12, 24, 48} and k ∈ {1, 2, 3, 4, 6}, with five seeds each. Training uses 8,000 steps, batch size 256, Adam (β₁=0.9, β₂=0.999), and learning rate 0.001 for the first 80% of steps, followed by linear decay to 0.00005. Batches sample with replacement from the fixed training pool. The same sample-index stream is used across configurations. Checkpoints are evaluated every 500 steps and selected by validation MSE. TopK sets an upper bound: zeroed ReLU entries can yield an actual L0 below k.

After the primary sweep, N ∈ {12, 24, 48} at k ∈ {2, 3} were rerun for 32,000 steps with the same initialization and sample stream, but a correspondingly longer learning-rate schedule. These 30 runs are reported separately. They were selected to audit the fixed-budget width comparison and the nearby k=3 regime, not to replace unfavorable primary results.

**Attainable controls.** A calibrated linear readout of the raw six-dimensional representation recovers source amplitudes to numerical precision. Oracle source-direction interventions are exact. A source-aligned TopK code is another feasible reference: at k=2 its test reconstruction NMSE is 0.1883 with actual L0 ≈1.462, while the trained extended SAEs obtain 0.0901–0.0415 with actual L0 ≈1.99–2.00. Thus the source-aligned reference is not a matched-actual-L0 optimum and must not be called a lower bound.

### 4. Evaluation and intervention definitions

**Reconstruction NMSE:** mean squared latent-vector error divided by mean squared distance from the training mean. A mean predictor has NMSE approximately 1; zero denotes exact reconstruction. Pixel MSE is also retained in the raw CSVs.

**Source recovery:** optimal one-to-one matching of the six true source directions to active decoder columns, averaged absolute cosine. Values near 1 indicate alignment up to sign. Decoder columns active on fewer than 0.01% of test examples are excluded from matching. This activity filter is an evaluation definition and is not used to tune training. Opposite-sign features can encode absence or contrast; alignment alone does not identify an object-presence detector.

**Predeclared single-latent editor:** for each source, regress each latent activation on that source amplitude using calibration data. Predict its nonnegative activation at target amplitude 0.75, overwrite that one coefficient, and choose the latent with lowest calibration full-image edit error. Freeze this choice for test. No target-image encoding is used.

**Stronger post-sweep audit:** remove the conditional-linear-regression assumption and choose the best nonnegative constant overwrite for each candidate latent directly by calibration edit MSE. If cⱼ is that decoder column in source coordinates, the optimum is `tⱼ = max(0, mean(zⱼ) + cᵢⱼ·mean(a_target − aᵢ)/||cⱼ||²)`. The latent with lowest calibration error is selected. We emphasize this audit in the main figures because it gives the SAE a more favorable single-coordinate intervention. It remains restricted to one fixed latent and one constant overwrite per source/target; it is not an optimum over arbitrary nonlinear editors.

Both editors retain the original reconstruction residual: `h′ = h + D(z′ − z)`. TopK is not reapplied after editing. The target is rendered exactly with only one source amplitude changed. Edit NMSE is pixel summed squared error relative to this target, normalized by the error of making no edit, then averaged equally across six sources. **0 is perfect; 1 matches the no-edit error; values above 1 are worse.** Target-factor error and other-factor error are reported separately. The displayed images clip negative grayscale values for visualization only; metrics are computed on unclipped outputs.

**Additional controls:** a geometry-only edit projects the true source direction onto the best decoder column and is supplied the true current amplitude. Its error is analytically determined by alignment; it is not independent causal evidence. A supervised group editor selects up to three decoder columns by orthogonal matching pursuit, learns a source readout from those activations, and edits along their joint direction. It may require signed coefficient changes and is not evidence for a single recovered coordinate.

### 5. Results

#### 5.1 Wider dictionaries improved reconstruction but worsened fixed-coordinate editing at k=2

Extended runs, mean ± sample SD over five initializations:

| N | k | Reconstruction NMSE | Actual L0 | Source recovery | Optimal-overwrite edit NMSE |
|---:|---:|---:|---:|---:|---:|
| 12 | 2 | 0.0901 ± 0.0094 | 2.0000 ± 0.0000 | 0.9595 ± 0.0105 | 0.2142 ± 0.0224 |
| 24 | 2 | 0.0548 ± 0.0040 | 1.9898 ± 0.0083 | 0.9722 ± 0.0227 | 0.2600 ± 0.0314 |
| 48 | 2 | 0.0415 ± 0.0025 | 2.0000 ± 0.0000 | 0.9201 ± 0.0287 | 0.3665 ± 0.0402 |


The 12-to-48 width comparison has nearly identical actual L0 (2.000). Reconstruction improved in every seed-index comparison, while edit NMSE worsened in every comparison. With N=48, mean target-factor and collateral edit errors were 0.2718 and 0.0947, versus 0.1512 and 0.0630 for N=12. The regression-based predeclared editor gives the same qualitative ordering, with errors 0.3169, 0.5737, and 0.7203.

This is not a monotonic law across all widths: in the primary sweep, expanding N=6 to N=12 at k=2 improved both reconstruction and editing. The result is a concrete counterexample to using reconstruction alone as a feature-quality proxy, not a claim that larger dictionaries are generally worse.

#### 5.2 A good write direction did not guarantee a dependable readout

At N=24, k=2, source recovery was 0.9722, yet the best aligned feature was inactive on an average of 61.2% of examples in which its source was present. The corresponding rates for N=12 and N=48 were 38.1% and 74.5%. These averages refer specifically to best-aligned columns; they need not be the columns selected by the editing calibration. All best-aligned columns in these extended k=2 comparisons have positive source orientation.

![Decoder dictionaries](figures/04_dictionaries.png)

Each dictionary example is the median-NMSE seed for its configuration. Source-matching rows select the best active direction per source; the next row shows high-contribution-energy columns not already selected. Many of the latter combine multiple signed image templates. Because sources are spatially disjoint and the pixel decoder is linear, these are directly inspectable template combinations rather than arbitrary semantic labels.

![Activation specificity](figures/06_detection.png)

The scatter plot and conditional activation curve illustrate context-dependent coefficient use. Under TopK competition, a column that draws one recognizable template need not be used whenever that template is present. This is a descriptive account of the observed encoder behavior, not a demonstrated unique causal explanation for every error.

#### 5.3 Group and oracle controls limit the interpretation

For extended N=12,24,48 at k=2, the up-to-three-direction editor obtained edit NMSE 0.1380, 0.2043, and 0.2390. It improves on a single-coordinate overwrite, but does not match the exact raw-space source-direction control. Allowing a richer readout or more directions may improve it further. Information was not lost in the underlying PCA representation.

![Image edits](figures/05_edits.png)

Rows are chosen by a deterministic rule: the first test example among the first 128 with specified object count and target presence, rather than by largest failure. The exact target changes only the top-left horizontal bar. Template amplitude refers to the coefficient of a unit-L2 template, not its maximum pixel value.

#### 5.4 The effect survived alternative target amplitudes

Calibration-optimal single-coordinate edit NMSE at k=2, 32,000 steps:

| Target amplitude | N=12 | N=24 | N=48 |
|---:|---:|---:|---:|
| 0.00 | 0.433 ± 0.045 | 0.656 ± 0.025 | 0.781 ± 0.026 |
| 0.55 | 0.314 ± 0.030 | 0.411 ± 0.025 | 0.524 ± 0.032 |
| 0.75 | 0.214 ± 0.022 | 0.260 ± 0.031 | 0.367 ± 0.040 |
| 0.95 | 0.162 ± 0.020 | 0.181 ± 0.035 | 0.284 ± 0.045 |


Target 0 removes the source; 0.55, 0.75, and 0.95 lie within the active-amplitude support. The width ordering is the same at all four targets. Each target is calibrated separately without test-target access. This audit was added after the primary sweep and is reported as robustness analysis, not as a preregistered endpoint.

#### 5.5 Training-budget checks and the complete sweep

The central width effect persists at four times the original training budget. Some wider models still improve late: from step 24,000 to 32,000, average validation MSE falls by approximately 0.5%, 1.2%, and 4.0% for N=12,24,48 at k=2. Thus the runs provide a finite-budget result, not proof of a global optimum or full convergence. No auxiliary dead-latent recovery was used; average dead counts at these configurations are 0.4, 0.6, and 2.0.

![Training and density](figures/07_training.png)

![Full sweep](figures/03_sweep.png)

Primary grid, 8,000 steps; mean ± SD:

| N | k | Reconstruction NMSE | Source recovery | Optimal-overwrite edit NMSE |
|---:|---:|---:|---:|---:|
| 6 | 1 | 0.3796 ± 0.0071 | 0.4071 ± 0.0418 | 2.6519 ± 0.3330 |
| 6 | 2 | 0.1437 ± 0.0004 | 0.6794 ± 0.0026 | 0.8558 ± 0.0083 |
| 6 | 3 | 0.0383 ± 0.0001 | 0.8437 ± 0.0591 | 0.4184 ± 0.1587 |
| 6 | 4 | 0.0060 ± 0.0010 | 0.9145 ± 0.0710 | 0.2277 ± 0.1904 |
| 6 | 6 | 0.0000 ± 0.0000 | 0.7462 ± 0.0853 | 0.6677 ± 0.1960 |
| 12 | 1 | 0.2339 ± 0.0101 | 0.3983 ± 0.0509 | 1.7745 ± 0.1284 |
| 12 | 2 | 0.0928 ± 0.0126 | 0.9492 ± 0.0467 | 0.2309 ± 0.0793 |
| 12 | 3 | 0.0239 ± 0.0035 | 0.9852 ± 0.0091 | 0.0965 ± 0.0320 |
| 12 | 4 | 0.0038 ± 0.0017 | 0.8912 ± 0.0330 | 0.2310 ± 0.0639 |
| 12 | 6 | 0.0000 ± 0.0000 | 0.8150 ± 0.0710 | 0.4240 ± 0.1529 |
| 24 | 1 | 0.1228 ± 0.0086 | 0.4753 ± 0.0787 | 1.0328 ± 0.0539 |
| 24 | 2 | 0.0579 ± 0.0055 | 0.9697 ± 0.0227 | 0.2632 ± 0.0321 |
| 24 | 3 | 0.0246 ± 0.0046 | 0.9191 ± 0.0488 | 0.3033 ± 0.0949 |
| 24 | 4 | 0.0079 ± 0.0025 | 0.8754 ± 0.0228 | 0.3236 ± 0.0503 |
| 24 | 6 | 0.0001 ± 0.0001 | 0.8117 ± 0.0843 | 0.4185 ± 0.1553 |
| 48 | 1 | 0.0820 ± 0.0114 | 0.9702 ± 0.0291 | 0.3249 ± 0.0462 |
| 48 | 2 | 0.0465 ± 0.0016 | 0.9030 ± 0.0275 | 0.3860 ± 0.0409 |
| 48 | 3 | 0.0260 ± 0.0010 | 0.8561 ± 0.0224 | 0.4373 ± 0.0329 |
| 48 | 4 | 0.0174 ± 0.0021 | 0.8580 ± 0.0171 | 0.4218 ± 0.0429 |
| 48 | 6 | 0.0045 ± 0.0022 | 0.8644 ± 0.0436 | 0.4040 ± 0.0771 |


At k=6, near-perfect reconstruction can coexist with mixed directions because the budget no longer forces use of the generating axes. This is an expected non-identifiability control, not the main empirical discovery. Wider high-k models were less optimized within 8,000 steps and should not be used to rank asymptotic capacity.

All longer-budget results:

| N | k | Reconstruction NMSE | Source recovery | Optimal-overwrite edit NMSE |
|---:|---:|---:|---:|---:|
| 12 | 2 | 0.0901 ± 0.0094 | 0.9595 ± 0.0105 | 0.2142 ± 0.0224 |
| 12 | 3 | 0.0237 ± 0.0036 | 0.9867 ± 0.0084 | 0.0930 ± 0.0283 |
| 24 | 2 | 0.0548 ± 0.0040 | 0.9722 ± 0.0227 | 0.2600 ± 0.0314 |
| 24 | 3 | 0.0210 ± 0.0036 | 0.9521 ± 0.0354 | 0.2498 ± 0.0831 |
| 48 | 2 | 0.0415 ± 0.0025 | 0.9201 ± 0.0287 | 0.3665 ± 0.0402 |
| 48 | 3 | 0.0233 ± 0.0008 | 0.8648 ± 0.0381 | 0.4317 ± 0.0502 |


### 6. Interpretation and limits

**Supported conclusion.** In this fixed-template, losslessly encoded toy distribution, trained TopK SAEs can improve reconstruction at the same activation budget while becoming less useful as individual feature coordinates for a specified intervention. Decoder alignment and encoder selectivity must be evaluated separately.

**What was not established.** We did not test object binding, multimodal processing, nonlinear image manifolds, language-model features, or genuine superposition caused by insufficient representation dimension. We did not prove uniqueness of the source dictionary, show an inherent impossibility of SAE editing, or compare all SAE architectures. The two single-coordinate editors are specified operational tests, not exhaustive causal identification procedures. The group editor has greater supervision and capacity and is not a like-for-like single-feature comparison.

Other limitations include a single data-generation seed per split, five initialization seeds, one appearance probability, fixed disjoint templates, and one simplified TopK training recipe. Nonnegative latents can still have signed decoder templates. Source matching allows sign flips, whereas semantic presence detection may not. No pixels outside the known template span can be produced by the linear decoder, so this experiment cannot study spatial artifacts outside that span. Visual shape labels add interpretability for the human reader, but training is mathematically an experiment on six source coefficients.

**Next experiment.** Before introducing binding, test whether this dissociation survives a second independently generated dataset and a different sparse-coding mechanism (e.g. an L1 or threshold-based SAE), matched on actual L0 and reconstruction quality. Then add position variation while retaining exact rendering-based intervention targets. That separates a TopK-specific effect from a broader limitation of using reconstruction to select explanatory features.

### 7. Reproducibility and verification

The deliverable includes training and analysis code, frozen environment versions, all 130 selected checkpoints, fixed datasets, per-run metrics, per-source edits, learning curves, and all plotted figures as PNG/SVG. Training was CPU/float32 with one PyTorch thread and deterministic operations. The primary sweep took approximately 88 seconds of measured script training/evaluation time; the longer sweep approximately 105 seconds, excluding dependency setup, supplementary audits, and figure/report generation.

Numerical checks verify template orthonormality, lossless PCA inversion, latent-to-pixel error isometry, and agreement between direct residual-preserving interventions and the coefficient-space evaluation shortcut. The maximum pixel intervention discrepancy across all runs was approximately 1.2×10⁻⁷. Raw-space source readout error was at numerical precision. Seeds were not discarded because of low recovery or dead features.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.lock.txt
python code/experiment.py --out .
python code/experiment.py --out extended --steps 32000 --widths 12 24 48 --ks 2 3
python code/audit.py . extended
python code/make_report.py
```

The protocol in `code/PROTOCOL.md` was written before the main sweep. The constant-overwrite and target-sensitivity audits were added after inspection of primary results; they do not retrain or select models using test error. Reproduction on other PyTorch/platform versions can change numerical trajectories.

### References and provenance

This is an original toy experiment, not a replication of a published result. The TopK architecture is motivated by [Gao et al., *Scaling and evaluating sparse autoencoders* (2024)](https://arxiv.org/abs/2406.04093); our implementation omits their auxiliary dead-latent training machinery. The conceptual distinction between superposition and basis alignment is discussed in [Elhage et al., *Toy Models of Superposition* (2022)](https://transformer-circuits.pub/2022/toy_model/index.html). These sources motivate the setup; all numerical results above come from the included local runs.
