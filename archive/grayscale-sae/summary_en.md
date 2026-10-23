# Grayscale SAE experiment: better reconstruction need not recover the generating factors more faithfully

Translated from the original summary on 2026-10-20. Results and validation statements below describe the archived experiment; no experiments were rerun for this translation.

## Experiment status

The study completed 100 primary training runs and 30 checks with four times the training budget. Each configuration used five initialization seeds. Deliverables include an English report, seven figures, all selected model checkpoints, data, training curves, and reproduction scripts.

Images consist of six fixed, nonoverlapping templates with unit L2 norm. Each template appears independently with probability 0.3; its amplitude, when present, is uniform on [0.5, 1]. A lossless six-dimensional PCA representation ensures that the original representation loses no information and that arbitrary rescaling does not change the error metric. This experiment does not study genuine binding or superposition caused by insufficient capacity. It first examines which dictionary an SAE learns.

## Main results

At most two latents are active per example ($k=2$), with 32,000 training steps:

| Dictionary width N | Reconstruction NMSE (lower is better) | Template-direction recovery (higher is better) | Single-latent editing NMSE (lower is better) |
| ---: | ---: | ---: | ---: |
| 12 | 0.0901 ± 0.0094 | 0.9595 ± 0.0105 | 0.2142 ± 0.0224 |
| 24 | 0.0548 ± 0.0040 | 0.9722 ± 0.0227 | 0.2600 ± 0.0314 |
| 48 | 0.0415 ± 0.0025 | 0.9201 ± 0.0287 | 0.3665 ± 0.0402 |

Values are means ± sample standard deviations over five initializations, not uncertainty across datasets.

Increasing N from 12 to 48 reduces reconstruction error by approximately 54% while increasing single-latent editing error by approximately 71%. Comparisons for all five seed indices show the same direction of change. Actual mean L0 equals 2 at both endpoints, so the result is not explained simply by activating more latents.

The editing task sets one shape's amplitude to 0.75 while leaving the others unchanged. A calibration set selects the latent and its optimal nonnegative constant overwrite value; test-time editing does not use the target image's code. The intervention preserves the original SAE reconstruction residual. Editing NMSE is normalized by the no-edit error: 0 is perfect, and 1 is as poor as making no edit.

![Comparison at a fixed sparsity budget](figures/02_fixed_budget.png)

## Beyond reconstruction metrics

**A decoder write direction close to the true template does not imply that the encoder reliably uses it when the shape is present.**

For N=24 and k=2, average direction recovery reaches 0.972, yet each shape's best-aligned latent is inactive on an average of 61.2% of examples containing that shape. This does not establish that the shape information disappears: the SAE may reconstruct it using other combinations of directions.

The representative model in the figure uses the median-reconstruction-error seed for its configuration, rather than a seed selected for a conspicuous failure. In this model, a direction with cosine similarity of approximately 0.996 to the horizontal-bar template is used less often as more other shapes are added.

![Direction alignment versus detection](figures/06_detection.png)

Inspecting the image template associated with an SAE feature is therefore only a first step. Its activation must also be checked for correspondence with the factor, and changing its coefficient must be tested against the intended edit.

## Validation and robustness checks

- Increasing training from 8,000 to 32,000 steps preserves the main phenomenon. Wider dictionaries are still improving near the end, so no global-optimality claim is made.
- The planned editor used regression-based calibration. An additional, stronger editor directly optimizes the overwrite constant; the table reports this version. The original plan and post-hoc robustness analyses are distinguished.
- Changing the target amplitude to 0 (deletion), 0.55, or 0.95 preserves the ordering of editing errors for N=12, 24, and 48.
- Joint editing with three directions improves results. Failure of a single feature does not imply that the entire dictionary cannot support editing.
- Linear factor readout and true-direction edits in the original representation achieve numerical precision, confirming that PCA did not discard the relevant information.
- Checks cover lossless PCA, template orthogonality, isometry of pixel and latent errors, and residual preservation. Independently recomputed pixel editing errors for 26 configurations differ from reported metrics by less than 3.1 × 10⁻⁷.

## Limits of the conclusion

This trained example shows that **better reconstruction at the same TopK budget does not guarantee better single-coordinate interventions**. It does not establish that all SAEs behave this way or that larger dictionaries are always worse: widening from N=6 to N=12 improves both reconstruction and editing in the primary sweep.

The experiment uses one simplified TopK recipe, one data split, and fixed spatial templates. Its conclusions concern a specified single-latent overwrite editor, not an upper bound on arbitrary nonlinear editors. The original summary suggested checking independent data and another sparsity mechanism before introducing position changes or object binding; this is a historical suggestion, not a constraint on the current project.

See the [full report](report_en.html) for methods, all configurations, and limitations.
