# Building a localized visual response across Laplace cutoffs

[Score fields](scores.pdf) · [Localization](localization.pdf) · [Shape](shape.pdf) · [Attention fields](attention.pdf) · [Probability controls](probability.pdf) · [Estimates](summary.json)

## Findings

The shared response separates the four candidates well before its maximum consistently lands on the target. At full rank the shared response alone ranks the requested window first in 97.7% of Qwen2-VL and 85.4% of LLaVA trials. Its global peak receives only 14.1% and 6.8% target credit. Scene-specific scores supply 83.4% and 91.4% of the full target-minus-surround gap. Adding the shared field to the scene-specific field increases full-rank peak credit by 51.0 and 13.7 percentage points, respectively.

The scene-specific response already falls off relatively steeply at low rank. Its strength grows substantially. The combined field's relative falloff rises from .279 to .353 in Qwen and .117 to .449 in LLaVA from rank 8 to 128. Peak credit need not grow monotonically. The standalone scene-specific map can have a strong local peak and a larger peak elsewhere.

## Protocol

Reuse the first 96 fixed-image referent switches, seed 2026122401, with identical positions and target labels checked across models. Each of 24 layouts has four cyclic assignments and each image has four prompts. Use all 384 prompt targets, independent of baseline correctness. Qwen2-VL uses zero-based layers 16–27 with 48 KV groups and 336 query heads. LLaVA-1.5 uses layers 20–31 with 384 groups and heads.

Fit each group's generalized Laplace basis B from the existing eight movement donors. Sort by increasing roughness and retain k columns. Apply the G-orthogonal projection q_k = B_k B_kᵀ G q to the actual last-token post-rotation query, with no rescaling. Use the same projection for all fields. At image I the shared operator M is the mean scaled K over the 92 images outside its layout. The scene-specific operator is F_I − M. It includes spatial layout, identity, background and sampling effects. These conditional estimates depend on the image ensemble. The common basis comes from separate movement data. The observed Q itself already contains image information.

The score panels average scaled logits across heads and remove both spatial and within-image prompt means. The projected score is exactly additive before rounding. The probability panels use uncentered Q and softmax over visual patches per head before averaging. Prompt effect subtracts the four-prompt mean probability. Standalone probabilities do not add. In the fixed-baseline control the untruncated original per-head mean logits across prompts are added to each projected prompt contrast before softmax. These are conditional visual probabilities, excluding text competition and value readout. All analyses are cached reconstructions with the original Q held fixed. They cannot establish causal effects on model outputs.

## Spatial measurements

All windows use the original 448 px canvas. Area-weighted 56 px squares around object centers agree with the four touched patches in Qwen and allow fractional LLaVA patch overlap. The surround is the rest of the centered 112 px square. A 48 × 48 common grid represents patch boundaries on both native grids exactly, with constant density inside each patch. The 224 px crops align to the target with no wrapping. Color limits are shared across cutoffs and components within each model and observable.

Object choice compares mean scores in four windows. Peak credit measures the area fraction of the globally winning patch in the target window. This avoids an arbitrary tie rule for patches straddling a window edge. Relative falloff is the pooled gap divided by pooled target response. It can be unstable for weak responses. Target mass is a percentage of conditional visual probability. Density contrast in the attention atlas is in units of uniform patch probability. All localization metrics are computed on individual full fields before averaging.

Intervals are pointwise 95% percentiles of 5,000 paired layout resamples, seed 20261229. They condition on the fitted bases and leave-layout-out means. They exclude model, fit and reference-estimation uncertainty. The JSON reports cutoffs along the first axis and components along the second when applicable. Changes use cutoff 8 as reference. Each layout archive contains layout means and aligned maps. The larger local model archives store image × cutoff × component × observable × prompt × patch, with score and probability as observables. Fixed-baseline probabilities omit the observable axis.

## Reproduction

From the repository root with the original Qwen functional-geometry and tmp/llava caches and the local visualization package available, run

```sh
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python -m experiments.visual_binding.spectral.localization
PYTHONPATH="$HOME/.codex/skills/data-visualization/scripts:." .venv/bin/python -m experiments.visual_binding.spectral.plot_localization
```

Checks cover full-rank Q reconstruction, per-head logit additivity, probability normalization, recovery of cached visual mass with original text log partition, full-rank agreement of fixed and original combined probabilities, and agreement of target crop centers with tabulated averages. The largest absolute per-head score discrepancy was below 5e-12 and maximum visual mass error below 2.2e-6.
