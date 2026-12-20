# Does a natural query difference recover physical space?

The trained checkpoint aligns both axes on unseen shape–color assignments and off-axis locations. Three fresh initializations retain strong row information and weaker within-row information. Their natural query differences do not consistently access two aligned axes.

![Effective addresses](addresses.png)

## Matched forwards

The four networks use Qwen/Qwen2-VL-7B-Instruct configuration eed13092ef92e448dd6875b2a00151bd3f7db0ac, the same processor, 448 px images, token order, chat template and SDPA. One uses the released weights. Three instantiate the full Hugging Face model directly from configuration on CUDA with torch seeds 2026122201–03, including fresh vision towers, embeddings and language decoders. These are reference library initializations, not the original training run's step zero. Parameters use bfloat16. Preserve float32 rotary frequency buffers. A preliminary whole-model bfloat16 cast failed the exact final-token rotation check and was discarded. Each retained batch passed that check. Runtime and parameter standard deviations are in the model JSON files.

Each model ran 1,728 image–prompt pairs. The native-duality movement set crosses 24 shape–color assignments with 60 offsets and three fixed corner distractors per assignment. The last 96 pairs reuse four axial images per assignment and ask about the first stationary distractor instead. Separately, 48 grids have four different referents per image. All 1,728 trained answers rank first among six colors. Grid baseline logits match the earlier run exactly. Batched moving-object Q and K differ from prior single-image caches by relative norms 0.00426 and 0.00069. No outcome filtering, model edits or answer-based fitting.

## Coordinates and fits

Let p be displacement in merged patches, positive y down. For each of 48 layer–KV groups in zero-based L16–27, average the last prompt token Q across its seven query heads. Apply its fixed rotary transform in float32 or higher precision. Pool post-rotation K over the moved object's fractional coverage, including inverse square-root head scaling. Stack groups into 6,144 entries. In each of eight source assignments take the difference of queries at +3 and −3 patches along one physical axis with the other coordinate zero. Average these signed secants divided by six to define the two columns of U.

$$
a_I(p)=U^\top k_I(p)/48.
$$

This is an equal-head mean score contrast on the moving object across renders. It is not a spatial map of all background keys in a single image. The two signs and axis order follow the physical moves. The main test excludes all 12 axial positions and uses the 16 remaining identity assignments. Hence 768 evaluations share 16 contexts. Each shape has two colors in the source set and four in the receiver set. The other two folds rotate which colors are sources. Objects, shapes and colors individually recur. Held-out positions are excluded from direction construction, not known to be absent from pretraining.

For relative geometry subtract each receiver assignment's mean over the 48 evaluated positions. Report pooled Pearson correlations, quadrant sign agreement and unsigned angular error. Fit only one nonnegative scalar on the source cardinal set for relative R². Absolute R² uses the mean offset of the source cardinal set instead of centering each receiver. The optional affine_r2 diagnostic also allows a fitted two-by-two linear remapping. Confidence intervals for correlations resample receiver assignments 1,000 times with axes fixed. This does not account for model seed or source-set variation. Off-axis positivity uses 16 non-axial finite-difference anchors per receiver with all endpoints off the axes.

| Natural movement axes | X r | Y r | Relative R² | Median angle | Quadrants | Positive local pairing |
|---|---:|---:|---:|---:|---:|---:|
| Trained | .974 | .979 | .951 | 6.15° | 100% | 88.3% |
| Init 1 | .041 | .158 | .000 | 91.32° | 23.6% | 10.9% |
| Init 2 | −.016 | .819 | .168 | 48.52° | 43.8% | 23.8% |
| Init 3 | −.060 | .871 | .157 | 53.11° | 45.7% | 15.6% |

For trained weights the source-only origin gives R² .902. The smaller-to-larger singular value ratio of the best linear fit from physical coordinates to natural addresses is .909 versus .066, .0028 and .0010 at initialization. This measures the two-axis linear trend, not the intrinsic dimension of K. The three source splits give trained X/Y correlations (.974,.979), (.973,.977), (.978,.977).

## Alternative readers

- Same-image Q axes average horizontal-minus-center and vertical-minus-center differences on the independent 48 grids. Correct signs by quadrant and divide by physical displacement. This controls for a changing image and uses balanced shape assignments. The reverse transfer from movement to grid keys uses per-image centering.
- Four-point, axial and all-site ridge projections use 4, 12 and 60 training positions respectively. All-site sees every position on other assignments. The K-only dual uses symmetric secants at radii 1, 3 and 5 to fit identity responses. Fit jointly over 6,144 channels with penalty 0.01 times the mean squared observation norm. The same four-position calibration is used for R² across methods.
- Random axes use orthonormal Gaussian pairs. The figure uses a fixed pair. The summary includes a further 256 pairs. Cross pairs the trained K with init 1 Q axes and each random K with trained Q axes, without basis alignment. Random site codes in random_sites.json use one arbitrary shared Gaussian vector per site at equal ambient dimension.
- The pre-rotation diagnostic repeats the fit with Q and K before the current layer rotation. All previous layers still use positional encoding. The row check fits X on the six horizontal sites at y=0, then removes each test row's mean separately. This uses knowledge of row membership and diagnoses information, not stand-alone coordinate recovery.

The four-point K probe yields (.978,.978) after training and (.152,.994), (.120,.993), (.092,.994) before training. For a separate horizontal-only fit, within-row X correlations reach .937–.947 at initialization despite pooled X near .061. After assignment centering, just 1.38–1.49% of the random K variation remains within rows compared with 49.48% for the checkpoint. The source of this asymmetry has not been isolated. Row-major order, causal attention and positional coding are potential contributors.

![Layer correlations](layers.png)

The checkpoint's same-image query transfer yields (.966,.963). Asking about a stationary distractor while moving the original object yields (−.955,−.646). Mean diagonal gain over all 25 movement anchors changes from +.01370 to −.00119. Negative correlation at low amplitude is not evidence of a causal suppression mechanism. The experiment identifies a checkpoint difference, not a training phase, necessary algorithm or literal two-coordinate implementation. One checkpoint and three initializations limit generalization.

## Reproduction

Requires the balanced-key-fields rotary table, native-duality caches for replication checks, and a configured Modal profile. The collection stage skips existing files under output/binding_circuit/address-alignment. Use an empty cache for a fresh run. Geometry maps include the axial sites for visual context. Metrics use off-axis sites only except where specified.

```bash
export PYTHONPATH=.
.venv/bin/modal run experiments/visual_binding/geometry/address_alignment.py::collect
.venv/bin/python -m experiments.visual_binding.geometry.analyze_address_alignment
.venv/bin/python -m experiments.visual_binding.geometry.plot_address_alignment
.venv/bin/python -m pytest -q experiments/visual_binding/tests/test_address_alignment.py
```
