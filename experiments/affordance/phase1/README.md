# Phase 1 scientific source and reproduction limits

[Results](../results/2026-12-17-phase1/README.md) · [Study design](../../../docs/experiments/2026-12-07-q4-affordance.md) · [Inputs, controls and exclusions](../results/2026-12-17-phase1/protocol.md)

## What a fresh checkout can verify

Run from the repository root using Python 3.10 or newer.

```sh
python -m experiments.affordance.verify_phase1
python -m pytest -q experiments/affordance
python -m experiments.affordance.plot_phase1 transfer.png
```

The first command uses the standard library. It hashes the published sources and CSVs, repeats the six-candidate minimax choice from the 33-site grid, reconstructs dev margin and order scores from the endpoint rows, checks both sets of 200 permutation summaries, and recomputes paired losses, gain counts and conditional sizes. It checks the old-dev comparisons, drift ratios, and arithmetic across 594 pairs. For mirror drift the published group mean and maximum cannot recover the percentile across the two individual endpoints. The checker uses the archived endpoint percentile for that ratio. None of these commands recomputes the null predictions or refits the model from activations.

The local CPU checks used NumPy 2.2.6, SciPy 1.15.3, Pillow 12.3.0, threadpoolctl 3.8.0 and pytest 8.4.2. The figure used Matplotlib 3.10.9. Tests generate only temporary train/dev rasters and synthetic scores. Three reference RGB digests are from the original v1 train scenes. Other tests use numerical layout metadata, including design-only feasibility calculations. They never need official test images, logits or activations.

## Historical computation

The source here records the study run on December 17, 2026. The flat scripts ran from a separate working directory with the repository root as the process working directory. The model and data checks are deliberately strict. Entry points for collection and fitting depend on the original archived inputs. Do not run those entry points in this source directory.

| Order | Computation | Scientific code |
|---|---|---|
| 1 | Verify geometry, render mirror and blank controls, collect pooled visual and text features for 60 train and 30 dev groups | [Scope](capture-scope.md) · [Inputs](phase1_inputs.py) · [Acquisition](phase1_capture.py) · [Reader](phase1_data.py) |
| 2 | Fit source-family ridge readouts, select on dev, refit shuffled triplets and check the centered dual solution | [Specification](fit-scope.md) · [Driver](phase1_analyze.py) · [Ridge and permutations](phase1_fit.py) · [Independent solution](phase1_dual.py) |
| 3 | Assess cues, ordering, blanks, mirroring, conditional precision and training sensitivity | [Diagnostics](phase1_diagnostics.py) · [Behavior](phase1_behavior_controls.py) · [Planning](phase1_planning.py) · [Training](phase1_training.py) · [Drift variants](phase1_drift.py) |
| 4 | Add 60 training and 120 fresh diagnostic groups, compare the old and new decoded rasters | [Prospective plan](pilot-scope.md) · [Geometry](pilot_inputs.py) · [Parity](pilot_audit.py) · [Capture](pilot_capture.py) · [Reader](pilot_data.py) |
| 5 | Freeze both training sizes and the complementary fits before evaluating either diagnostic block | [CPU plan](extension-scope.md) · [Fits](pilot_fit.py) · [Composition plan](halves-scope.md) · [Subsets](pilot_readout.py) · [Scoring](pilot_panel.py) |
| 6 | Examine equal-margin errors using only the archived predictions | [Post hoc plan](pilot-drift-scope.md) · [Paired contrasts](pilot_drift.py) |

The [training sensitivity](training-scope.md), [conditional sizing](planning-scope.md) and [dev drift variants](drift-scope.md) concern the original sample. The [supplemental comparison](../results/2026-12-17-phase1/pilot/analysis-plan.md) uses A and B only for diagnostics. Neither design permits using either official test to select a site or penalty.

## What requires the original archive?

The 19 scientific Python sources in this directory preserve their original bytes. The protocols are historical records of the steps and their timing. The capture, fit and extension plans omit machine setup and reviewer instructions. The [metadata](../results/2026-12-17-phase1/metrics.json) record the original and published hashes for those plans. Test fixtures were adapted to generate planned geometry without a local run directory. The acquisition and fitting checks themselves are unchanged.

The Q4 run used the Qwen2-VL backend at [the archived revision](https://github.com/Yuhan-W/sae/blob/8162bd9a58318c5a157069b3fd5ff5e6acf9f068/experiments/visual_binding/model.py) with source SHA-256 `104b1b57e311223b8b13ee9e6e33da710f173514d278d02d9911ff26efbef419`. The shared file later added Qwen2.5-VL support in [db74918](https://github.com/Yuhan-W/sae/commit/db749185767e31499de7ef24f9c9c0e0ad543a28). The current backend is therefore outside the historical source lock. A different backend needs a separate run identity and verification.

Full replay also needs the original v1 manifest and files, dev judgment shards, tokenizer and processor checks, exact launcher hashes, capture arrays, split markers and frozen coefficients. These are retained outside Git. The historical readout programs will reject mismatched inputs. The repository supplies the scientific implementation and derived tables for inspection. No independent model replication is reported.

The [rendering amendment](../results/2026-12-17-phase1/pilot/rendering.md) records the difference in generator and library versions between the v1 rendering and the supplemental capture. All decoded RGB and mask rasters matched across the verified 990 original and 1,980 new specifications. Their PNG bytes were not interchangeable.
