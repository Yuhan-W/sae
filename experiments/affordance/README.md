# Q4 · Can a model tell whether an arm can reach a button?

A telescoping arm can reach the center of a button when its length equals or exceeds the pin-to-button distance. Lengthening the arm and moving the button inward can produce the same change in reach. Changing the button's bearing or rotating the arm can alter the image while leaving reach unchanged. Which of these distinctions does the model preserve?

**[New diagnostic · Distance and bearing](results/2026-12-17-distance-bearing/README.md)**

With the same 16 px displacement, the frozen arm-trained readout changed by 13.32 px RMS for a radial move and 6.91 px for a turn. In a separate set of scenes, the small turn induced by holding the horizontal offset fixed reduced average change error. After averaging the two option orders, the single tested question favored “No” on all 7,440 nonblank images. Both panels are diagnostic. Neither official test was opened.

[![Distance and bearing contrasts in two new panels](results/2026-12-17-distance-bearing/results.png)](results/2026-12-17-distance-bearing/README.md)

**[Earlier paired transfer results](results/2026-12-17-phase1/README.md).** With Qwen2-VL-7B-Instruct, a linear readout tracked some of the change across edit families. Doubling the training set improved both directions on each of two new diagnostic blocks. Large responses to equal-margin edits persisted. Neither official test split was scored. No intervention branch was selected.

[![Transfer and drift for the two training sizes](results/2026-12-17-phase1/transfer.png)](results/2026-12-17-phase1/README.md)

## Evidence by question

| Question | What to read |
|---|---|
| What changes and what stays fixed? | [Stimuli, hypotheses and decision rules](../../docs/experiments/2026-12-07-q4-affordance.md) |
| Can the model answer the question directly? | [Behavior and prompt repair](../../docs/results/2026-12-08-q4-behavior-phase0.md) · [Answer-order analysis](../../docs/results/2026-12-08-q4-order-debias.md) |
| Why can perfect AUC leave a check unresolved? | [Development calibration](../../docs/results/2026-12-09-q4-phase0c-dev.md) · [Unadopted proposal](../../docs/experiments/2026-12-14-q4-gate-inference-amendment.md) |
| Can we read out the signed reach margin? | [Training and development](results/2026-12-17-phase1/report.md) · [Site grid](results/2026-12-17-phase1/site_grid.csv) |
| Did extra training help? | [Matched comparison, corrected draft](results/2026-12-17-phase1/pilot/report.md) · [Drift recurrence](results/2026-12-17-phase1/pilot/drift/report.md) |
| How much does direction matter at the same displacement? | [Distance and bearing](results/2026-12-17-distance-bearing/README.md) · [Design diagram](results/2026-12-17-distance-bearing/geometry.png) · [Option orders](results/2026-12-17-distance-bearing/prompt_trace.json) |
| What can I reproduce? | [Transfer and training size](phase1/README.md) · [Distance and bearing](polar/README.md) · [Run metadata](results/2026-12-17-distance-bearing/metrics.json) |

## Check the data in this branch

From the repository root, use Python 3.10 or newer. The first command uses only the standard library. The second uses NumPy, SciPy and Pillow. The test suite also needs threadpoolctl and pytest. The plotting command also needs Matplotlib. No model, GPU or private files are needed for these commands.

```sh
python -m experiments.affordance.verify_phase1
python -m experiments.affordance.polar.verify
python -m pytest -q experiments/affordance
python -m experiments.affordance.plot_phase1 transfer.png
```

The tests use synthetic scores, numerical layouts and temporary train/dev images. The historical data hashes, model weights and server archives are distinct from these fixtures. The [figure and checks](results/2026-12-17-phase1/README.md#review-and-provenance) refer to the recorded study. Running the checks adds no observations.

## Stimuli and behavior

The [generator](dataset.py) produces 448 px RGB scenes and grayscale masks for the arm, button and base. Each group contains a reference, four active edits, two equal-margin controls and four hybrid configurations. The seven primary images exclude the hybrids. The manifest records geometry, label balance, pair tables, render checks and file hashes. A separate train/dev rendering can be made with

```sh
python -m experiments.affordance.dataset --output data/affordance/train-dev-demo --splits train,dev
```

A partial rendering has a different manifest ID from the original full v1 archive. The higher-salience S1 variant failed its overlap and visible-mask checks. The behavior analysis retained S0. The supplementary [rendering comparison](results/2026-12-17-phase1/pilot/rendering.md) separates decoded pixels from PNG encoding differences.

[Behavior scoring](behavior.py) provides `score`, `pilot`, `probes`, `descriptions` and `describe`. [Phase 0](phase0.py) implements the initial summaries, [Phase 0b](pilot0b.py) ranks the prompt variants, and [debiasing](debias.py) pairs the two answer orders. [Phase 0c](gate0c.py) computes the development floors. Its [coverage study](coverage0c.py) includes a proposed second method whose placeholder run has no authority to make test decisions. Use `--help` on the corresponding Python module for argument details.

The original server runs used the v1 archive, a pinned model and separate verified allocations. This branch omits machine-specific launchers, private review packets and runtime data.
