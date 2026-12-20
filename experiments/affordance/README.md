# Q4 · Can a model tell whether an arm can reach a button?

A telescoping arm can reach a button when its maximum length is at least the distance from the pin to the button center. Lengthening the arm or bringing the button closer increases the reach margin. Turning the button at fixed radius or moving the whole drawing should leave it unchanged. Which distinctions do the model’s image features preserve, and do its answers follow them?

## What changes when the drawing moves?

**[Position and bearing · December 19](results/2026-12-19-position-bearing/README.md)**

We adjusted a linear predictor of reach margin to reduce sensitivity to whole-scene translation. We then froze it and tested it on new drawings. In the image interior, the adjusted predictor retained **95.89%** of the original predictor’s distance response. For a true 32 px change, it recovered 17.32 px compared with the original 18.06 px. Moving the entire drawing vertically still changed the adjusted prediction by **12.28 px RMS** even though the true margin stayed constant.

Retention fell to **87.64%** with the pin above center and the button even higher. Turning the ray from upward to downward affected the two predictors differently when the pin was fixed. When the reference button was fixed, both responses fell by similar amounts.

[![One drawing with a fixed pin, a fixed reference button and a fixed pin near a lateral edge. All twelve examples have the same reach margin.](results/2026-12-19-position-bearing/anchors.png)](results/2026-12-19-position-bearing/README.md)

**[Whole-scene translation · December 17–18](results/2026-12-18-joint-validation/README.md)**

Two earlier procedures missed their criteria. A separate joint selection and validation study passed 17 checks on 1,920 new scenes, reducing mean squared translation drift by 34.44% at 8 px and 32.99% at 28 px. Its 92.09% radial retention and the later 95.89% come from different drawing distributions.

**Can the model answer the question?** The order-averaged score favored Yes on just 7 of 53,760 nonblank images in the independent validation and 1 of 56,640 in the position study. These findings concern one reach prompt. Reading a margin from image features does not establish that the model uses it in its answers. Both official tests remain sealed.

<details>
<summary>How did the transfer and direction experiments lead to this question?</summary>

In the [paired transfer study](results/2026-12-17-phase1/README.md), doubling the training set improved transfer in both directions on two diagnostic blocks. The Qwen2-VL-7B-Instruct readout still responded strongly to edits that left reach unchanged. [Compare training sizes](results/2026-12-17-phase1/transfer.png).

The [distance and bearing study](results/2026-12-17-distance-bearing/README.md) then matched 16 px displacements. The arm-trained readout moved by 13.32 px RMS for a radial edit and 6.91 px for a turn. In another panel, the small turn introduced by a fixed horizontal offset reduced the average change error. The order-averaged score favored No on all 7,440 nonblank images. [Compare the two panels](results/2026-12-17-distance-bearing/results.png).

</details>

## Evidence by question

| Question | What to read |
|---|---|
| What changes and what stays fixed? | [Stimuli, hypotheses and decision rules](../../docs/experiments/2026-12-07-q4-affordance.md) |
| Can the model answer the question directly? | [Behavior and prompt repair](../../docs/results/2026-12-08-q4-behavior-phase0.md) · [Answer-order analysis](../../docs/results/2026-12-08-q4-order-debias.md) |
| Why can perfect AUC leave a check unresolved? | [Development calibration](../../docs/results/2026-12-09-q4-phase0c-dev.md) · [Unadopted proposal](../../docs/experiments/2026-12-14-q4-gate-inference-amendment.md) |
| Can we read out the signed reach margin? | [Training and development](results/2026-12-17-phase1/report.md) · [Site grid](results/2026-12-17-phase1/site_grid.csv) |
| Did extra training help? | [Matched comparison, corrected draft](results/2026-12-17-phase1/pilot/report.md) · [Drift recurrence](results/2026-12-17-phase1/pilot/drift/report.md) |
| How much does direction matter at the same displacement? | [Distance and bearing](results/2026-12-17-distance-bearing/README.md) · [Design diagram](results/2026-12-17-distance-bearing/geometry.png) · [Option orders](results/2026-12-17-distance-bearing/prompt_trace.json) |
| Can the readout suppress rigid translation without losing distance information? | [Initial failures, independent validation and all 17 checks](results/2026-12-18-joint-validation/README.md) · [Prespecified rules](results/2026-12-18-joint-validation/protocol.md) |
| How does the distance readout depend on pin height and ray direction? | [Matched contrasts and drift](results/2026-12-19-position-bearing/README.md) · [Design](results/2026-12-19-position-bearing/protocol.md) · [Placement supplement](results/2026-12-19-position-bearing/placement-plan.md) |
| Which earlier results have runnable checks here? | [Transfer and training size](phase1/README.md) · [Distance and bearing](polar/README.md) · [Run metadata](results/2026-12-17-distance-bearing/metrics.json) |

## Check the transfer and distance studies

The commands below check the earlier transfer and distance studies. The newer validation and placement notes document completed analyses. Their original image-level archives and local replay tools are outside this branch.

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
