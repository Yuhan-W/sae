# Q4 · Can a model tell whether an arm can reach a button?

A pivoting arm of maximum length $L$ can reach a button at distance $d$ from its pin when the margin $m=L-d$ is nonnegative. Lengthening the arm and bringing the button closer both increase the margin. Turning the button at fixed radius or moving the entire drawing leaves it unchanged. Can a model represent this quantity across edits, and does it use that representation to answer the question?

**We could decode part of the margin from Qwen2-VL-7B-Instruct. Its answers depended strongly on wording and option order.** A local change to visual states moved a downstream margin prediction, while the mean signed change in the answer stayed small. The intervention delivered too little of the natural change to locate the limitation. Q4 is closed. Both official tests, `test_iid` and `test_shift`, remain sealed.

[Answer behavior](#how-did-the-model-answer) · [Geometry](#what-did-the-readout-preserve) · [Intervention](#did-a-visual-write-change-the-answer) · [Budget stop](#what-remains-untested) · [Evidence](#evidence-by-question) · [Review history](#review-history) · [GPU accounting](#gpu-accounting)

## How did the model answer?

The [early behavior study](../../docs/results/2026-12-08-q4-behavior-phase0.md) found reach balanced accuracy near 0.52. [Pairing the two option orders](../../docs/results/2026-12-08-q4-order-debias.md) revealed information about image position even when the first option dominated choices. On development drawings, reach AUC was 0.53125 and vertical AUC was 1.00000. Even perfect vertical ranking could give a lower bound of at most 0.64934 on either planned test, below the 0.94794 floor. This [precision limit](../../docs/results/2026-12-09-q4-phase0c-dev.md) follows from the original rule and planned sample sizes. The proposed amendment was never adopted.

With one positive prompt, the order-averaged score favored Yes on **0 of 7,440** nonblank images in the [distance and bearing panels](results/2026-12-17-distance-bearing/README.md), **7 of 53,760** in the December 18 validation and **1 of 56,640** on December 19. [Study B compared four wordings](results/2026-12-20-causal-intervention/README.md#what-the-model-answered-before-intervention) on the same 450 clean images from 90 new drawings. After averaging both orders, “can the arm reach it” gave zero Yes answers. “Is it within reach” gave 191, with **13 versus 445** before averaging. Both negative wordings gave 450 Yes answers each, meaning the button was too far away. Across the four wordings, 191 of 1,800 judgments indicated reachability and 907 were correct (50.4%). These are repeated judgments on the same drawings.

## What did the readout preserve?

**Transfer across edits.** A linear predictor of margin used the mean of the visual states at language block 6. Training on distance edits and evaluating on arm edits gave development change $R^2=0.704$. In the reverse direction it was 0.616. On [120 fresh diagnostic groups](results/2026-12-17-phase1/README.md), increasing training from 60 to 120 groups raised pooled change $R^2$ from 0.632 to 0.683 and from 0.562 to 0.667, respectively. All six tolerances for edits that preserve margin remained unavailable. With [matched 16 px displacements](results/2026-12-17-distance-bearing/README.md), the arm-trained predictor moved by 13.32 px RMS for a radial edit and 6.91 px for a turn. In a separate panel, keeping the horizontal offset fixed introduced a turn that partly canceled the radial prediction error.

**Whole-scene translation.** The original predictor is the `parent`. The `joint` predictor was fitted to reduce translation drift while preserving differences between scenes. Two earlier procedures passed 11 of 14 and 27 of 28 checks. A separate [independent validation](results/2026-12-18-joint-validation/README.md) of the frozen joint predictor passed all 17 checks on 1,920 new scenes. Mean squared drift fell by 34.44% at 8 px and 32.99% at 28 px. The joint predictor retained 92.09% of the parent’s distance response.

**Pin height and bearing.** The [December 19 study](results/2026-12-19-position-bearing/README.md) used a different drawing distribution. In the interior, the joint predictor recovered **17.32 px** of a true 32 px separation, compared with **18.06 px** for the parent. The resulting **95.89% retention** compares the two responses. With the pin above center and the button even higher, retention fell to **87.64%**. Vertical translation still moved the joint prediction by **12.28 px RMS**.

<details>
<summary>Why does the choice of anchor matter?</summary>

[![The pin, reference button or lateral placement is held fixed in turn. The twelve drawings share a reach margin.](results/2026-12-19-position-bearing/anchors.png)](results/2026-12-19-position-bearing/README.md)

Define the gap as joint separation minus 90% of parent separation, in pixels. Across the two interior horizontal positions, moving the pin down and reversing the ray contributed +0.884 and +1.203 px respectively to the lower-minus-upper diagonal of +2.087 px. At the same inner horizontal position, reversing the ray from up to down changed this gap by +1.375 px with the pin fixed and −0.091 px with the reference button fixed. The paired difference was +1.466 px [1.110, 1.822]. Both responses decreased when the button was fixed. The gap alone would hide that movement. See the [matched contrasts](results/2026-12-19-position-bearing/README.md#which-comparisons-are-resolved).

</details>

These placement results apply to **a horizontal arm, a 24° reference ray, a reflection-symmetrized renderer and a 448 px frame**.

## Did a visual write change the answer?

[Study B · Causal intervention](results/2026-12-20-causal-intervention/README.md) replaced the block-6 visual states at cells affected by an edit with states from the corresponding donor drawing. We kept the receiver image, prompt and answer order fixed. Each group paired the two edit directions.

[![The local write delivered about 6% of the natural change at block 6. Both downstream margin estimates moved. Four signed answer intervals crossed zero within the small band.](results/2026-12-20-causal-intervention/intervention.png)](results/2026-12-20-causal-intervention/README.md#what-the-intervention-changed)

1. **Delivery was weak.** The write reproduced 5.93% of the natural block-6 change for arm length and 6.57% for button distance. Both missed the required 50%. Replacing all visual states produced a larger late response. Distributed information and a need for wider context are both consistent with this pattern.
2. **A downstream response was detectable.** At `final_reach_24` the local write shifted the decoded margin by +0.919 px for length and +1.732 px for distance per 16 px edit. Both exceeded relocated, norm-matched random and reverse controls. Failed delivery precludes both the formal specific-transfer and small-transfer conclusions.
3. **The signed mean answer change was small.** All four protected 99.5% intervals included zero and lay strictly inside ±0.01 log odds. Individual responses moved both ways. All six lower bounds for a matched generic Yes direction exceeded +0.01, including both development polarities and all four fresh family-by-polarity cells. This establishes sensitivity to that direction. It leaves the model’s use of reach information unresolved.

The [dot-half control](results/2026-12-20-causal-intervention/README.md#did-the-controls-work) passed six of seven checks. The observed accuracy gain was 32/180, with a Hoeffding lower bound of −0.16536. Final-position equivalence passed three of four components for length and two of four for distance. Neither family qualified. [All 53 fresh decisions](results/2026-12-20-causal-intervention/decisions.md) agreed under raw and clipped scoring. Four differed under bootstrap sensitivity analysis. The prespecified decisions stand. The evidence cannot isolate a failure in the answer head or establish natural use or non-use of the margin.

## What remains untested?

[Study A · Orientation and rendering](results/2026-12-20-generalization-stop/README.md) froze 420 full blocks, a matched four-condition subset of 120 of those blocks and 420 independent upper-only blocks. All **30,600 nonblank drawings** passed input checks. After 192 verification calls, the buffered forecast was **17,116.496478 s** against a **10,800 s** cap. The run stopped before the first main block. [All eleven contrasts](results/2026-12-20-generalization-stop/decision_status.csv) remain unevaluated. No reduced analysis, replacement run or empirical bootstrap followed. Generalization to tilted arms under original S0 rendering remains unknown.

The final studies were exploratory diagnostics. They did not open the gated confirmatory intervention branch. Proposals in earlier dated notes record the decisions at that time.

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
| What moved after the block-6 intervention? | [Study B results](results/2026-12-20-causal-intervention/README.md) · [Controls and decisions](results/2026-12-20-causal-intervention/decisions.md) · [Paired estimates](results/2026-12-20-causal-intervention/comparisons.md) · [Protocol](results/2026-12-20-causal-intervention/protocol.md) |
| Why is pose and rendering generalization still open? | [Study A stop report](results/2026-12-20-generalization-stop/README.md) · [Input checks](results/2026-12-20-generalization-stop/frozen.md) · [Protocol](results/2026-12-20-generalization-stop/protocol.md) · [Status of all eleven checks](results/2026-12-20-generalization-stop/decision_status.csv) |
| How were error budgets and stopping conditions set? | [Shared statistical and stopping rules for both final studies](results/2026-12-20-causal-intervention/operations.md) |
| Which earlier results have runnable checks here? | [Transfer and training size](phase1/README.md) · [Distance and bearing](polar/README.md) · [Run metadata](results/2026-12-17-distance-bearing/metrics.json) |

## Review history

Codex assisted with design, implementation, numerical checks and documentation. Independent calculations used the same observations. Claude CLI reviewed the final studies with tools disabled. Review verdicts apply to the submitted notes. Passing a numerical check and receiving editorial acceptance are separate events. The synthesis and the new plot organize existing evidence. They add no observations and have no separate review verdict.

| Record | Disposition |
|---|---|
| [Phase 0c development calibration](../../docs/results/2026-12-09-q4-phase0c-dev.md) | The last round returned Codex ACCEPT and Claude REVISE. The chronology was corrected after review. The numbers and decisions were unchanged. |
| [Transfer and training size](results/2026-12-17-phase1/README.md#review-and-provenance) | Claude CLI accepted the original train/dev note, supplementary acquisition checkpoint and drift note. The training-size note ended round two at REVISE. The corrected draft had no further review. |
| [Distance and bearing](results/2026-12-17-distance-bearing/README.md#review-and-provenance) | Claude CLI requested evidence for the option bindings and accepted the revised note in round two. |
| [Translation and independent validation](results/2026-12-18-joint-validation/README.md) | The initial translation and nested development notes were accepted. A separate diagnostic on the same 480 scenes ended at REVISE. One count was corrected after round two. Both reviews of the independent validation note returned REVISE. The retention wording was corrected afterward without another review. |
| [Position and bearing](results/2026-12-19-position-bearing/README.md#provenance-and-review) | Claude CLI returned ACCEPT in the first results review. |
| [B · Local writes](results/2026-12-20-causal-intervention/README.md#review-and-provenance) | Claude CLI returned ACCEPT in the first results review. |
| [A · Budget stop](results/2026-12-20-generalization-stop/README.md#review-and-provenance) | Claude CLI returned REVISE, then ACCEPT for the stop report. No generalization result was reviewed. |

## GPU accounting

Each allocation is charged once. The [prospective budget](results/2026-12-20-causal-intervention/operations.md#forward-counts-and-timing) used ceilings. The final ledger uses elapsed allocation time.

| Period | GPU seconds charged | Running total |
|---|---:|---:|
| Through December 19 | 38,289 | 38,289 |
| [B · 48,520 physical calls](results/2026-12-20-causal-intervention/README.md#reconciliation-and-scope) | 4,310 | 42,599 |
| [A · 192 verification calls](results/2026-12-20-generalization-stop/README.md#closure) | 213 | **42,812** |

**42,812 GPU seconds were used.** Adding the unused 4,543-second reserve gives **47,355 seconds including reserve** against the 720,000-second ceiling.

## Check the transfer and distance studies

The commands below check the earlier transfer and distance studies. The December 18–20 notes document the separate validation, placement and intervention analyses and the final stop. The [intervention figure](results/2026-12-20-causal-intervention/README.md#review-and-provenance) and [stop calculation](results/2026-12-20-generalization-stop/README.md#checking-the-stop-offline) can be checked from their aggregate tables. The original image-level archives and local replay tools are outside this branch.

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
