# Does adding training scenes make a reach readout more reliable?

Moving a button 16 px closer and lengthening an arm by 16 px have the same effect on the signed margin for reaching the button. The first test of a shared readout is whether it predicts one edit after training on the other. A separate check asks whether it stays stable when the true margin is unchanged.

**Both directions improved on two new diagnostic blocks. All six equal-margin tolerances remained unavailable.** This supports a limited prediction claim on these scenes. It leaves open whether the model uses a common variable to answer reach questions.

![Change R² increased in both directions on A and B. All six dev drift ratios exceeded one for both training sizes.](transfer.png)

## What changed on the same scenes?

The readout used the mean image-token representation at language block 6 of Qwen2-VL-7B-Instruct. The original 60 training groups and 30 development groups determined its site and penalties. The second training set added 60 groups. Both fits were frozen before scoring the same 120 new groups in two blocks, A and B. Each scene supplies two target edits in each direction. The unit for the comparisons is the scene group.

| Source → target | Original dev change R² | New A change R² | New B change R² | Pooled change R² | Pooled RMSE in px | Groups with lower change loss |
|---|---:|---:|---:|---:|---:|---:|
| Radial → arm | 0.704 → 0.697 | 0.642 → 0.678 | 0.623 → 0.687 | 0.632 → 0.683 | 9.70 → 9.01 | 74/120 |
| Arm → radial | 0.616 → 0.723 | 0.560 → 0.683 | 0.564 → 0.650 | 0.562 → 0.667 | 10.58 → 9.24 | 80/120 |

Each arrow within a cell goes from 60 to 120 training groups. The two held-aside diagnostic blocks share the training placement ranges. The original development set also served in model selection. In radial → arm the development change score and same-side ordering both fell despite the gains on A and B. See [all performance metrics](pilot/performance.csv), [paired counts](pilot/paired.csv), [individual groups](pilot/group_diagnostics.csv) and [strata](pilot/subgroups.csv).

Most of the improvement was in the predicted size of the change. The [paired error decomposition](pilot/report.md#where-did-the-change-error-fall) also tracks displacement of the two predictions' midpoint. For arm → radial in block B that contribution rose from 40.77 to 44.68 px². A single added training block gives no estimate of how often these gains would replicate with another draw.

## Why stop here?

The original dev set supplies a separate reference for each fit. An equal-margin control's 95th percentile of absolute predicted drift must fall strictly below the smaller median absolute response to the two real edit families. For the 120-group fit the comparison in pixels was

| Direction | Active reference | Arc | Rotation | Mirror |
|---|---:|---:|---:|---:|
| Radial → arm | 10.77 | 16.60 | 24.28 | 27.56 |
| Arm → radial | 9.85 | 16.54 | 27.00 | 22.92 |

The right panel of the figure divides each dev drift percentile by that fit's reference. The [controls table](pilot/controls.csv) also reports separate, descriptive A and B quantities. Only the original dev values can calibrate the tolerances. More evaluation groups cannot change these dev comparisons.

Formal transfer would separately require all six lower confidence bounds for endpoint, change and ordering to clear their floors. The [two calibration banks](pilot/calibration.csv) use 200 training-triplet permutations per size. The change floors for the larger fit are both zero. At the observed pooled means, an illustrative bounded calculation first clears the six requirements at 17,580 groups for one layout, roughly 176–185 A100 hours. This calculation assumes independent groups and fixed means. It supplies neither a power guarantee nor a sampling target. Two such layouts would exceed the full 200-hour budget. The Phase 1 captures used 2.744 A100 hours. [Precision by metric](pilot/precision.csv) · [Run metadata and ledger](metrics.json)

**Decision.** Leave the two official tests sealed. Keep the criteria and original readout unchanged. No prediction, drift frequency or observational decomposition here establishes a behavioral mechanism.

## Detailed records

| Stage | Question and evidence |
|---|---|
| Before fitting | [Synthetic coverage](planning/coverage.csv) · [Bounded feasibility](planning/feasibility.csv) · [Statistical assumptions](../../phase1/planning-scope.md) |
| Original readout | [Full note](report.md) · [Protocol](protocol.md) · [33 sites](site_grid.csv) · [Endpoint predictions](dev_endpoints.csv) · [Shuffles](null_draws.csv) |
| Expanded training | [Corrected working draft](pilot/report.md) · [Protocol](../../phase1/pilot-scope.md) · [Verification plan](pilot/analysis-plan.md) · [Cues](pilot/cue_comparison.csv) · [Composition sensitivity](pilot/composition_summary.csv) |
| Post hoc drift | [Descriptive note](pilot/drift/report.md) · [18 summaries](pilot/drift/scopes.csv) · [594 pair comparisons](pilot/drift/pairs.csv) |
| Reproduction | [Source and limits](../../phase1/README.md) · [Offline verification](../../verify_phase1.py) · [Figure code](../../plot_phase1.py) |

## Review and provenance

Codex assisted with the implementation, checks and preparation of these records. Claude CLI accepted the original train/dev note, supplemental acquisition checkpoint and descriptive drift note. The training-size note ended its second review at **REVISE**. The reading copy corrects the +24 px subgroup value identified in that review and two further rounding errors found in a full-precision check. There was no third review. Treat the training-size note and this synthesis as working results.

| Corrected quantity | Reviewed | Current |
|---|---:|---:|
| Arm → radial, +24 px, 120 training groups, pooled change R² | 0.665 | 0.664 |
| Arm → radial, −24 px, 60 training groups, pooled change R² | 0.585 | 0.584 |
| Radial → arm, pooled mixed-pair change residual | 0.0573 | 0.0572 |

The corrections leave the conclusions unchanged. The research tables retain their exported precision. The reading copies update links, timing context and provenance for this branch. The private review packets, model states and school logs are excluded. The [metadata](metrics.json) preserve model, processor, data, seeds, configuration, archive fingerprints and source hashes. The offline check verifies a subset of the archive-level checks from exported scores. It does not repeat model inference or reconstruct raw activations.
