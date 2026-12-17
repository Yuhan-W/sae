# Q4 Phase 1 · Does doubling the training set help transfer?

> Corrected working draft. The last review requested a rounding correction. The [revision record](../README.md#review-and-provenance) lists all subsequent corrections. No additional review or approval followed.

A button can move radially, or an arm can change length. Either edit can change the signed reach margin $m=L-d$ by ±16 px. Can a readout fitted on one kind of edit estimate the change under the other? We doubled the training sample from 60 to 120 scene groups and evaluated both fits on the same two new diagnostic blocks.

**The larger fit improved change R² in all four direction-by-block comparisons.** On the 120 pooled diagnostic groups it reduced change RMSE by 0.69 px for radial → arm and 1.35 px for arm → radial. Endpoint scores and same-side ordering also improved in all four comparisons. Yet each of the six old-dev invariance calibrations failed at both training sizes. A larger evaluation set cannot repair those calibrations. Keep the original study intact and both official tests closed. Spend no more GPU time on a wider evaluation of these readouts.

## What changed on the same scenes?

A and B are distinct 60-group seed blocks. Each has 120 target endpoints per direction. For a row below, the left value uses the original 60 training groups. The right value uses those same groups plus 60 new ones. Differences use unrounded values. Throughout the text the two directions are radial → arm and arm → radial, in that order.

Both fits read the mean image feature at zero-based language block 6. In margin, horizontal coordinate and relative side order, the ridge penalties were (0.01, 1, 0.01) for radial → arm and (0.1, 0.01, 0.1) for arm → radial. Each fit uses its own training-only centering and scaling. Margin predictions are clipped at ±64 px before taking differences from the predicted reference. Endpoint and change errors give the two edits equal weight within each scene, then weight scenes equally.

| Transfer | Block | Change R² | Difference | Change RMSE, px | Endpoint R² | Same-side order |
|---|---|---:|---:|---:|---:|---:|
| Radial → arm | A | 0.642 → 0.678 | +0.0365 | 9.58 → 9.08 | 0.543 → 0.639 | 0.942 → 0.983 |
| | B | 0.623 → 0.687 | +0.0644 | 9.83 → 8.95 | 0.449 → 0.561 | 0.917 → 0.925 |
| | Pooled | 0.632 → 0.683 | +0.0504 | 9.70 → 9.01 | 0.496 → 0.600 | 0.929 → 0.954 |
| Arm → radial | A | 0.560 → 0.683 | +0.1232 | 10.61 → 9.00 | 0.464 → 0.667 | 0.867 → 0.917 |
| | B | 0.564 → 0.650 | +0.0854 | 10.56 → 9.47 | 0.466 → 0.659 | 0.908 → 0.942 |
| | Pooled | 0.562 → 0.667 | +0.1043 | 10.58 → 9.24 | 0.465 → 0.663 | 0.888 → 0.929 |

The [paired counts](paired.csv) show the heterogeneity. For radial → arm, change loss decreased in 37 groups and increased in 23 in each block. For arm → radial those counts were 40 and 20 in each. There were no exact change-loss ties. Pooled endpoint loss improved in 70 and 80 groups respectively. Same-side ordering improved, tied or declined in 7/110/3 and 12/101/7 groups. Each 60-group block supplies 84 same-side edits in all 60 groups and 36 crossing edits in 36 groups. Order averages within each group before averaging groups. Ties receive half credit.

[Complete scores](performance.csv) include every block, crossing, same-side, within-family and clipping diagnostic. Pooled endpoint RMSE fell from 16.06 to 14.31 px and from 16.55 to 13.14 px. Normalized endpoint RMSE fell from 0.710 to 0.632 and from 0.732 to 0.581. Normalized change RMSE fell from 0.607 to 0.563 and from 0.662 to 0.577. These use the training-mean baseline RMS of $\sqrt{512}$ px for endpoint and 16 px for change. Pooled crossing change RMSE fell from 10.41 to 9.22 px and from 10.42 to 8.69 px. On same-side edits it fell from 9.22 to 8.97 px and from 10.74 to 9.26 px.

### Where did the change error fall?

Mean signed gain rose from 0.564 to 0.658 and from 0.555 to 0.668. The larger fits still compressed the ±16 px changes. Their mean predicted changes were (−12.28, +8.78) and (−10.28, +11.09) px. As an identity, paired change MSE equals squared error of the predicted half-span around 16 plus squared displacement of the pair midpoint from the predicted reference, averaged over groups. The [group records](group_diagnostics.csv) retain both terms.

| Transfer | Half-span MSE, px² | Midpoint MSE, px² |
|---|---:|---:|
| Radial → arm | 64.72 → 51.60 | 29.45 → 29.65 |
| Arm → radial | 71.20 → 48.25 | 40.84 → 37.08 |

The improvement is concentrated in amplitude. In arm → radial block B the midpoint contribution actually rose from 40.77 to 44.68 px². A larger average gain does not establish a common representation or behavioral use.

The [strata](subgroups.csv) cover all three lengths, all five starting margins and both disagreement levels, including denominators and both endpoint normalizations. At +24 px, with 12 groups per block, pooled change R² rose from 0.582 to 0.704 and from 0.562 to 0.664. In block B alone the corresponding values were 0.476 → 0.641 and 0.502 → 0.651. Other strata deteriorated. The pooled −8 px stratum fell from 0.583 to 0.572 in radial → arm, and −24 px fell from 0.584 to 0.563 in arm → radial. At 120 training groups the pooled ordinary/disagreement change R² values were 0.678/0.687 and 0.631/0.703. These small strata share the same models and generator.

## Which thresholds matter?

The original 30 dev groups determined the original site and penalties. They also supply the conditional calibration for each size separately. The 60-group model uses its archived arrays. The 120-group model uses the original penalties on its own standardized training data. Each size has 200 full-triplet shuffles with within-triplet endpoint swaps, reinitialized at seed 20261211 and shared across targets and directions. The larger bank permutes all 120 groups. Both parameter sets and both null results were frozen before evaluation. The [calibration table](calibration.csv) gives every target, floor, signed percentile and shuffle bracket. The [draws](null_draws.csv) give the complete numerical record.

| Transfer | Train | Old-dev endpoint / change / order | Raw 95th null percentiles in the same order | Change floor | Change percentile bracket |
|---|---:|---:|---:|---:|---:|
| Radial → arm | 60 | 0.582 / 0.704 / 0.917 | −0.302 / 0.060 / 0.718 | 0.05978 | [0.008, 0.168] |
| | 120 | 0.658 / 0.697 / 0.883 | −0.416 / −0.229 / 0.683 | 0 | [−0.299, −0.073] |
| Arm → radial | 60 | 0.514 / 0.616 / 0.883 | −0.223 / −0.029 / 0.650 | 0 | [−0.096, 0.073] |
| | 120 | 0.581 / 0.723 / 0.967 | −0.248 / −0.192 / 0.651 | 0 | [−0.218, −0.091] |

The endpoint and change floors are the larger of zero and their respective null percentiles. All endpoint floors are zero. The order floor stays 0.5. The brackets use ranks 184 and 197 of 200 and describe shuffle variability only. In radial → arm the larger fit scored slightly worse on old-dev change and order despite its fresh-panel gains. None of the shuffles accounts for the original selection. All six pooled point estimates exceed the corresponding reference floors at each size. Formal transfer would require each of six lower 95% bounds to clear its floor on the appropriate independent test. These diagnostics make no formal decision.

### Equal-margin changes still move the readout

Moving the button along an arc, rotating the arm, or mirroring an image preserves the true margin. For each control, the old-dev 95th percentile of absolute predicted drift must be **strictly below** the smaller median absolute response to the two real edit families before it can serve as a tolerance. None satisfies this rule. Each triple below is ordered arc / rotation / mirror. The two fresh columns summarize the new groups and cannot set a tolerance.

| Transfer | Train | Dev smaller median, px | Dev drift q95, px | Fresh pooled smaller median, px | Fresh pooled drift q95, px |
|---|---:|---:|---:|---:|---:|
| Radial → arm | 60 | 9.52 | 14.11 / 29.47 / 27.55 | 9.21 | 19.67 / 27.76 / 26.46 |
| | 120 | 10.77 | 16.60 / 24.28 / 27.56 | 10.38 | 16.68 / 25.76 / 23.61 |
| Arm → radial | 60 | 9.75 | 15.10 / 27.88 / 20.77 | 9.00 | 19.12 / 27.06 / 23.77 |
| | 120 | 9.85 | 16.54 / 27.00 / 22.92 | 10.52 | 20.30 / 24.22 / 24.40 |

The [controls](controls.csv) show both active medians, signed and absolute drifts and both blocks. At 120 training groups the pooled radial/arm active medians were 13.62/10.38 and 10.52/12.81 px. The corresponding drift q95 values were 1.61–2.48 times the smaller median across the six comparisons. At least one absolute drift reached that median in 41/52/70 and 41/43/60 of 120 groups for arc/rotation/mirror. The mirror percentile uses both target endpoints, while the exceedance count uses their per-group maximum.

Pooled mean absolute drifts changed by +0.001/−0.508/−1.123 and +0.246/−1.962/+0.042 px. The q95 differences were −2.98/−2.00/−2.85 and +1.18/−2.84/+0.62 px. Even the ratios can move in opposite directions by block. Arm → radial arc q95 divided by its active reference changed by −0.657 in A and +0.085 in B. The failed mirror calibration withholds a mirror-qualified interpretation. The original transfer criterion and the arc/rotation invariance claims remain separate.

### Position, sign reversal and blank leakage

| Transfer | Train | Horizontal R² / RMSE, px | Image-half BA / floor | Relative-side BA / floor | Both signs correct, half / relative |
|---|---:|---:|---:|---:|---:|
| Radial → arm | 60 | 0.582 / 38.45 | 0.889 / 0.654 | 0.642 / 0.746 | 0.723 / 0.358 |
| | 120 | 0.782 / 27.76 | 0.949 / 0.655 | 0.733 / 0.701 | 0.891 / 0.550 |
| Arm → radial | 60 | 0.640 / 35.96 | 0.902 / 0.624 | 0.692 / 0.732 | 0.786 / 0.325 |
| | 120 | 0.816 / 25.71 | 0.950 / 0.642 | 0.783 / 0.707 | 0.914 / 0.508 |

BA is class-balanced accuracy. The pooled half task includes 220 endpoints from 110 groups (104 positive and 116 negative). Relative side uses 120 disagreement endpoints in 60 groups, 60 of each sign. The mirror column is the fraction correct on both orientations, with ties failing. The horizontal R² floors were 0.062 → 0.033 and 0 → 0. Relative-side BA at 120 training groups exceeds its floor when pooled. In radial → arm A it is 0.700 against 0.701. In arm → radial B, only 0.417 of disagreement endpoints are correct on both orientations. Using the horizontal predictor as a relative-side classifier gave pooled BA of 0.083 and 0.125 at the larger size.

Blank half and relative BA were always 0.5. At 120 training groups the real-minus-blank gains for endpoint R², horizontal R², half BA and relative BA were respectively +2.493/+15.287/+0.449/+0.233 and +8.663/+15.093/+0.450/+0.283. Large R² gains partly reflect poor extrapolation to blank images. All 840 blank horizontal predictions per direction clipped to ±224 px. All 840 blank arm → radial margin predictions at the larger size clipped to ±64 px. The [score table](performance.csv) gives counts across seven levels per group, while target endpoint metrics use two levels. No claim about the 0.05 upper excess ceiling, paired lower bounds, or the 0.5 reversal bound follows from these point values.

## Could a simpler cue explain the pattern?

Distance alone scores zero on change R² for radial → arm because arm edits preserve distance. In arm → radial the distance-only predictor gives 0.635. That exceeds the smaller model's 0.562 but falls slightly below the larger model's 0.667. The larger fit beats distance by only 8.05 px² of paired change MSE in that direction. The [eight cue comparisons](cue_comparison.csv) report cue minus readout MSE, so negative values favor the cue.

| Geometric cue | Radial → arm change R² | Arm → radial change R² | MSE contrast with larger readout, px² in the two directions |
|---|---:|---:|---:|
| Distance | 0.000 | 0.635 | +174.75 / +8.05 |
| Arm length | 0.000 | 0.000 | +174.75 / +170.67 |
| Button coordinates | 0.000 | −0.00016 | +174.75 / +170.71 |
| Pin-relative coordinates | 0.000 | −0.00015 | +174.75 / +170.71 |
| Arm area | ≈0 | 0.000 | +174.75 / +170.67 |
| Tip gap | −0.029 | 0.082 | +182.13 / +149.69 |
| Fitted length/distance | 0.935 | 0.873 | −64.69 / −52.71 |
| Fixed ratio | 0.945 | 0.866 | −67.05 / −50.99 |

The table uses the 120-group training condition and clipped predictions. Before clipping, fitted-ratio change R² was 0.935/0.825 and fixed-ratio change R² was 0.938/0.759. Those predictors use known geometry to predict truth. A separate [held-length analysis](held_scale.csv) asks which scale approximates the probe's own predictions. An affine approximation omits one base length in the source family and predicts the probe on that length in the target family. The underlying probe itself trained on all three lengths.

At 120 training groups the pooled ratio-minus-additive MSEs for approximating the probe were +0.25 and +49.73 px². At held lengths 96/120/144 they were +101.82/−12.89/−88.18 and +201.83/+13.23/−65.87. The radial → arm pooled contrast flips between A (−11.72) and B (+12.23). At 60 training groups the pooled contrasts were −1.45 and +36.91. These differing signs and the absence of valid lower bounds preclude a preference for an additive scale. Neither calculation identifies what the model uses to answer.

## How much depends on the training block?

The [composition check](../../../phase1/halves-scope.md) was specified during capture, after the smoke and before fitting or reading either new block. It reuses the same 120 training scenes. The 120-group change R² exceeds that of either single training block on each panel in each direction. Added-only change R² was 0.557 and 0.525 for A and B in radial → arm, then 0.443 and 0.504 in arm → radial. The original penalties were chosen for the original block. This asymmetry and the single added block prevent interpreting the contrast as a population learning curve.

There were 32 complementary pairs of balanced 60-group mixed subsets at seed 2026121715. These 64 overlapping fits are sensitivity checks. In each direction and block the full fit beat the mean quality of both halves for all 32 pairs on both metrics. For individual mixed halves, exceptions occurred in radial → arm. Three halves beat the full fit on A endpoints and one beat it on B changes. The pooled full fit exceeded every mixed half on both metrics in both directions. The [summary](composition_summary.csv) gives every range and count. The [anchor fits](composition_anchors.csv), [all models](composition_models.csv) and [all pairs](composition_pairs.csv) retain the exceptions.

A squared-loss identity partitions the full-fit gain over mean half quality. The first term is one quarter of the mean squared difference between complementary forecasts divided by the baseline loss. The residual is the full-fit score minus the score of the arithmetic mean forecast, with clipping before forming changes. This is an accounting identity without causal attribution.

| Pooled, averaged over 32 pairs | Full minus mean half | Disagreement term | Residual |
|---|---:|---:|---:|
| Radial → arm, change | 0.1120 | 0.0547 | 0.0572 |
| Arm → radial, change | 0.1494 | 0.0614 | 0.0879 |
| Radial → arm, endpoint | 0.1330 | 0.0933 | 0.0397 |
| Arm → radial, endpoint | 0.2367 | 0.1205 | 0.1162 |

## What should expand next?

**Stop GPU scaling at this checkpoint.** The larger training set helped on the chosen diagnostic. It did not make the invariant-edit tolerances available. Use the existing signed drift records to examine which equal-margin responses recur across training subsets. Any future change to the representation, control training or uncertainty method needs a separate prospective design and fresh validation.

[Conditional sizing](precision.csv) uses only the six margin and order checks. At the larger training size both endpoint RMSE point limits are 22.63 px and change limits are 16.00 px. Remaining room is 8.32 and 9.49 px for endpoints, 6.99 and 6.76 px for changes. Despite that room, under the bounded independent-group sensitivity even perfect fits at 60 groups have endpoint and change lower bounds of −1.434 and −10.396. The width dominates the point errors.

| Train | Endpoint counts, radial → arm / reverse | Change counts, radial → arm / reverse | Order counts | Maximum if perfect | A100 hours for one layout at observed means |
|---|---:|---:|---:|---:|---:|
| 60 | 1,500 / 1,680 | 23,820 / 24,660 | 60 / 60 | 8,820 | 246.33–259.31 |
| 120 | 1,020 / 840 | 16,740 / 17,580 | 60 / 60 | 7,800 | 175.61–184.86 |

The counts are first strict multiples of 60 at fixed pooled means and size-specific old-dev floors, using the [predeclared range calculation](analysis-plan.md). A maximum across the six requirements describes one hypothetical layout. The [original dev analysis](../report.md) gave 20,580 for its own estimates. The new values use different scenes. None is a power estimate or an approved sampling target. Balanced assignments can share randomness. Future layouts can have different errors. The separate full coverage audit and the other controls remain outstanding.

The [ledger](../metrics.json) uses 3,407 s for the original 90 groups and 6,473 s for the 180 additional groups. Phase 1 has used 2.744 of 5 planned GPU hours. Since December 7 the Q4 single-GPU jobs including cancelled time total 13,669 s or 3.797 of 200 hours. About 196.20 hours remain before other work. At the observed rates, the 120-group fit's one-layout sensitivity consumes most of that remainder. Two equally sized layouts at those rates exceed it. The cost projections exclude storage, failed jobs, interventions and additional models.

For the original two 60-group layouts only, the planning reserve of 4,543 s would bring Phase 1 to 14,423 s or 4.006 h, leaving 0.994 h. At the pilot rate it would reach 3.943 h with 1.057 h left. This is a reservation in the planning arithmetic only. Neither layout was collected. The [four-group smoke](../metrics.json) projected 7,251.64 s or 2.01 h, below the 2.9 h continuation limit. At that checkpoint 3,407 + 7,251.64 + 4,543 = 15,201.64 s, below the 18,000 s plan. The allocation ultimately used 1.80 h of its three-hour limit.

## Provenance and checks

The [sampling plan](../../../phase1/pilot-scope.md) used added training/A/B seeds 2026121701/2026121702/2026121703, four groups in each of 15 length-by-margin cells per block. Each cell has two ordinary and two disagreement groups. These diagnostic blocks share the train/dev placement ranges. Only public manifest metadata were used to screen geometry against the official layouts. No test image, activation or outcome entered the analysis.

The [acquisition checkpoint](../metrics.json) documents Qwen2-VL-7B-Instruct, 540 group-by-view shards and 63,720 logical scores. The Burst renderer source and NumPy/Pillow versions differed from archived v1. The [prelaunch amendment](rendering.md) and [decoded comparison](pixel_parity.json) document agreement for all RGB and mask rasters in the 990 old and 1,980 new specifications checked. A separate 18-score replay supplied no new observations.

The [school run record](../metrics.json) and [reproduction steps](../../../phase1/README.md) cover GPU 82722 and CPU 82866. Two training freezes preceded both scoring processes. All four CPU applications exited 0. The [school fitting code](../../../phase1/pilot_fit.py) checked observed and all shuffled old-dev predictions for both sizes against a separate centered dual ridge solution. For 120 training groups the maximum absolute discrepancies were 1.63 × 10⁻¹¹ and 2.01 × 10⁻¹¹ in the two directions. This is a numerical check of the fits and the predictions used for calibration.

The [local verification](../metrics.json) checked archive hashes, compared original coefficients and 60-group null metrics with the prior archive, and regenerated the 200 shuffle maps for each size. For both sizes it recomputed percentiles and floors from exported null metrics and recomputed panel scores from exported predictions. It did not re-extract activations, independently refit the model on those activations, or recreate the 120-group null predictions from scratch. The [offline check](../../../verify_phase1.py) covers the published summaries. It does not repeat every archive-level check. See also the [composition record](../metrics.json). This diagnostic conditions on a single added training block, fixed penalties and two fresh seed streams. Calibration still conditions on the original dev selection. The counts for precision assume independent groups and fixed means without power validation. Repeated computations and overlapping partitions do not supply independent experimental replicates.
