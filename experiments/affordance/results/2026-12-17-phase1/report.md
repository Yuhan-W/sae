# Q4 Phase 1 · Can a reach readout transfer between moving the button and changing arm length?

> Original development analysis. The final pilot proposal below was subsequently carried out. See the [matched comparison](pilot/report.md) and [current interpretation](README.md).

**Train/dev result, 17 December 2026.** The selected readout tracks the sign and part of the size of the change in both directions. Its dev errors leave room above the conditional shuffle floors. It also moves substantially when true reach margin stays constant. Retain both unopened test layouts. The evidence supports a focused training and drift pilot before spending on a larger confirmation set.

## What was measured

For an arm of length L and pin-to-button distance d, the signed reach margin in pixels is L minus d. A radial edit changes the distance. An arm edit changes the length. Each family has the same reference and edits of −16 and +16 px. The primary question is whether a level readout fitted to one family can predict the two endpoints and the changes from the reference in the other family.

We used 60 training and 30 dev scene groups, with four and two replicates respectively in each of 15 geometry cells. One dev group per cell has a designated disagreement between image half and relative side. For each direction, the opposite-family dev endpoints determined the penalties. Among the six primary candidates the pooled image at zero-based language block 6 minimized the worse dev change RMSE. The runner-up was the image mean at block 14, with worse change RMSE 10.43 versus 9.92 px. The other 27 site and layer combinations were diagnostic. The winning visual site has one shared feature per image, verified identical across the paired prompts. Its two margin penalties are 0.01 and 0.1 in the direction order below. The selected weights and 200 common training-block permutations are archived.

| Train → dev | Endpoint RMSE / strict point limit, px | Endpoint R² / floor | Change RMSE / strict point limit, px | Change R² / floor | Same-side order / floor |
|---|---:|---:|---:|---:|---:|
| Radial → arm | 14.62 / 22.63 | 0.582 / 0 | 8.70 / 15.51 | 0.704 / 0.060 | 0.917 / 0.50 |
| Arm → radial | 15.78 / 22.63 | 0.514 / 0 | 9.92 / 16.00 | 0.616 / 0 | 0.883 / 0.50 |

There are 60 target endpoints per direction. Order uses 42 unchanged-truth edits in all 30 groups. Eligible edits are averaged inside each group with half credit for a tie. No original target prediction needed clipping. The RMSE limits translate the floors using baseline losses of 512 and 256 px². The original decision requires all six **lower 95% bounds** on independent IID groups to exceed the corresponding floors. Neither dev point estimates nor diagnostic intervals decide that question. Dev selection and calibration share data. The shift assessment remains separate.

The paired shuffles used seed 20261211. The raw dev 95th null percentiles for endpoint, change and order were (−0.302, 0.060, 0.718) and (−0.223, −0.029, 0.650). The order gate stays at 0.5. For the two change percentiles, ranks 184 through 197 give Monte Carlo brackets of [0.008, 0.168] and [−0.096, 0.073]. These describe numerical uncertainty from 200 shuffles at fixed choices. They exclude scene and selection uncertainty.

## What the errors mean

The readout responded to an average of 62.4% and 56.9% of the signed edit. Predictions for the two signs averaged (−10.41, +9.57) and (−8.46, +9.73) px. Within-family change R² was 0.730 and 0.747. Crossing edits (18 groups) gave change RMSE 8.54 and 8.99 px. Same-side changes gave 9.19 and 10.14 px. Of the paired change MSEs of 75.78 and 98.31 px², 57.50 and 67.26 came from amplitude error. The remainder came from motion of the pair center relative to the predicted reference. This arithmetic split is explained in [implementation notes](protocol.md).

The diagnostic difference-only probe selected the largest penalty in both directions and had R² just below zero. The result for differences of **level** predictions therefore depends on how the probe was trained. The mean hidden edit vectors even have negative cross-family cosines for both signs (−0.357 and −0.224). A shared linear readout does not imply identical edit directions. Reachable and unreachable within-side rank correlations were 0.252 and 0.309, then 0.188 and 0.479. Correlations with the polarity-aligned answer margin were −0.084 and +0.119. Behavioral use remains open.

The held-scale ratio-minus-additive MSE contrasts for predicting frozen probe outputs were +18.24 and +90.83 px². Their diagnostic intervals both included zero. The separate length-minus-distance decoder had change RMSEs of 7.81 and 9.71 px and disagreed with the direct endpoint predictions by 10.17 and 11.97 px RMS.

**A distance cue is competitive in one direction.** In arm → radial, distance alone scored 0.635 change R² against 0.616 from the readout. The paired difference is imprecise and cannot establish equivalence. Distance is constant under the arm edits of the opposite evaluation direction, where this cue has zero change R². The fitted and fixed ratios have lower dev change MSEs than the readout in both directions. The fixed-ratio cue scored 0.938 and 0.759 change R² before clipping and 0.945 and 0.866 after clipping. The fitted ratio scored 0.935 and 0.825 before and 0.935 and 0.873 after. These are geometry-based comparisons. The results cannot isolate an additive representation, exclude cue combination or identify a causal mechanism.

| Cue change MSE minus readout change MSE in px², with diagnostic 95% interval | Radial → arm | Arm → radial |
|---|---:|---:|
| Distance | +180.22 [151.54, 208.91] | −4.93 [−35.88, 26.02] |
| Arm length | +180.22 [151.54, 208.91] | +157.69 [126.74, 188.64] |
| Button coordinates | +180.22 [151.54, 208.91] | +157.52 [126.35, 188.68] |
| Pin-relative coordinates | +180.22 [151.54, 208.91] | +157.55 [126.31, 188.78] |
| Arm area | +180.22 [151.54, 208.91] | +157.69 [126.74, 188.64] |
| Tip-to-button gap | +187.52 [158.79, 216.25] | +130.33 [99.34, 161.32] |
| Fitted length-to-distance ratio | −59.21 [−87.90, −30.52] | −65.69 [−96.64, −34.74] |
| Fixed ratio | −61.57 [−90.26, −32.88] | −63.97 [−94.91, −33.02] |

These paired intervals summarize the selected dev sample. They have no multiplicity or selection correction and do not certify performance on new groups.

## Which controls are limiting?

Each proposed tolerance is the dev 95th percentile of absolute predicted drift. To calibrate, it must be strictly smaller than the smaller median absolute response to active edits from the two families. The mirror calculation uses the two target endpoints per group. Arc and rotation use the reference.

| Train → dev | Smaller active response, px | Arc | Rotation | Mirror |
|---|---:|---:|---:|---:|
| Radial → arm | 9.52 | 14.11 | 29.47 | 27.55 |
| Arm → radial | 9.75 | 15.10 | 27.88 | 20.77 |

None of the six tolerances calibrates. Mean absolute drifts were 6.53, 10.64, 9.36 px and 6.42, 11.27, 8.44 px in table order. The missing mirror tolerance also withholds a qualified reach interpretation. Invariance to arc and rotation remains unresolved. These failures do not erase the original transfer estimates.

The matched position control gave horizontal coordinate R² of 0.742 and 0.779 against floors of 0.062 and 0. Balanced image-half accuracy was 0.950 and 0.983 against floors of 0.654 and 0.624. Both original and reflected signs were correct on 81.0% and 84.5% of eligible endpoints. Relative-side accuracy on disagreements was 0.665 and 0.536, below its own 0.746 and 0.732 floors. Using the coordinate sign as a competing relative-side prediction there gave 0.063 and 0.031 balanced accuracy. The half subset has 58 endpoints in 29 groups and the disagreement subset 30 in 15. Singleton cells preclude the dev intervals needed for qualification.

Blank margin endpoint R² was −1.247 and −5.584. The paired real-minus-blank gains were 1.830 and 6.097. Blank coordinate R² was −13.613 and −13.406. Both binary blank accuracies were 0.5. These blank predictions are out of distribution. All 210 blank coordinate outputs per direction hit the clip, as did 105 blank margin outputs in the reverse direction. Two mirrored margin outputs in the first direction were clipped across the full 210-image view. Large gains over a poor blank baseline are insufficient to establish position or reach sensitivity on new scenes.

## Does more training help?

At fixed primary settings the 64 balanced training halves gave median dev change R² of 0.495 and 0.440. The 60-group fit exceeded all 64 values in both directions. A separate nested diagnostic used only the original training groups. It refitted candidate selection with 30 groups, tuned on 15, then measured 15 disjoint groups. Refitting on the 45 source groups, including the tuning groups, preserved the chosen penalties and site. Held-group mean change R² rose from 0.362 to 0.432 and from 0.260 to 0.307. Both directions improved in all eight repeat averages. The image mean at block 6 won 20 of the 32 folds. The two later image means and block 24 final reach won four each. These overlapping folds reuse 60 groups. They are neither independent replications nor a learning curve beyond 60.

**Follow-up prompted by the failed calibration.** Recomputing the threshold and percentile after each single-group deletion left every ratio above one. At least one rotation exceeded or equaled the active benchmark in 12 and 15 of 30 groups. The corresponding counts were 8 and 7 for arc, and 16 and 16 for mirror. One scene cannot explain a calibration miss. Across directions the signed drift correlations on matched scenes were 0.597 for arc, 0.560 for rotation and 0.642 for reflected references. The last comparison uses identical reference images across directions and differs from the endpoint mirror criterion.

We ran a separate, post hoc penalty diagnostic at the frozen site and penalties, using only equal-margin **training** pairs to penalize responses to each control separately and jointly. The joint penalty reduced rotation percentiles to 22.17 and 21.01 px and mirror percentiles to 19.18 and 18.40 px. The corresponding active benchmarks were 10.67 and 9.98 px. Arc drift went up to 16.19 px in the first direction and down to 13.79 in the second. Change R² rose to 0.744 and 0.639 while reverse endpoint R² fell from 0.514 to 0.485. No variant brought all drifts below its benchmark. None replaces the primary readout. The [complete variant table](drift_variants.csv) includes adverse results. The original controls and nulls cannot be transferred to these post hoc fits.

## Which scenes drive the estimates?

The [subgroup table](subgroups.csv) reports the same endpoint quality contribution used in the pooled analysis, with denominator 512 px² throughout, alongside the value using the subgroup's own zero-prediction MSE. These scales agree by length and disagreement status. They differ by starting margin.

| Balanced dev subsets in the stated order | Groups each | Radial → arm, common scale | Arm → radial, common scale |
|---|---:|---|---|
| Length 96, 120, 144 px | 10 | 0.462, 0.694, 0.591 | 0.430, 0.584, 0.526 |
| Margin −24, −8, 0, +8, +24 px | 6 | 0.830, 0.387, 0.701, 0.542, 0.452 | 0.699, 0.561, 0.697, 0.743, −0.131 |
| Ordinary, disagreement | 15 | 0.704, 0.461 | 0.631, 0.397 |

At +24 px the reverse common-scale score is negative, while the subset-specific endpoint R² is 0.304 because its zero-prediction MSE is 832 px². Reverse change R² is also lowest there at 0.429. Disagreement groups have lower endpoint scores in both directions. Cross-direction group correlations for endpoint, change and same-side order are +0.221, −0.436 and −0.133. Small, dependent subsets warrant a balanced follow-up across every cell and both disagreement strata, with the same groups used in both directions.

## What to expand

**Keep both 60-group tests sealed.** The [earlier synthetic coverage screen](planning/coverage.csv) calls for a bounded interval on both R² metrics in both directions under its proxy scenarios. At 60 groups even perfect-fit lower bounds are −1.434 and −10.396 for endpoint and change. Holding the observed dev means and floors fixed, the first balanced multiples of 60 with enough Hoeffding headroom are 1,080 and 1,380 groups for endpoints, and 18,780 and 20,580 for changes. These are algebraic sensitivities at exactly repeated dev proportions. The binding 20,580-group case would cost about 216.4 A100 hours for that layout alone at the measured acquisition rate. It exceeds the entire 200-hour Q4 ceiling. It is not a recommendation or a power guarantee.

The [conditional simulation](../../phase1/planning-scope.md) resampled whole group vectors within cells 20,000 times per size using seeds [20261213, 421, N]. Each cell has only two observed dev outcomes. The proxy-screened and fully bounded scenarios had zero joint successes even at N = 12,000. The unscreened Student sensitivity gave 20,000 of 20,000 at 60 but fails the earlier coverage requirement for the relevant metrics. Two exploratory product-bound settings first crossed 90% on the grid at 420 and 480. At 420 the more conservative setting succeeded in only 1,461 of 20,000 draws. Those scenarios omit unresolved controls and new-scene, training and selection variation. They are not approved replacements. Do not use any of these counts to release a test or pick a Phase 2 branch.

**Pilot proposal subject to prospective approval.** We propose 60 additional source-training groups and a fresh 120-group diagnostic panel. This would double training to 120 and add four training and eight diagnostic groups per cell, half in each disagreement stratum. A nominal 5% tail corresponds to six of 120 reference observations, compared with 1.5 of 30 now. These are design targets for diagnostics. They do not establish power. Archive the original dev outcomes separately. Compare the original and expanded fits at the same block and frozen penalties on the same new panel without retuning. Preserve all subgroup and competing cue comparisons.

Before collecting new scenes, review the prospective sampling, analysis and budget separately. This note grants no authorization. All six drift tolerances remain uncalibrated, relative side is below both floors, singleton cells preclude half and relative dev intervals, and the full coverage and release checks are outstanding. Neither the proposed pilot nor the conditional sizing exercise changes those requirements.

The initial 90-group capture used 3,407 allocated seconds. The 11 earlier single-GPU Q4 entries since December 7 sum to 3,789 seconds including 600 cancelled seconds. Together these are 1.999 hours. Scaling the entire allocation gives about 1.89 hours for the proposed 180 additional groups and 1.26 hours for both original test layouts if ever released. The resulting 4.10 hours including this acquisition would fit the 5-hour Phase 1 planning allowance at unchanged throughput. The estimate excludes patching, other models and failures. No new test observations enter this note.

## Audit trail

The [evidence file](metrics.json) binds Qwen2-VL-7B-Instruct, its pinned revision, 448 px images, bf16, SDPA, seed 20261115 and three language blocks to the recorded dataset and source hashes. The GPU job produced 270 complete view shards and 31,842 logical score rows for 630 original images and their two controls. These comprise 15,120 reach, 7,560 position and 9,162 eligible grounding rows. There were 21,460 scheduled model calls, 10,382 exact blank-cache reuses and 96 additional replay calls. The 2,520 overlapping original dev judgments matched the historical records exactly. That check establishes numerical consistency only.

The CPU fits, 200-shuffle calibration, planning grid, nested training exercise and follow-up diagnostics ran on Burst. The independent dual solution reproduced the selected observed and shuffled metrics to the recorded precision. The [metadata](metrics.json) retain all four original archive hashes. The [offline check](../../verify_phase1.py) recalculates the primary dev scores and conditional floors from the endpoint and shuffle exports. See [reproduction steps](../../phase1/README.md), [all 33 sites in both directions](site_grid.csv), [ordered null draws](null_draws.csv), [group-level outcomes](dev_group_scores.csv), [conditional grid](planning.csv), [training repeats](training_repeats.csv), [deletions](drift_deletions.csv) and [allocation assumptions](metrics.json).
