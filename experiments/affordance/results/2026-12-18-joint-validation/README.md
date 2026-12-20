# Q4 · Can the readout resist a shift of the whole drawing?

[Q4 overview](../../README.md) · [Earlier distance and bearing study](../2026-12-17-distance-bearing/README.md) · [Validation protocol](protocol.md) · [Follow-up on pin height and ray direction](../2026-12-19-position-bearing/README.md)

Moving a button closer to the pin and lengthening the arm both increase the reach margin. Moving the entire drawing leaves the margin unchanged. Can one predictor respond to the first two changes while ignoring the third?

**On 1,920 fresh scenes the joint readout passed all 14 primary checks and all three checks on scene means.** Translation caused about one third less mean squared drift, and the readout kept 92.09% of the parent’s radial gain. That percentage compares two readouts. The joint readout recovered about two thirds of the actual distance change.

## Why test a second adjustment?

The parent is a linear predictor of arm length minus pin-to-button distance. It was trained on 120 arm scenes using Qwen2-VL-7B-Instruct’s pooled image representation at block 6. Suppressing changes during translation can also erase useful differences between drawings. The joint fit therefore penalizes both translation drift and changes to each training scene’s mean prediction relative to the training average. It preserves the mean training responses to radial and arm edits. Only the readout changes.

| Evidence | What happened | Decision |
| --- | --- | --- |
| December 17 · 240 fresh scenes | The first translation adjustment reduced mean squared drift by 30.3% at 8 px and 37.2% at 28 px. Radial retention was 90.35% [88.59%, 92.12%]. Absolute margin RMSE increased by 1.49 px [0.38, 2.60]. | **11 of 14 passed.** The 8 px improvement was too uncertain, the lower retention bound missed 90% and the error upper bound exceeded 2 px. |
| December 18 · 480 reused scenes from two panels | Four outer folds evaluated a procedure that chose translation strength first and then added a scene constraint. It retained 99.12% of radial gain and 99.69% of arm gain. Mean squared drift fell by 19.12% under an 8 px vertical shift. | **27 of 28 passed.** The required drop was 25%. This procedure stopped. |
| December 18 · Same 480 scenes | A subsequent fixed-strength diagnostic found useful combinations excluded by the first selection step. | Exploratory. It motivated a separate plan for joint selection and supplied no new validation observations. |
| December 18 · 1,920 fresh scenes | The new plan selected the two strengths together on development scenes, then froze all readouts before evaluating this independent panel. | **17 of 17 passed** for this diagnostic. Both earlier misses stand. |

The 240-scene study illustrates why the size of an estimated improvement can be misleading. At 8 px, the upper 95% bound for adjusted drift minus 75% of parent drift was **+2.15 px²**. The decision required a bound below zero. The corresponding upper bound was **−7.78 px²** at 28 px.

## How much signal survived?

Each new drawing appeared in four positions. Half of the scenes used an 8 px horizontal shift and a 28 px vertical shift. The rest swapped axes. At every position the seven images showed a reference, inward and outward radial movements, two turns at fixed radius, and a longer and shorter arm. Each edit within a position measured 16 px, using the chord length for a turn. This yielded 53,760 nonblank images.

Drift is the mean squared difference between predictions at two positions of the same drawing and edit. Gain is the predicted difference across opposite edits divided by their true 32 px separation. For the radial pair, $G_r=(y_{\mathrm{in}}-y_{\mathrm{out}})/32$. A gain of one recovers the true scale.

| Quantity | Parent | Joint | Relative result with 95% interval |
| --- | ---: | ---: | ---: |
| 8 px drift, px² | 123.21 | 80.78 | 34.44% lower [32.42, 36.45] |
| 28 px drift, px² | 110.52 | 74.05 | 32.99% lower [31.51, 34.48] |
| Radial gain | 0.7233 | 0.6661 | 92.09% kept [91.54, 92.64] |
| Arm gain | 0.8446 | 0.8216 | 97.28% kept [96.78, 97.78] |

The 95% intervals above describe paired ratios. The decisions use linear contrasts and fixed error limits. The joint readout moved by **8.99 and 8.61 px RMS** under the two translations, even though the true margin was constant. A turn at fixed distance still moved the prediction by 5.88 px RMS, down from 7.20 px for the parent.

[![Interval checks for the joint readout. Positive clearance indicates that the relevant bound passed.](decision.png)](decision.png)

The figure shows distance from each limit, with positive values on the passing side. The table below gives the original statistics, so some passing values are negative.

<details>
<summary>Inspect all 17 checks, including the two parent gains and four point comparisons</summary>

The table reports the statistic actually compared with the threshold. Upper and lower refer to bounds of two-sided 95% intervals. Point checks use the mean estimate. Each inequality is strict. The first 14 rows address response and stability. The last three address the mean error within a scene.

| Check | Unit | Statistic | Value | Rule |
| --- | ---: | ---: | ---: | ---: |
| 8 px drift − 75% of parent | px² | Upper | −8.93 | Below 0 |
| 8 px normalized drift change | px | Point | −1.85 | Below 0 |
| 8 px raw drift change | px² | Point | −42.74 | Below 0 |
| 28 px drift − 75% of parent | px² | Upper | −7.07 | Below 0 |
| 28 px normalized drift change | px | Point | −1.61 | Below 0 |
| 28 px raw drift change | px² | Point | −36.77 | Below 0 |
| Parent radial gain | gain | Lower | 0.7157 | Above 0 |
| Radial gain − 90% of parent | gain | Lower | 0.0112 | Above 0 |
| Parent arm gain | gain | Lower | 0.8372 | Above 0 |
| Arm gain − 90% of parent | gain | Lower | 0.0574 | Above 0 |
| Radial change RMSE difference | px | Upper | −0.94 | Below 1 |
| Arm change RMSE difference | px | Upper | −0.37 | Below 1 |
| Turn RMS difference | px | Upper | −1.23 | Below 1 |
| Absolute margin RMSE difference | px | Upper | −0.80 | Below 2 |
| Scene MSE vs parent | px² | Upper | −5.46 | Below 10 |
| Scene MSE vs translation only | px² | Upper | −89.13 | Below 0 |
| Scene MSE vs permuted penalty | px² | Upper | −90.55 | Below 0 |

The normalized drift rows compare translation RMS divided by radial gain. Raw rows use unclipped scores. For a scene-mean comparison, first average all 28 signed errors within each scene, then square each average and average over scenes. The same-strength controls keep the translation penalty fixed. The permuted control misaligns the scene constraint.

</details>

## What did preserving scene differences buy?

The translation-only control at the same strength reduced mean squared drift slightly more, by 34.91% and 36.47%. It also raised absolute margin RMSE to **18.28 px**. The parent and joint values were **16.29 and 15.34 px**. A comparison based only on drift would miss that trade-off.

The joint scene-mean squared error was 179.00 px², compared with 189.12 for the parent, 278.15 for translation alone and 279.66 for the permuted control. Against the parent, most of the improvement came from lower squared bias. Removing both turns left five levels at four placements per scene. The paired joint-minus-parent difference on those 38,400 images was −9.08 px² [−13.79, −4.37]. This sensitivity calculation uses the same observations.

## Where did the average break down?

| Position | Radial gain retained | 8 px drift reduction | 28 px drift reduction |
| --- | ---: | ---: | ---: |
| Upper left | 89.20% | 37.37% | 34.51% |
| Upper right | 88.38% | 37.82% | 37.92% |
| Lower left | 96.56% | 28.97% | 25.42% |
| Lower right | 94.33% | 33.36% | 28.15% |

Each quadrant contains 480 scenes. The two upper quadrants retained less distance response **and** showed larger reductions in drift. The quadrant changes several properties together, including pin height, the direction from pin to button and possible edge proximity. These descriptive results motivated the [matched position and bearing experiment](../2026-12-19-position-bearing/README.md). That experiment changed the arm pose and rendering conditions, so its retention percentages cannot be treated as a before-and-after improvement.

The model’s own answers remained a separate problem. Averaging the two answer-order log odds favored Yes on only **7 of 53,760** images, all among the 29,184 reachable cases. The model was never intervened on. Both official tests remain sealed.

<details>
<summary>Sampling, uncertainty and review history</summary>

The [prospective protocol](protocol.md) is an archived planning document. Its resource estimates refer to that run. The earlier translation sample used scene seed 2026121713. For the new fit, four folds each held out one replicate in every development stratum. The selected translation and scene strengths were 10 and 1. No outcome from the earlier 240 scenes entered the fit. The frozen readouts were applied to 16 new draws in each of 15 length and margin cells, four quadrants and two axis assignments. Scene seed was 2026121811 and model seed was 20261115.

Each level was clipped to ±64 px before the primary calculation. The parent and joint readouts had 94 and 26 nonblank levels outside this range. Intervals use paired observations within strata and Welch–Satterthwaite degrees of freedom. They are pointwise. Subgroup intervals were added after inspecting the subgroup means and do not define additional pass criteria.

Codex helped design, implement and check the studies and prepare this summary. The earlier translation and nested development notes were accepted after review. For the independent validation, **both Claude CLI reviews returned REVISE**. The second review verified the five-level calculation and flagged a phrase that conflated lower retention with greater drift reduction. The wording was corrected against the subgroup values after that review. There was no formal acceptance of the revised validation note. The separate December 19 review applies only to its own study.

The figures and values here summarize recorded results. The 17 decision statistics and quadrant values were checked against the original exports. No additional model calls, test data or re-estimation of the readout were used to prepare this documentation.

</details>
