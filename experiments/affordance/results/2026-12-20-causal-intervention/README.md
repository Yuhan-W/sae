# Local visual writes shift the decoded margin and produce small mean answer changes

**Q4 B · Exploratory causal diagnostic · December 20, 2026**

Can the model read out a change in reach margin downstream, and does its answer follow that change? After a local intervention at block 6, both types of edit shifted a frozen margin prediction at block 24 in the expected direction. All four protected intervals for the mean signed answer change fell strictly inside ±0.01 log odds and included zero.

**The location of the limitation remains unresolved.** Local writes delivered about 6% of the natural block-6 probe change. Both missed the required 50%. The dot control passed six of seven checks. The matched generic Yes calibration passed every strict check, but the final-position equivalence tests did not all pass. These data show some downstream response to the imposed edit. They cannot establish that an adequately transmitted margin is ignored at the decision stage.

[Q4 overview](../../README.md) · [Every protected decision](decisions.md) · [Paired effects and distributions](comparisons.md) · [Definitions](methods.md) · [Approved design](protocol.md) · [Statistical plan](operations.md#b-error-accounting)

[![Local writes produced 5.93% and 6.57% of the natural block-6 change. The two block-24 predictions shifted, while all four signed answer intervals spanned zero inside the small band.](intervention.png)](intervention.png)

The upper panel compares two changes within each frozen probe. The lower panel uses signed answer changes on a separate scale. [Check the plotted values](#review-and-provenance) or [read the intervention key](methods.md#what-the-rows-represent).

## What the model answered before intervention

The task asks whether a pivoting, retractable arm can touch the center of a button. The margin is maximum arm length minus pin-to-button distance. A margin of zero counts as reachable. Each clean image has four reach questions. A Yes answer to a negative question means the target is too far away.

| Wording | Yes with Yes first | Yes with No first | Yes after averaging | Correct after averaging |
| --- | ---: | ---: | ---: | ---: |
| Positive A, can the arm reach it | 0 | 29 | 0 | 216 |
| Positive B, is it within reach | 13 | 445 | 191 | 259 |
| Negative A, is it too far | 401 | 450 | 450 | 216 |
| Negative B, is it beyond reach | 193 | 450 | 450 | 216 |

Each denominator is 450 clean images, one reference and four edited donors per drawing. The arc only enters the dot task. There were 234 reachable images and no ties after averaging. Together these give **191 reachable judgments out of 1,800** and **907 correct out of 1,800** (50.4%). These are descriptive counts on repeated images. The independent sample size remains 90. Yes was absent after order averaging for positive A. It would misdescribe the other three wordings. For positive B the listing order alone changed the Yes count from 13 to 445.

## What the intervention changed

We held the reference, text and answer order fixed within each comparison. The natural edit D changed the arm length by 16 px or moved the button by 16 px along its ray. In the local run M, the model saw the reference R and received donor visual states at just the measured block-6 support. G replaced all 256 visual states. Earlier text states could already encode the receiver. G therefore need not replicate D downstream.

Each effect pairs a move that increases the margin with one that decreases it. We subtract the receiver within each direction, reverse the sign for shorter and outward moves and average the two. Effects are per 16 px. A positive semantic answer change favors reachability for greater margin. All scores use both answer orders. Geometry uses the original opposite-family fit, trained on radial edits for length and on arm edits for distance. We retained the primary fit in every decision.

| Edit and readout | D (px) | M (px) | G (px) | M / D | Protected paired comparison (px) |
| --- | ---: | ---: | ---: | ---: | --- |
| Length, image mean at 6 | 9.301 | 0.551 | 9.301 | 5.93% | M − 0.50 D = −4.099 [−4.918, −3.281] |
| Distance, image mean at 6 | 8.288 | 0.545 | 8.288 | 6.57% | M − 0.50 D = −3.599 [−4.187, −3.012] |
| Length, last prefix at 24 | 6.230 | 0.919 | 5.254 | 14.75% | M − 0.25 D = −0.639 [−1.096, −0.181] |
| Distance, last prefix at 24 | 7.368 | 1.732 | 7.108 | 23.50% | M − 0.25 D = −0.110 [−0.689, +0.468] |

**Delivery failed for both families.** The natural block-6 changes were clearly positive. The local-minus-half-natural intervals lay entirely below zero. Even the descriptive quarter-share comparisons were negative. The secondary parent and joint probes retained 5.10% and 5.87% for length, 5.60% and 5.08% for distance. These ratios compare means within one probe. Comparing ratios across layers cannot measure a physical amplification factor. A relocated increment has nearly the same immediate image-mean effect as the original increment because the projection averages cells. Its downstream location can still matter.

**A downstream change is detectable.** The protected M intervals at `final_reach_24` were [0.536, 1.302] px for length and [1.217, 2.246] px for distance. Both natural changes were positive. Each M exceeded relocated L, the mean of three norm-matched random writes Q and reverse V by protected lower bounds above zero. The lower bounds on M − L, M − Q and M − V were 0.213, 0.486 and 0.695 px for length, and 0.828, 1.125 and 2.108 px for distance. Neither M reversed.

Length met both numerical quarter-band inequalities at block 24. Distance remained uncertain at the positive quarter threshold. Neither family passed the prerequisite delivery check. Under the full rule, neither specific positive transfer nor the formal small-transfer classification is established. G recovered a much larger late projection. This is consistent with information outside the changed cells or a need for wider context. The intervention mixes states and cannot distinguish these explanations.

## The local reach answer was small on average

| Edit | Wording | Signed M | Protected 99.5% interval | Natural D | Full visual G |
| --- | --- | ---: | --- | ---: | ---: |
| Length | Positive | −0.00260 | [−0.00817, +0.00296] | −0.00312 | −0.00173 |
| Length | Negative | +0.00121 | [−0.00465, +0.00708] | +0.00416 | +0.00156 |
| Distance | Positive | +0.00278 | [−0.00258, +0.00814] | +0.01840 | +0.01424 |
| Distance | Negative | +0.00417 | [−0.00138, +0.00971] | +0.01198 | +0.00642 |

All four direct signs remain open. Each interval fits within ±0.01 and ±0.02. None fits within ±0.005. The closest primary upper bound was +0.009707 for distance with negative wording. Neither family showed a specific positive answer effect. At each polarity and for both families, the extra screens for M above L, M above Q and V below zero all missed their one-sided thresholds. The failed dot and delivery prerequisites independently limit this interpretation.

The natural and full visual distance effects were larger than M in both wording means. For positive wording, M − D was −0.01562 [−0.02158, −0.00967] and M − G was −0.01146 [−0.01731, −0.00560], using descriptive paired 95% intervals. The aligned outward component of M was −0.00243 against +0.01424 for G. Shortening under negative wording also gave opposite signs (−0.00208 versus +0.00243). For the longer arm under positive wording, G was near zero while M was negative. Such direction-specific differences caution against equating a mixed-state intervention with ordinary vision. The [paired tables](comparisons.md) show both constituent responses, both signs, all matched differences, odd and even terms, orders and templates.

Small signed means conceal changes in both directions. Across 90 groups the mean absolute local change ranged from 0.01250 to 0.01371. The respective counts below −0.01 and above +0.01 were 35 and 27 for positive length, 27 and 33 for negative length, 22 and 37 for positive distance and 19 and 37 for negative distance. The empirical 2.5th and 97.5th percentiles were near −0.03125 and +0.03125 in every cell. Among 360 positive-wording comparisons per family, length produced 13 No-to-Yes and 16 Yes-to-No changes. Distance produced 14 and 16. Neither negative-wording cell switched choices. These counts do not imply that every individual response was small.

## Did the controls work?

**Dot location.** In 85 of 90 groups both clean endpoints were classified correctly. Its lower bound was 0.77288, above 0.5. The natural donor-directed effect was +0.95828 log odds, with lower bound +0.87815. M produced +0.28783. The lower bounds on M − 0.25 D, M − L and M − Q were +0.01526, +0.13781 and +0.24938. The reverse upper bound was −0.02717. These six screens passed.

The seventh screen required a positive lower bound on donor-half accuracy gain. R matched the opposite half on 5/180 directed comparisons. M matched it on 37/180, against 175/180 for D and 174/180 for G. The observed gain was 32/180 = +0.17778. The prespecified one-sided Hoeffding penalty for a range of two and 90 independent groups was 0.34313. The lower bound was **−0.16536**. The full dot control failed despite the continuous movement. This prevents treating the local intervention as fully validated when interpreting a weak reach response. This control only concerns horizontal image halves.

**Generic Yes sensitivity.** At the final prefix position of block 24 we added and subtracted the unit direction from the mean No output row to the mean Yes row, scaled to the root mean square of the two local changes that arrived there. This test uses half the difference in raw Yes-minus-No log odds without a semantic sign change. The nine single-edit dev probes use the single local norm. The complete rehearsal averages both family effects. The two unstratified one-sample t lower bounds across ten dev groups used 95% one-sided confidence and nine degrees of freedom. Each fresh bound used one-sided α = 0.005.

| Sample | Positive mean | Positive lower | Negative mean | Negative lower |
| --- | ---: | ---: | ---: | ---: |
| Dev | 0.09220 | 0.07908 | 0.08829 | 0.07740 |
| Fresh length | 0.09255 | 0.08663 | 0.09359 | 0.08853 |
| Fresh distance | 0.09237 | 0.08600 | 0.09324 | 0.08720 |

**All six bounds exceed +0.01.** Among 720 matched scales per family there were no zero targets. Mean target norms were 1.939 and 1.921, with mean absolute casting differences of 0.00341 and 0.00347. The downstream network can respond to this generic direction at the matched scale. The generic push need not point along reach information.

**Last-position interventions.** T transplants only M’s block-24 last prefix state into the clean receiver. C restores the clean state during M. M − C measures the contribution of this state in the edited context. We require both effects in both wordings to lie strictly inside ±0.01 by two one-sided tests at 0.0025 each.

| Edit and wording | T relative to R | M − C | Both pass |
| --- | --- | --- | --- |
| Length, positive | −0.00365 [−0.00967, +0.00238] | −0.00486 [−0.01106, +0.00134] | No |
| Length, negative | −0.00174 [−0.00756, +0.00409] | +0.00035 [−0.00716, +0.00785] | Yes |
| Distance, positive | +0.00573 [−0.00077, +0.01223] | +0.00486 [−0.00251, +0.01223] | No |
| Distance, negative | +0.00330 [−0.00212, +0.00871] | +0.00278 [−0.00401, +0.00957] | Yes |

Length passed three of four components and distance two of four. Neither family established final-position equivalence. For positive length, the −0.00486 contribution and the +0.00226 remaining change in C sum to −0.00260. For positive distance, +0.00486 and −0.00208 sum to +0.00278. These opposing components illustrate partial cancellation. The descriptive intervals for T − (M − C) all include zero. The results establish neither exclusive mediation through this position nor a defect in the answer head.

## Inference and sensitivity

The 90 new S0 groups cover all 15 length-by-margin cells and both button sides, with three independent drawings per stratum. We weighted the 30 strata equally. Signs, templates, orders, random draws, controls and probes remain paired within a drawing. There were no redraws or dropped groups. The 540 nonblank images were distinct within the roster. The approved historical comparison covered 127,530 direct geometry keys and 127,530 direct pixel keys, plus 1,890 further mirrored geometry keys and a reversed-image comparison against 2,970 base rasters. This claim is limited to the allowed history. Both official tests stayed sealed.

We used Qwen2-VL-7B-Instruct revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, bf16 SDPA, model seed 20261115 and the frozen 448 px setup. Seeds 2026122001 through 2026122004 govern geometry, execution order, bootstrap and random directions, respectively. The local support covered the object-specific mask rule and all changed RGB cells. The RGB rule added one cell for each of eight edits, covering 67 otherwise omitted pixels. The 450 mappings include one shared support for the two dot directions within each group.

For each candidate we sum the probability of its two capitalization variants before taking log odds. We clip each order’s score to ±20, average the two orders, subtract the reference and align the wording. We average the two templates within each polarity. Each geometry level uses both orders before clipping at ±64 px, followed by the equal average of all four templates. No polarity reversal enters geometry or raw generic calibration. No answer score clipped. The largest geometry clipping fraction was 4/720 (0.56%). All 53 fresh decisions matched the unclipped analysis.

The six error allocations are 0.005 for dot, 0.005 for generic Yes, 0.010 across 18 geometry intervals, 0.020 across four direct reach intervals, 0.005 for additional specificity controls and 0.005 for final-position equivalence. We used the prespecified stratified Welch intervals, except for the two bounded dot outcomes. Conjunctions require all components. A single component of a conjunction carries no separate claim. The descriptive 95% intervals and ratios serve as comparisons only.

The 10,000 within-stratum bootstrap resamples disagreed with four primary decisions, identically in the raw analysis. The dot gain lower bound became +0.12222. Positive length M − C fit inside the small band. Negative distance M gained a positive sign while remaining small. Its M − L lower bound was barely positive at about 0.00000047. With only three draws per stratum the bootstrap has limited support. We retained the planned t and Hoeffding decisions throughout.

## Reconciliation and scope

A single A100 completed 48,520 physical calls in 4,310 allocated seconds. These include 52 initial checks, 888 dev rows, 47,520 fresh rows and 60 end replays. The largest buffered forecast was 6,242.01 seconds, below the 10,800-second limit. The 117-member archive was verified locally. The live and captured identity controls and zero-increment blank each passed 3,276 checks, excluding duplicate end replays. The largest independent projection discrepancy was below 4 × 10⁻¹². Independent recomputation checked 654 numerical fields across the primary and raw analyses and dev screens, with maximum absolute difference below 3 × 10⁻¹⁴. The [choice audit](#what-the-model-answered-before-intervention) counts clean references once per template.

This is a diagnostic of these imposed writes, fixed linear probes and prompt rows. Distributed information, other positions, other layers, nonlinear codes and decision rules sensitive to other directions remain possible. The finding does not establish natural use or non-use of the margin. No confirmatory branch, mirror test or intervention rerun follows from these results.

## Review and provenance

Claude CLI requested changes to the first implementation and passed the second before acquisition. The first results review returned **ACCEPT**. The review covered the scientific note and supporting evidence. The figure, navigation and publication notes were added for this edition. The report retains the reviewed findings and replaces private links with the corresponding public material. The appendices retain the decision and comparison tables. The methods excerpt omits execution instructions.

**Checking the figure offline.** In [geometry across paired conditions](comparisons.md#geometry-across-paired-conditions), read D and M for length and distance at blocks 6 and 24. The right column uses the [ratios of means](comparisons.md#ratios-of-means) calculated before rounding. In [reach decisions](decisions.md#does-the-reach-answer-move), use each positive and negative **Local M** row, its mean and its main bound. The dashed line marks zero. The two solid limits are −0.01 and +0.01 log odds. The paired contrasts in the tables govern the conclusions.

<details>
<summary>Original records and public file checksums</summary>

The first table identifies the exact source bytes retained at review or acquisition. The source hashes refer to those records before publication edits. They cannot be checked from the relinked pages alone.

| Record | SHA-256 |
|---|---|
| Accepted scientific note | `fa11de06a01172f21bf1fa0f553809a229d9a34e2021dce2ebbb0b5294d5a057` |
| Approved B protocol | `45ce76b6e0dbb565ce05624bfe104d16d5002016b702f802fd58a625c9f9809e` |
| Shared statistical and stopping rules | `66859aad08252bed6564d4a6d4f0045c52ad29deb4ce57664cbef1f9586f1f10` |
| Decision appendix | `ce917f307617e0a3624123f28f1cebb21b9dce2ff4feeab3056b80a4b18da728` |
| Matched comparisons | `bb045e0d7f00e9d31c925b36bbafbe7fef87fea45eb3dada3879409e76f5d337` |
| Methods | `90e2742f27883d48429433d4b7fccaf5c9d7d6392508647e7cef0b8cf647696e` |
| Original acquisition archive | `456a5052fcdf675f4230180da802af6837775364e7517773704761bf24895a3b` |
| Results review, round 1 | `542b671bf947250fc3c57e8053af6229df8a47c25135d85f8c8a27001663c0d7` |

The second table covers the files beside this report. To check a local copy, compare the SHA-256 of its exact bytes with the corresponding digest. Markdown and CSV files use UTF-8 and LF. The Git commit identifies this README.

| Record | SHA-256 |
|---|---|
| [protocol.md](protocol.md) | `190cdc58cdd7d8570708695a6535d970f02702d6ec7522c8ed18aa4eb91643c7` |
| [operations.md](operations.md) | `5dfffef92de4f03131f30f30381fefabc1706d76366b8f8336d22ad1393be950` |
| [methods.md](methods.md) | `cb04ccfbad246297d05b0c617610f2da108d04a9c598c94286d582fb5b45d8a5` |
| [decisions.md](decisions.md) | `f4aa2823b7dbe553233e55a1a0e5447ceb8863f6c2a9924aea87539bbb4ae020` |
| [comparisons.md](comparisons.md) | `b09544c972ee1e90320831567e3d1027af1a18b2c208a1adb57bd943857ebf57` |
| [intervention.png](intervention.png) | `8d06b319a3254a2d2699ccf19270ad05715c0a1cdb2e91ac31476b4fbf58ee6a` |

</details>

[Q4 overview](../../README.md) · [Study A and its budget stop](../2026-12-20-generalization-stop/README.md)
