# Shared analysis and stopping rules

[Q4 overview](../../README.md) · [B protocol](protocol.md) · [A protocol](../2026-12-20-generalization-stop/protocol.md)

> **Archived rules for both studies · December 20, 2026.** These are the original prospective rules, including the planning scenarios and pre-study ledger. Both studies were subsequently authorized. [B completed](README.md#reconciliation-and-scope) and [A stopped at the first checkpoint](../2026-12-20-generalization-stop/README.md#why-the-stop-was-mandatory). The [final ledger](../../README.md#gpu-accounting) gives the measured charges.

[Uncertainty](#statistical-unit-and-uncertainty) · [B error accounting](#b-error-accounting) · [A error accounting](#a-error-accounting) · [Forward counts and timing](#forward-counts-and-timing)

This is a proposal for owner review. No allocation or model call has been made for either new diagnostic. Implementation and release checks would follow separate authorization. Neither official split may be opened, enumerated, generated or scored. Both studies are independent. No result from one selects, changes or cancels the other. A shared integrity or access failure suspends both.

## Fixed inputs

Use Qwen2-VL-7B-Instruct revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, the archived processor, bf16 SDPA, batch one, model seed 20261115, original 448 px preprocessing and deterministic single-token score layout. Save hashes of source, versions, processor, stimuli, manifests, weights, prompt text, candidate IDs, token indices, expected score keys, seeds and code before inference. Log the actual model and dtype. Stop on any provenance failure. All weights, including template intercepts, are immutable.

| Input | SHA-256 |
|---|---|
| Processor | `5d70e85cd8f548ea57407e6f57cab284f0c2ea04dbd6655dd7d4067aca0fa677` |
| B original image-mean block-6 fit | `d1f9a098e29c587b6686be5934478836530747532a06485d5bc87196437dcb2a` |
| B original final reach block-24 fit | `afa9e4287516fda0337e976c1c9227b1476fc6daf81473d81dd46b6087cf046f` |
| A frozen affine bank, also descriptive in B | `432f77f169e31de1947aa4c1239852bfb4f950a73333bee9bab043c135a0a437` |
| Bank metadata | `cce643027f85fd250b5510d3be847934351a8623d1e9ca7b31be636a254e715d` |

In B the fit member names are `radial_to_arm_w` for arm changes and `arm_to_radial_w` for distance changes, using target index 0 and the corresponding biases. Block 6 has one column per direction. Block 24 has four template-specific columns per direction in P1 order, positive A, positive B, negative A, negative B. The files contain the coefficients in original units. Never standardize again, substitute the winning site for a missing fit, or refit on the new groups. Replay archived train or development examples against original predictions and raw order scores. Require exact stored parity on the pinned stack for the same layout and tolerance $10^{-8}$ for independently recomputed FP64 affine outputs.

Use NumPy PCG64 with integer seed sequences. In B use 2026122001 for geometry, 2026122002 for visit order, 2026122003 for resampling and 2026122004 for random writes. In A use 2026122011 for geometry, 2026122012 for order and 2026122013 for resampling. Append the zero-based cell, side bit, replicate and attempt to B geometry. For A append cell, side bit, tilt-sign bit, sample type, replicate and attempt. Positive signs use bit one. Use attempt zero first. Random controls use a stable substream by group, family, edit, draw and cell index, with common directions across prompt rows of an edit. Do not use process-dependent hashes.

Check against the approved train, dev and earlier diagnostic input inventories only. For a genuine duplicate of an independent drawing, redraw the entire new block before inference with the next attempt, log the reason and recheck all geometry. Stop after 100 attempts. Never redraw a rare pose, a weak response, a processing failure or a control miss. Exempt identical paired renderer variants, intentional repeat calls and blanks. No reads of the official layouts are needed. Freeze the roster, collision report and sealed-split exclusion evidence before the GPU release.

## Statistical unit and uncertainty

A scene group or drawing block is the independent sampling unit. Pair all edits, templates, interventions, directions, readouts, cases, positions, controls and orders within it. Random draws are averaged within an edit first. Give each prespecified stratum equal weight and each unit within a stratum equal weight. The independence approximation conditions on the frozen design and neglects the rare exact-duplicate rejection. Publish all group counts and any discrepancy from the plan.

For a scalar paired contrast with stratum mean $\bar z_h$, sample variance $s_h^2$, size $n_h$ and fixed weight $a_h$, use

$$
\hat\theta=\sum_h a_h\bar z_h,\qquad v_h=a_h^2s_h^2/n_h.
$$

$$
\mathrm{SE}=\sqrt{\sum_h v_h},\qquad
\nu=\frac{(\sum_h v_h)^2}{\sum_h v_h^2/(n_h-1)} .
$$

Use two-sided Welch–Satterthwaite t intervals unless explicitly one-sided. This is an approximate diagnostic analysis. A missing stratum, undefined standard error or nonfinite statistic leaves the corresponding decision open. Do not manufacture a zero-width interval for all-success binary outcomes. For the two binary dot checks use one-sided, distribution-free Hoeffding bounds on the group means. Both-endpoint correctness lies in [0,1] and paired donor-accuracy gain in [−1,1]. Subtract the range times $\sqrt{\log(1/\alpha)/(2n)}$ from the equal-group estimate.

Repeat the calculations with 10,000 bootstrap draws of entire units within strata, keeping every paired row together. Give percentile intervals for descriptive ratios only when the denominator remains positive. For linear contrasts show agreement or disagreement with the t decisions. With three B replicates per stratum this sensitivity check cannot guarantee coverage. Never choose the more favorable interval. Show raw and clipped responses, per-order, per-template, positive versus negative edits, and counts at each decision boundary.

### B error accounting

The following prospective allocations sum to 0.05. A conjunction succeeds only if **every** component passes its own test. This intersection-union rule controls the bundled assertion at its stated level. It does not license separate significance claims for component screens. Use strict inequalities. Every effect estimate is reported even if its interpretation is withheld.

| Claim | Error budget | Fixed procedure |
|---|---:|---|
| Working dot-half control | .005 | One conjunction of all seven checks in the causal plan. Each bound is one-sided at .005. |
| Generic Yes sensitivity | .005 | Require the one-sided .005 lower bound of each of the four fresh raw Yes odd responses above +0.01. First require both dev polarity lower bounds above +0.01 under the separate check below. A failed calibration withholds the late sensitivity interpretation without ending otherwise valid acquisition. |
| Geometry delivery and transfer | .010 | Bonferroni across 18 two-sided intervals, nine per family. |
| Direct change in reach score | .020 | Bonferroni across four two-sided local effects, two edit families by two wording polarities. These 99.5% intervals determine sign and the ±0.01 size label. |
| Specific aligned answer response | .005 | Allocate .0025 to each family’s joint test of M above L, M above mean Q and V below zero at both polarities. Require the previously counted positive direct, dot and delivery results too. The shared dot screen has level .005. The .0025 figure applies to the additional controls only. |
| Small final-position responses | .005 | One equivalence conjunction per family at .0025. Require both T minus R and M minus C at each polarity to lie inside ±0.01 by two one-sided tests per contrast. Both use sign-aligned output. |

For the neural family the nine contrasts per family are natural 6, M6 minus half natural 6, natural 24, M24, M24 minus one quarter natural 24, M24 plus one quarter natural 24, M24 minus L24, M24 minus mean Q24 and M24 minus V24. Every term denotes a signed edit change from the same receiver. A small 24 effect needs the plus-quarter lower bound above zero and the minus-quarter upper bound below zero, with positive natural and delivery checks. A large reversed effect cannot satisfy this condition. A significant negative M24 is reported as a reversal even if small. No ratio to a near-zero behavioral shift is used.

A final interpretation combines several checks. Its error is bounded by the union of the elementary error allocations above, counting the shared dot check once. For example, the dot and specificity conjunction alone is tested at worst at .005 for one family, not .0025. Do not describe the whole mechanistic interpretation as a single .0025 test.

### A error accounting

Use a separate 0.05 family over the 11 two-sided contrasts in the generalization plan. Each interval has confidence $1-0.05/11$. Full comparisons use 60 strata with seven independent units each. Upper and upper-parent estimates use the 120 strata formed by crossing those 60 with the two sample types, each with seven units. Keep the source weights fixed. On the descriptive paired subset use all four conditions of each of the 120 blocks jointly. Give pointwise 95% intervals for the factor differences and the interaction. The studies do not form one pooled claim.

## Precision before acquisition

These are planning scenarios from previous dev and diagnostic observations. No new response has been measured. The example degrees of freedom assume homogeneous within-stratum variances. Actual Welch degrees of freedom may be smaller.

| Study and quantity | Historical mean | Assumed group SD | Approximate protected half-width |
|---|---:|---:|---:|
| B arm, positive wording | −0.0099 | 0.0286 | 0.0088 log odds |
| B arm, negative wording aligned | −0.0042 | 0.0269 | 0.0083 log odds |
| B distance, positive wording | +0.0224 | 0.0224 | 0.0069 log odds |
| B distance, negative wording aligned | +0.0062 | 0.0203 | 0.0063 log odds |
| A upper gap | −0.459 | 3.208 | 0.315 px |
| A aligned diagonal | +2.087 | 4.278 | 0.596 px |
| A fixed-pin inner ray | +1.375 | 3.455 | 0.481 px |
| A fixed-button ray | −0.091 | 3.424 | 0.477 px |
| A anchor difference | +1.466 | 4.863 | 0.678 px |

B uses the 30 dev groups' natural changes only as scale examples. The patch variance is unknown. A 0.01 change in a single log odds moves the two-option logistic probability by at most about 0.25 percentage points. A small **mean signed** change makes no such promise about individual probabilities. The proposed band is narrower than the previous mean natural radial response and is a judgment of practical scale. At 90 groups and 60 nominal degrees of freedom an SD above about 0.03255 prevents a zero-centered interval from fitting inside this band. Under doubled natural SD, all four half-widths exceed 0.01. If the tilted upper-gap SD is 1.5 times historical, its half-width grows to about 0.47 px. Inconclusive results are an expected possible endpoint.

## Forward counts and timing

| Study | Acquisition | Calibration and checks | Total ceiling |
|---|---|---|---:|
| B | 90 × 528 row forwards | 1,000 | 48,520 |
| A | 30,600 nonblank images × 2 orders and 840 blanks × 2 orders | 256 | 63,136 |

**B.** Per group use 40 unpatched reach, 384 directed reach interventions, 16 independent reach blank captures, 4 unpatched dot, 48 directed dot interventions, 4 dot blank captures and 32 late bias calls. Capture one blank receiver and one independent blank donor per distinct prompt row. Within each group, one such identical pair supplies the zero increments for all prespecified supports of the same text. No budget assumes an unverified cache saving.

Use one complete 528-call dev rehearsal at ordinary cell 7. Use nine further ordinary dev groups at cells 0, 1, 3, 4, 5, 9, 10, 12 and 14 for one edit each, cycling longer, shorter, inward and outward in the listed order. Each uses R, D, M and both bias signs on eight rows. There are 360 calls. Use the single-edit block-24 local-minus-receiver norm for each of those probes. For the full group average the two family-specific odd effects. For each polarity first average the two orders and templates, then compute an unstratified, equal-weight one-sample t lower bound across the ten group effects at one-sided 95% confidence with nine degrees of freedom. Require both lower bounds above +0.01. This is a dev calibration screen on one group in each of ten different cells. Do not use the stratified variance formula here. No sign reversal, calibration fitting or template replacement. Add 52 stock and provenance checks before the main groups and 60 frozen end replays covering every write type. Total overhead is 1,000 calls. Calibration controls interpretation. An incorrect hook or provenance mismatch aborts the study.

**A.** There are 56,160 nonblank call rows for the full blocks including their factorial subset and 5,040 for upper-only groups. Count all 1,680 blank calls. Reserve 64 approved historical parity rows, 64 stock score comparisons, 64 fresh duplicate checks and 64 end replays. The first 192 calls precede full acquisition. No prior observation enters a new estimate.

Both studies require only one physical forward per scheduled row. Stop if tokenization, batching, cache or suffix behavior invalidates this count. Run the stock and provenance checks before interventions. B reserves one check for each of the 32 P1 reach strings and four dot strings across palette and order, plus 16 historical replays. All self and blank checks require bitwise equality of raw candidate scores and state replay. Verify correct support, unchanged off-site values across the hook itself and a clean next forward. Independently verify that hooks are removed. Reject missing, duplicated or inconsistent keys. Count every physical call, including smoke and failed work.

| Study | Seconds per call scenario | With 600 s overhead | With 10% extra forward time | Decision at entry |
|---|---:|---:|---:|---|
| B | 0.150 | 2.19 h | 2.39 h | Fits |
| B | 0.170 | 2.46 h | 2.69 h | Fits |
| B | 0.200 | 2.86 h | 3.13 h | Stop |
| A | 0.0981 | 1.89 h | 2.06 h | Fits |
| A | 0.120 | 2.27 h | 2.48 h | Fits |
| A | 0.155 | 2.88 h | 3.16 h | Stop |

Two recent single-A100 runs averaged about 0.0955 and 0.0981 s per physical forward including setup. Earlier capture ran near 0.15 s. B's two-site hook time is unmeasured. Budgeting a further 600 s is intentionally conservative. The entry ceilings are approximately 0.19111 s for B and 0.14687 s for A. They are planning limits, not measured speeds.

**Stop rule.** Use one separate A100 allocation per approved study with a 10,800 s wall limit. Measure elapsed wall time, model and I/O time separately. Include a teardown and export allowance of at least 180 s within the 600 s overhead estimate. For remaining calls $n$, forecast

$$
P=t_{\mathrm{elapsed}}+1.10\,r\,n+R.
$$

$$
R=\max(180,600-t_{\mathrm{nonforward}}).
$$

Use the larger of cumulative and latest-window seconds per forward including synchronous per-row processing. Count completed rows exactly once. Check after the representative dev rehearsal and before starting B, then after every ten groups. A checks after initial calls and after each balanced round of 60 full or upper-only blocks. Pre-shuffle strata for each round. In B a complete round has 30 groups. Its two intermediate ten-group checks are only for timing. Monitor individual group boundaries for remaining time. The rate check uses counts and clocks only. Do not inspect endpoint values to choose a stopping point.

If $P>10{,}800$ s or the remaining time cannot safely finish and export, stop. Preserve audit logs and incomplete inventories. Do not analyze a reduced sample, drop identities, replace groups, retry a failed allocation or seek a larger window. Require independent CPU reconciliation of all expected conditions, counts and budget on completion. Never rerun to resolve weak effects. Failure of a statistical control is reported with its consequence. It does not trigger another design.

The previous ledger charged 38,289 GPU seconds. Two full caps add at most 21,600 s, giving 59,889 s actual at most and 64,432 s including the undrawn 4,543 s reserve under the 720,000 s ceiling. A is a distinct final diagnostic beyond the earlier Phase 1 soft plan. B is exploratory expenditure, with no release of the gated Phase 2 branch. Charge only measured elapsed allocations once. No new charge is incurred by planning.
