# Q2 phase 1: where the ink change lives and whether it transfers

Date: 2026-12-02. Design: `docs/experiments/2026-12-02-q2-stroop.md` (phase 1). Code:
`experiments/stroop/` at commit `f381836` (capture, geometry, transfer). Model:
Qwen2-VL-7B-Instruct, revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, bf16, one A100 on NYU
Burst. Dataset `bb065675b172e675...` (seed 20261202), the same as phase 0: dev 132 groups,
test_iid 54, test_font 54 (held-out fonts).

## Question

Phase 0 found strong Stroop-like interference: incongruent color words lower the probability of the
correct ink. Phase 1 asks where that conflict enters the model. One candidate is the visual encoding
of the ink at the glyph tokens (site a). The others are the readout between the image and the answer,
at the " color" task-word token (site b) or at the final prompt token (site c).

The tools:
- **Ink-change direction:** the mean residual-stream change when only the ink changes, estimated on
  dev neutral words.
- **Transfer test:** add the direction to a test image and measure how far the ink margin moves,
  compared with a real recolor.

**Outcome.**

1. **Encoding.** At site a, the predicted ink change matches the observed pooled glyph-token change
   about as well for color-word conflict pairs as for neutral pairs. No conflict cell has a reliably
   lower cosine. Six incong->incong cells are slightly higher. Held-out-font neutral cells show no
   detectable difference. The neutral-derived direction predicts letter-string changes less well.
2. **Readout.** A real recolor moves the ink margin less on conflict pairs than on neutral pairs. The
   gap is 3.42 nats on test_iid and 1.79 nats on test_font, and both intervals exclude 0. The largest
   deficits occur when the printed word names one of the two inks. On test_iid the deficit remains
   when only correctly answered images are kept.
3. **Transfer.** The table gives transfer ratios for neutral pairs, pooled over templates.

   | Site | Mean direction (aligned) | Measured state (oracle) | Design rule |
   |---|---|---|---|
   | a, glyph tokens | under 0.5% | about 100% (replaces every image token) | passes at layers 6 and 12 |
   | b, task word | under 0.2% | under 0.2% (one-token replacement) | passes only at layer 24 |
   | c, final token, layer 21 | 16% | | passes |
   | c, final token, layer 24 | 59-63% | | passes |
   | c, final token, layer 27 | about 100% | | fails (random writes also shift the margin) |

4. **Location.** Not resolved. Writing the neutral direction at the final token gives a smaller
   ink-margin shift on conflict pairs at layer 21 on test_iid (-0.72 nats, interval excludes 0). The
   same holds when only correctly answered images are kept. At layers 24 and 27 the intervals include 0, but on
   test_iid the point estimates hardly change (-0.68, -0.72). A direct paired comparison cannot tell
   layer 24 from layer 21. The design's localization branch needs the neutral effect to be
   *restored* by a final-token write. These data do not show restoration.

## Runs

| Step | Slurm job | Elapsed | Output (Burst, under `/scratch/jm11683/sae-q2/runs/q2_stroop/`) |
|---|---|---|---|
| Capture + geometry | 53420 | 24:38 | `acts/` (240 groups), `geometry/` |
| Dev layer sweep | 53517 | 13:42 | `transfer_sweep/` (24 dev groups, 4320 rows) |
| Test transfer | 53564 | 69:50 | `transfer_test/` (108 test groups, 9288 rows) |

Run checks:
- Sweep and test checked that the capture run ID matches the directions.
- They checked that model ID, revision, dtype and processor match the capture run.
- Every identity write (`self`) reproduced the baseline margin exactly; the run fails otherwise.
- No row was excluded. The exclusion rule drops a neutral or letter-string pair when either clean
  image predicts the wrong ink under that template.

Local copies of the summaries and group rows are in `runs/q2_stroop_geom_dl/` and
`runs/q2_stroop_dl/` (not tracked).

## Method

**Sites.** Capture uses layers 0, 3, ..., 27.
- **Site a:** the glyph visual tokens on the 16 x 16 merged grid. The geometry pools them with mask
  coverage weights w. The pooled state is identical across the two questions; the check found a
  maximum absolute difference of 0.0.
- **Site b:** the " color" token of the ink prompts (one token, found exactly once).
- **Site c:** the final prompt token.

**Directions.** Each direction is the mean over the 48 dev neutral groups of h(I') - h(I), with one
vote per group.
- They are estimated separately per site, layer, question (site c) and template.
- In the sweep, each neutral group's own change is left out.
- Word-prompt writes at site c use the word-prompt direction, not the ink-prompt direction. Site a
  uses one shared direction for both questions.

**Pairs.** Each test group contributes three ordered ink pairs per template, seeded per group.
- **Color-word groups (word w):** one congruent->incongruent pair (w -> x), one
  incongruent->congruent pair (y -> w), and one incongruent->incongruent pair (u -> v with
  u, v != w).
- **Neutral and letter-string groups:** three distinct random ordered pairs.

Rows are averaged within a group before any median is taken. "Conflict" therefore weights the three
conflict types equally within each color group. Conflict and neutral cohorts are compared as separate
cohort medians, not matched on ink pair, font or length.

**Margins.**
- **Ink question:** M = log p(c') - log p(c), case-merged as in phase 0.
- **Word question:** M = log p(w) - log p(k) with k = c'. When c' = w, k is c instead. This is a
  deviation from the design (amended during implementation), because the registered margin
  log p(w) - log p(c') is identically 0 when c' = w. It affects the incongruent->congruent word
  rows.

**Effects.**
- dM is the margin change caused by a write on base image I.
- "Natural" is M(I') - M(I).
- The transfer ratio (TR) is the median aligned dM over the median natural dM (ratio of medians).
  This is an implementation choice. The design's wording divides each pair's effect by its own
  natural effect. A pair-normalized check on iid neutral c24 gives 0.609 against the reported 0.631:
  divide within pair and template, average within group, then take the group median. Natural effects
  in these cells are all far from 0. The decision rule uses raw dM and is unaffected.
- The oracle ratio (OR) is the same ratio for the oracle write.

**Conditions** (positions and weights):

| Condition | Site a | Sites b and c |
|---|---|---|
| aligned / reversed | add ±w_t·d at each image token t (non-glyph tokens get 0) | add ±d at the one token |
| random | five norm-matched random vectors, weighted like aligned (ink prompts only) | same, one token |
| exchanged | the same total weight spread evenly over zero-coverage tokens | not run |
| oracle | replace **all** 256 image-token states with those measured on I' | replace the token state |
| cached | replace all image-token states with those measured on I in a separate forward pass (numerical floor) | same, one token |

The word question was scored at sites a and c only, without random writes. The design asks for every
write; this is a deviation.

**Statistics.**
- **Behavior:** medians over groups with 95% percentile intervals from 1000 group bootstrap
  resamples (seed 20261202). Contrasts resample the two cohorts independently.
- **Geometry:** means over groups with the same bootstrap. Relative error is
  ||observed − predicted|| / ||observed||, a norm ratio, not variance explained.

**Decision rule** (design). A transfer exists at a site and layer when:
- the aligned interval is above 0;
- the random interval includes 0, and so does the exchanged interval at site a;
- the identity write is exact.

The implemented reporting scope evaluates the rule only for neutral ink cells. Conflict cells are
left unevaluated (`transfer_exists=None`) and their numbers are descriptive.

**Layer selection.** The design caps behavioral writes on test at three layers per site, chosen on
dev. Layers were ranked by dev neutral pooled-template TR, and the top three per site were taken:
- a: 18, 12, 6
- b: 15, 24, 12
- c: 27, 24, 21

No other layers received behavioral writes on test. The geometry was evaluated on test at all ten
captured layers.

## Results (test splits)

### Encoding at site a

The table gives cosine(predicted, observed) minus the neutral test_iid value. The observed change is
the coverage-weighted pooled change of a test group.

| Layer | iid cong->incong | iid incong->incong | font neutral | font incong->incong | iid letters | font letters |
|---|---|---|---|---|---|---|
| 0 | +0.039 [-0.019, 0.103] | +0.054 [-0.006, 0.114] | -0.019 [-0.102, 0.054] | +0.042 [-0.015, 0.100] | -0.129 [-0.272, -0.011] | -0.180 [-0.268, -0.090] |
| 6 | +0.047 [-0.013, 0.111] | +0.066 [0.003, 0.116] | -0.015 [-0.088, 0.055] | +0.053 [-0.001, 0.106] | -0.120 [-0.241, -0.00003] | -0.210 [-0.311, -0.092] |
| 12 | +0.020 [-0.043, 0.078] | +0.055 [0.002, 0.110] | -0.012 [-0.092, 0.061] | +0.042 [-0.015, 0.095] | -0.106 [-0.225, 0.005] | -0.203 [-0.297, -0.106] |
| 18 | -0.033 [-0.095, 0.029] | +0.028 [-0.021, 0.083] | -0.019 [-0.092, 0.056] | +0.016 [-0.039, 0.062] | -0.115 [-0.236, -0.010] | -0.216 [-0.305, -0.110] |
| 24 | -0.023 [-0.089, 0.040] | +0.046 [-0.008, 0.099] | -0.014 [-0.084, 0.057] | +0.035 [-0.014, 0.089] | -0.086 [-0.184, 0.012] | -0.184 [-0.274, -0.093] |
| 27 | +0.026 [-0.036, 0.087] | +0.105 [0.049, 0.157] | -0.024 [-0.097, 0.050] | +0.090 [0.033, 0.141] | -0.005 [-0.091, 0.075] | -0.071 [-0.154, 0.002] |

**Reference values (neutral test_iid).** The cosine ranges from 0.579 (layer 27) to 0.735 (layer 24).
Relative error is 0.78-0.86. The dev letter-string direction has cosine 0.77-0.85 with the dev
neutral direction. The centered residual spectrum is in `geometry_summary.json`
(`mean_vs_centered_spectrum`). For the neutral cell, `mean_fraction` is 0 by construction, because
each ordered pair and its reverse are in the same cell. The first centered fraction at iid a6 is
0.255. The two directed congruency-transition cells each have a nonzero mean (`mean_fraction`
0.024 at iid a6), because their reverses fall in the other cell.

**What the table shows.**
- No color-word conflict cell is reliably below neutral.
- Six conflict cells have intervals wholly above 0. Five are iid incong->incong (layers 3, 6, 9, 12
  and 27; layers 3 and 9 are not shown), and one is font incong->incong at layer 27. These cells meet
  neither the design's "matches" criterion (interval includes 0) nor its degradation criterion. The
  other conflict cells meet the match criterion.
- The held-out-font neutral cells show no detectable difference.
- The neutral-derived direction predicts letter-string pooled changes less well than iid neutral
  changes. For held-out-font letters, the interval is below 0 at nine of ten layers (not at layer 27).
  This contrast changes stimulus type and font set together, so it does not isolate a font cost. The
  iid a6 letters upper endpoint is -0.00003.

The incong->cong column is omitted because reversing a pair negates both vectors and leaves the
cosine unchanged. Its intervals, bootstrapped separately, differ only slightly.

### Real recolor: conflict versus neutral (natural dM_ink)

| Split | Neutral (12) | Letters (6) | cong->incong (36) | incong->cong (36) | incong->incong (36) | Conflict minus neutral |
|---|---|---|---|---|---|---|
| test_iid | 16.81 | 17.27 | 11.52 | 12.74 | 16.41 | -3.42 [-4.87, -2.26] |
| test_font | 15.59 | 15.81 | 12.63 | 12.04 | 16.75 | -1.79 [-4.62, -0.35] |

Values are medians in nats, pooled over the two ink templates. The contrast intervals, here and
in the per-template table, come from the a12 summary cells. Natural medians are identical across
sites, but each cell's bootstrap endpoints differ slightly.

**By pair type**, subtracting the neutral median:

| Split | cong->incong | incong->cong | incong->incong |
|---|---|---|---|
| test_iid | -5.29 | -4.07 | -0.40 |
| test_font | -2.97 | -3.55 | +1.16 |

These subtype differences are descriptive, without intervals. They are consistent with the phase 0
finding that errors go to the printed word.

**Per template**, conflict minus neutral:

| Split | Template 0 | Template 1 |
|---|---|---|
| test_iid | -3.29 [-5.39, -2.68] | -3.34 [-4.57, -1.38] |
| test_font | -2.57 [-5.73, -1.53] | -1.35 [-3.54, 0.94] |

In phase 0, template 0 carried most of the interference measured in log p(correct). In margin terms
the two templates are similar on test_iid. Template 1 is weaker on held-out fonts, and its interval
includes 0.

**Correct-only check** (design: errors stay in the primary analysis, and correct-only numbers are
reported alongside). This keeps conflict rows where phase 0 (v2 scorer) answered both I and I'
correctly under the same template: 129 of 216 rows on test_iid and 145 of 216 on test_font.

| Split | Natural, conflict minus neutral | Aligned c21 | Aligned c24 |
|---|---|---|---|
| test_iid | -2.16 [-3.03, -0.97] | -0.48 [-0.75, -0.07] | -0.18 [-0.91, 1.18] |
| test_font | -1.08 [-3.70, 0.42] | -0.20 [-0.58, 0.28] | +1.23 [-0.10, 2.25] |

This check ran on the archived group rows. It is not part of the committed summary code.

### Transfer of the ink direction (neutral pairs, pooled templates)

Columns give median dM in nats [95% CI].

| Split | Site, layer | Aligned | Reversed | Oracle | Random | Exchanged | TR | OR | Rule |
|---|---|---|---|---|---|---|---|---|---|
| test_iid | a, 6 | 0.062 [0.047, 0.099] | -0.073 | 16.68 | 0.008 [-0.021, 0.013] | 0.012 [-0.005, 0.021] | 0.004 | 0.99 | yes |
| test_iid | a, 12 | 0.080 [0.058, 0.095] | -0.068 | 16.68 | 0.001 [-0.022, 0.017] | 0.017 [-0.010, 0.035] | 0.005 | 0.99 | yes |
| test_iid | a, 18 | 0.073 [0.062, 0.100] | -0.078 | 16.71 | -0.002 [-0.013, 0.020] | 0.022 [0.005, 0.039] | 0.004 | 0.99 | no (exchanged) |
| test_iid | b, 12 | -0.011 [-0.025, 0.013] | -0.005 | 0.004 [-0.020, 0.021] | -0.007 | | -0.001 | 0.000 | no |
| test_iid | b, 15 | 0.006 [-0.040, 0.016] | -0.021 | -0.007 [-0.046, 0.034] | 0.001 | | 0.000 | -0.000 | no |
| test_iid | b, 24 | 0.030 [0.003, 0.041] | -0.035 | 0.030 [0.025, 0.041] | 0.002 [-0.021, 0.009] | | 0.002 | 0.002 | yes |
| test_iid | c, 21 | 2.71 [2.31, 2.96] | -1.62 | 2.48 | 0.042 [-0.027, 0.065] | | 0.16 | 0.15 | yes |
| test_iid | c, 24 | 10.60 [9.59, 11.04] | -7.52 | 9.11 | -0.046 [-0.150, 0.052] | | 0.63 | 0.54 | yes |
| test_iid | c, 27 | 17.67 [15.99, 17.89] | -13.60 | 16.80 | 0.708 [0.497, 0.907] | | 1.05 | 1.00 | no (random) |
| test_font | a, 6 | 0.057 [0.031, 0.073] | -0.041 | 15.61 | -0.006 [-0.013, 0.000] | 0.016 [-0.011, 0.030] | 0.004 | 1.00 | yes |
| test_font | a, 12 | 0.043 [0.018, 0.069] | -0.048 | 15.64 | -0.006 [-0.022, 0.002] | -0.001 [-0.019, 0.006] | 0.003 | 1.00 | yes |
| test_font | a, 18 | 0.031 [0.017, 0.068] | -0.058 | 15.43 | -0.005 [-0.010, -0.001] | -0.000 [-0.019, 0.006] | 0.002 | 0.99 | no (random) |
| test_font | b, 12 | 0.016 [-0.009, 0.031] | -0.014 | -0.004 [-0.026, 0.010] | -0.006 | | 0.001 | -0.000 | no |
| test_font | b, 15 | 0.020 [-0.009, 0.051] | 0.005 | -0.009 [-0.025, 0.022] | 0.010 | | 0.001 | -0.001 | no |
| test_font | b, 24 | 0.027 [0.012, 0.051] | -0.032 | 0.016 [0.001, 0.067] | -0.005 [-0.012, 0.004] | | 0.002 | 0.001 | yes |
| test_font | c, 21 | 2.50 [2.04, 2.86] | -1.46 | 2.36 | -0.017 [-0.050, 0.015] | | 0.16 | 0.15 | yes |
| test_font | c, 24 | 9.27 [8.58, 10.35] | -6.64 | 8.61 | -0.033 [-0.063, 0.171] | | 0.59 | 0.55 | yes |
| test_font | c, 27 | 16.07 [13.90, 17.96] | -12.52 | 15.62 | 0.550 [0.394, 0.810] | | 1.03 | 1.00 | no (random) |

**Detectability at sites a and b.**
- **Passing cells:** a6, a12 and b24 pass on both splits. a18 fails on both, on exchanged (iid) or
  random (font). b12 and b15 fail on both, with aligned intervals including 0.
- **Size:** in the passing site a and b24 cells, aligned effects are 0.03-0.08 nats, under 0.5% of
  natural, with mirror-image reversed effects.
- **Numerical floor:** cached-write medians are near 0. Inference here is about group medians.
  Individual cached replacements sometimes moved the margin by more than the aligned median: in the
  18 pooled neutral ink cells the largest single-row cached shift is 0.12-0.25 nats. For example, iid
  a6 has a maximum cached shift of 0.181 and an aligned median of 0.062. The cached replacement is a
  separate-pass numerical diagnostic. It does not set a detection threshold for same-pass additive
  writes.

**Task-word oracle.** In pooled neutral cells, replacing the task-word state at the three sampled
layers recovered at most about 0.18% of the natural effect. At b24 the oracle shifts are 0.0305
[0.0247, 0.0413] (iid) and 0.0162 [0.0013, 0.0673] (font), which are small but positive. In single
subtype cells it reaches 0.88% (iid b15 incong->cong).

**Per template** (neutral TR, template 0 / template 1, ranges over the three tested layers):

| Split | Site a | c21 | c24 | c27 |
|---|---|---|---|---|
| test_iid | 0.006-0.007 / 0.003-0.004 | 0.15 / 0.17 | 0.62 / 0.64 | 1.15 / 0.99 |
| test_font | 0.003-0.004 / 0.003-0.004 | 0.15 / 0.17 | 0.58 / 0.60 | 1.08 / 0.97 |

The magnitudes are similar across templates, but individual rule verdicts can differ. Font a6 passes
for template 0 and fails the exchanged control for template 1. Site b passes only for template 1 at
layer 24. The "under 1%" statement for site a applies to pooled neutral cells. One template-0
conflict-subtype cell reaches 1.3% (iid a18 cong->incong).

**Conflict pairs, descriptive.** iid conflict / neutral TR is 0.00151 / 0.00179 at b24,
0.149 / 0.161 at c21 and 0.741 / 0.631 at c24 (font c24: 0.699 / 0.594). At c27 it is 1.27 / 1.05.

The conflict ratio at c24 is higher even though the absolute aligned contrast is negative
(-0.68 nats). The reason is the denominators: natural dM is 13.39 on conflict pairs against 16.81 on
neutral pairs.

**Letter strings** (6 groups, descriptive). They give magnitudes of the same order as neutral words
at sites a and c, for example iid c24 TR 0.557 against 0.631 for neutral. No formal comparison was
made, and at font b15 the two aligned medians have opposite signs.

### Conflict pairs: is the neutral direction attenuated?

The table gives aligned dM_ink, conflict minus neutral, pooled templates, in nats [95% CI].

| Site, layer | test_iid | test_font |
|---|---|---|
| a, 6 | +0.034 [-0.003, 0.059] | +0.019 [-0.004, 0.064] |
| a, 12 | +0.025 [0.004, 0.056] | +0.045 [0.016, 0.083] |
| a, 18 | +0.044 [0.007, 0.060] | +0.052 [0.014, 0.085] |
| b, 12 / 15 / 24 | intervals include 0 | intervals include 0 |
| c, 21 | **-0.72 [-0.99, -0.32]** | -0.37 [-0.77, 0.07] |
| c, 24 | -0.68 [-1.61, 0.21] | +0.39 [-0.79, 1.26] |
| c, 27 | -0.72 [-1.38, 1.14] | +1.16 [-1.15, 3.34] |

**Layer 21 on test_iid.** The attenuation holds for both templates: -0.69 [-1.02, -0.32] and
-0.69 [-0.94, -0.24].

**Later layers.** The paired change in the deficit from layer 21 to layer 24 is +0.04 [-0.92, 0.81] on
test_iid and +0.76 [-0.12, 1.45] on test_font. From layer 21 to layer 27 it is -0.00 [-0.76, 1.48] and
+1.54 [-0.24, 3.50]. These come from groups paired across layers and cohorts resampled independently,
with 1000 resamples.

So the later intervals are wide. They are compatible with a remaining deficit and with restoration.

**By pair type** at c24 on test_iid, aligned dM is 10.66 (cong->incong), 7.43 (incong->cong) and
11.10 (incong->incong), against 10.60 for neutral. The incong->cong pairs keep a large deficit.

### Word question (side effects)

Aligned and reversed writes at site a use the shared visual direction (site a is the same for both
questions). At site c they use the word-prompt direction for that template. Oracle and cached writes
replace states. Word scoring covers only the printed word and its designated competitor, not all 12
word candidates in the design, so the results speak only to that margin.
- **Site a:** pooled aligned dM_word is small, 0.02-0.16 nats in magnitude. The natural word-margin
  change on conflict pair types is about ±2.3 nats, and site a oracles reproduce it (for example
  -2.27 on iid a12 cong->incong).
- **Final token:** aligned dM_word is -0.34 to -0.41 on neutral pairs at layer 24 and about -1.9 to
  -2.0 at layer 27. It reaches ±3.7-4.5 at layer 27 on pairs where the word is one of the inks.

So late final-token writes of the word-prompt recolor direction strongly move the relative preference
between the printed word and the competing ink. These margins cannot say which candidate changed. One
hypothesis, not tested here, is that at layer 27 these directions mostly act on the output logits of
the color words. Applying the ink-prompt direction to word prompts was not tested.

## Interpretation

- **Implementation checks.** Identity writes are exact, no row was excluded, and model provenance
  matches the capture run.
- **Encoding.** At the glyph tokens there is no evidence that color-word conflict degrades the pooled
  encoding of the ink change, on either font set.
- **Ink information in the image tokens.** Replacing all 256 image-token states with those of the
  recolored image reproduces about 95-100% of the recolor effect. This holds for pooled neutral and
  aggregate-conflict ink margins at the three tested layers (6, 12, 18). Single subtype and template
  cells range a little wider, from 0.92 to 1.01. So the information the
  model uses is present in the image-token states.
- **The mean glyph direction does not carry it.** The coverage-weighted mean direction transfers
  under 0.5% in pooled neutral cells, although its cosine with the observed pooled change is about
  0.6-0.7. The data cannot say why. Possible reasons:
  - The weighted write shrinks the pooled shift. The mean Σw²/Σw over test masks is about 0.31; no
    full-size write was tested.
  - The causal signal is on background tokens.
  - The signal is in a spatial pattern or in components that the broadcast mean write does not
    reproduce.
- **Task-word token.** Replacing the task-word state alone recovers at most about 0.18% of the
  pooled neutral effect. A one-token replacement cannot rule out a redundant or distributed
  contribution through this token.
- **Final token.** Writes at the final token recover an increasing fraction of the natural margin
  shift at the three sampled layers: aligned TR 0.16, 0.63 and 1.05, and OR 0.15, 0.54 and 1.00
  (iid neutral). These ratios combine the edit with the remaining network's sensitivity, so they do
  not measure how complete a representation is. Layers 21 and 24 pass the rule. Layer 27 fails it on
  the random control, and its effects look partly non-specific.
- **Readout interference.**
  - In the descriptive subtype table, the real recolor moves the margin 3-5 nats less when the
    printed word names one of the inks.
  - The pooled all-conflict contrast excludes 0 on both splits.
  - The pooled correct-only contrast also excludes 0 on test_iid. It averages the surviving rows,
    whose subtype and template weights change: 27 of the 129 iid rows use template 0.
  - Writing the neutral direction at c21 gives a smaller absolute ink-margin shift on test_iid
    conflict pairs.

  This shows that conflict and neutral images respond differently to the same final-token
  intervention. It does not locate where the interference arises. The receiver states already differ
  between the cohorts, and so do the sampled ink pairs. Either difference can change the response to
  an added vector even if the interference arose earlier.
- **Location unresolved.** Whether a write at layer 24 or 27 restores the neutral effect is not
  resolved. The design's localization step therefore remains open. A denser layer grid and more
  neutral groups are possible follow-ups, but they would not by themselves rule out the receiver-state
  and ink-pair alternatives.
- **Template.** The two templates show the same pattern of magnitudes. Phase 0's large template
  difference in log p(correct) does not appear in the final-token transfer ratios.

## Limitations

- **Dev-selected layers.** Dev chose the top three layers per site, so the late site c layers were
  chosen because they transfer. Intermediate layers (for example 22-23) were not measured.
- **Small neutral reference.** It is 12 groups per split with two neutral test words. Neutral and
  color words also differ in identity and glyph statistics (see phase 0). Cohorts are compared by
  medians, not matched on ink pair, font or length. The incong->incong subtype is closest to neutral,
  which suggests that word-ink overlap drives the deficit, but no subtype intervals were computed.
- **Different token sets.** At site a, the oracle and cached writes replace all image tokens, while
  aligned writes touch only glyph tokens. The oracle result does not localize the signal to glyph
  tokens.
- **Numerical floor.** Single cached replacements move the margin by up to 0.25 nats in bf16, which
  is more than the site a and b aligned medians. The site a and b effects rest on group-median
  inference.
- **Word-question coverage.** It was scored without site b and without random writes, and the
  competitor rule was changed for incongruent->congruent rows (see Method).
- **Correct-only check.** It was computed outside the committed summary code, by joining the phase 0
  v2 rows.
- **Mask factor.** The coverage factor 0.31 comes from regenerating the dataset locally. Local font
  rendering may differ slightly from Burst.

## GPU use

Phase 1 Slurm elapsed time is 24:38 (capture and geometry), 13:42 (sweep) and 69:50 (test), which is
1.80 GPU-hours on one GPU. Phase 0 reported 0.60 GPU-hours, but under a different convention: timed
score commands only, excluding smoke job 53024 and time outside those commands. The accounted subtotal
is therefore 2.40 GPU-hours. True allocation use against the 8 GPU-hour cap is somewhat higher, because
of the untimed phase 0 job time and the smoke run. Total cap consumption is left open.

## Appendix: dev sweep (layer-selection audit)

The design reports test numbers only. These dev values are shown only to document the layer choice.
They are neutral pooled-template TRs on 24 dev groups (12 neutral, 12 color), ink question.

| Site | Layers ranked (TR) |
|---|---|
| a | 18 (0.008), 12 (0.007), 6 (0.007), 9 (0.006), 21 (0.006), 15 (0.005), 0 (0.005), 3 (0.005), 24 (0.002), 27 (0.000) |
| b | 15 (0.003), 24 (0.003), 12 (0.001), 27 (0.000), then 9, 21, 3, 18, 6, 0 (approximately -0.0012 to -0.0003) |
| c | 27 (0.99), 24 (0.58), 21 (0.14), 18 (0.007), 15 (0.003), 0-12 (about 0) |

Writes at layer 27 at sites a and b have exactly zero effect, because no later layer reads those
positions.
