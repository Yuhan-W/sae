# Q4 phase 0 and 0b: reach and position behavior in Qwen2-VL

Date: 2026-12-08. Design: `docs/experiments/2026-12-07-q4-affordance.md` (sections Phase 0 and Phase 0b).
Code: `experiments/affordance/` (run identities record source hashes). Model:
Qwen2-VL-7B-Instruct, revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, bf16, one A100 40GB on NYU Burst.
Dataset v1 `8b96b3433c6c8cd4...` (train 60 groups, dev 30; test_iid and test_shift rendered but unscored and sealed).

## Question

Phase 0 asks whether the model answers reach questions from scene geometry (an arm of maximum length \(L\)
rotating about a pivot reaches a button at distance \(d\) iff \(m=L-d\geq0\)) and whether it answers a
button-position check. Phase 0b, added after the v1 result, is a pre-registered train-only repair pilot that
tests whether grounded wording, counterbalanced answer order or higher-salience rendering restore
geometry-dependent answers.

**Outcome.** No clear repair. Reach balanced accuracy was close to chance (about 0.52) under both tested
wordings, and answers were dominated by question- and option-order priors. P1 always chose the first-listed side
on the pin-relative left/right question, and first-listed choices also predominated on image-half probes, while
an above/below probe was answered correctly on 96.5% of trials.
Following the frozen selection rule the pilot winner is P1 wording on the original rendering (P1_S0); it does
not pass the agreement-image localization screen.

## Runs

| Run | Local run ID (prefix) | Rows | Status |
| --- | --- | ---: | --- |
| v1 smoke (3 dev groups) | unverified (not archived) | 126 | check only |
| v1 dev, P0 forward order | `16a915d0` | 1,260 | reported |
| v1 train, P0 forward order | `bd0bf787` | 2,520 | reported |
| 0b train P0, counterbalanced | `854feaef` | 2,520 | reported |
| 0b train P1, counterbalanced | `bf57f36d` | 2,520 | reported |
| 0b train probes (S0) | `185a9cc7` | 2,016 | reported |
| 0b train descriptions (S0) | `S0/descriptions/descriptions.json` | 8 | reported |

The original run outputs are archived separately under
`runs/q4_affordance/` (not tracked). All scored candidate forms were single tokens, and there were no ties. Median
candidate mass rounded to 0.998 in the four full judgment runs. Minima were 0.786 for v1 dev, 0.692 for v1 train,
0.777 for pilot P0 and 0.788 for pilot P1. Across the 2,016 probe rows, the median was 0.984 and the minimum was
0.121. The judgment summaries report zero exclusions. Prespecified eligibility excluded 42 dot-half images and
210 base-half images from the probes. Free descriptions have no candidate mass.

## v1 result (original prompts, forward order)

Estimates are stratified over the 15 geometry cells (equal weights) with Welch intervals. Slopes regress aligned
log-odds (clipped at ±20) on the physical predictor \(m/16\), from the three endpoints of each edit family.
Computed by the v1 analysis code (before the phase 0b estimator changes).

| Quantity | dev | train | dev null q95 floor |
| --- | --- | --- | --- |
| Reach balanced accuracy | 0.521 [0.500, 0.543] | 0.520 [0.504, 0.537] | 0.521 |
| Radial slope | 0.018 [0.002, 0.033] | 0.010 [0.003, 0.016] | 0.009 |
| Arm slope | 0.018 [0.005, 0.032] | 0.015 [0.006, 0.023] | 0.008 |
| Disagreement accuracy | 0.47 (no interval: one group per cell) | 0.50 [0.22, 0.78] | 0.733 |
| Arc pairs both correct | 0.00 | 0.00 | — |

On train, negative reach questions ("out of reach?") were answered Yes on every trial at every margin; positive
questions were answered No on 80-90% of trials, with the Yes rate rising from about 0.04-0.13 below zero to
0.14-0.23 at or above zero. Position was answered Left on 837/840 trials (99.6%). Both aggregate v1 family slopes
were positive on train and dev, at about 0.01-0.02 log-odds per 16 px, against answer priors of several tenths of
a log-odds unit.

## Phase 0b pilot (train only)

Pre-registered in the design before scoring. Two wordings (P0 = v1 text; P1 = names only visible things by
color and shape) on the original rendering S0. The answer order was counterbalanced: templates A and B take
opposite orders on every image, assigned by stratum. The higher-salience rendering S1 was omitted under the frozen admission rule.
On the saved S1 train masks, the measured arm-area ranges for 80 and 96 px were disjoint (the design requires
overlap). The pre-GPU audit also found that every S1 train arm mask lost visible coverage at the base edge.
These admission failures triggered omission of both S1 variants before scoring, so the pilot supplies no
behavioral estimate of the rendering change.

| Variant | Reach balanced accuracy | Radial slope | Arm slope | Agreement-image localization | Disagreement accuracy | Arc signed shift |
| --- | --- | --- | --- | --- | --- | --- |
| P0_S0 | 0.518 [0.502, 0.534] | 0.013 [0.006, 0.020] | 0.003 [-0.004, 0.010] | 0.549 [0.478, 0.619] | 0.37 [0.24, 0.50] | 0.028 [0.002, 0.055] |
| P1_S0 | 0.520 [0.495, 0.544] | 0.013 [0.007, 0.020] | -0.003 [-0.010, 0.003] | 0.500 [0.325, 0.675] | 0.50 [0.25, 0.75] | 0.171 [0.121, 0.221] |

Paired train contrast P1 − P0 (per group, stratified): reach balanced accuracy +0.002 [−0.028, 0.032]; difference in
within-group minimum family slope −0.002 [−0.010, 0.006]. Neither variant reached the 0.80 localization screen, so both were ranked by
reach balanced accuracy and P1_S0 was selected (`runs/q4_affordance/pilot0b/report/frozen_selection.json`).
The winner's train score is the maximum of two and is optimistic; it is not a validation result.

**Order effects.** Under P1 the model chose the first-listed side on all 840 pin-relative position trials, so
accuracy is 1.0 or 0.0 by template × truth × order cell. Under P0 the first-listed side was chosen on 52-100% of
trials across template × truth × order cells. P0 answered Yes on all 840 negative-question trials. For P1
positive template B, the Yes rate was 6/210 with Yes listed first and 208/210 with No listed first, across the
groups assigned to each order. Across margin bins, mean normalized p(Yes) ranged from 0.419 to 0.436 for P0
positive questions and 0.441 to 0.462 for P1; the negative-question ranges were 0.641-0.658 and 0.559-0.567.

**Grounding probes** (no reach preamble, both orders per eligible image):

| Probe | Eligible / 420 | Equal-order accuracy | First-listed choice rate |
| --- | ---: | ---: | ---: |
| Which half contains the dot (left/right) | 378 | 0.569 | 0.929 |
| Which half contains the dark circle (left/right) | 210 | 0.529 | 0.971 |
| Dot above or below the dark circle | 420 | 0.965 | 0.535 |

First-listed choices predominated on the dot-half (92.9%) and base-half (97.1%) probes, although nearly every
departure from the first-listed choice was correct (53 of 54 for the dot, 12 of 12 for the dark circle). On the
vertical probe, accuracy was 811/840 (96.5%); even with the correct word listed second, accuracy was 203/210 for
Above and 188/210 for Below. Exactly 210 images had each truth and every image received both orders, so a
constant word or list-position response does not explain vertical accuracy. Because the base stays near the
horizontal midline, the model could use the dot's absolute vertical location rather than the relation.
Free descriptions of eight reference images name the objects' colors and vertical layout (for example "a red
circle located at the top center", "a red ball ... at the bottom") and interpret the scene as a pool cue and
ball, a stick figure or a robot; none mentions reach.

## Interpretation

1. Reach balanced accuracy was close to chance under both tested wordings. On the 60 paired train groups, P1
   changed balanced accuracy by +0.2 percentage points relative to P0 (95% interval −2.8 to +3.2). The pilot
   found no clear improvement from this wording change; modest effects in either direction are not excluded.
2. Left/right answers in this prompt format are dominated by option order, including on image-half questions
   that need no relational reasoning, although departures from the first-listed choice were nearly always
   correct. The vertical probe rules out a constant word or list-position response as the explanation for
   vertical accuracy. These controls leave open which visual cue the model used vertically and what caused the
   horizontal difficulty.
3. In the counterbalanced pilot, both radial slopes were about +0.013 log-odds per 16 px, while both arm-slope
   intervals included zero. Radial edits sometimes changed the chosen answer: for positive questions, at least
   one radial endpoint differed from its reference in 21/120 group-template pairs under P0 and 3/120 under P1.
   Overall reach accuracy remained close to chance.
4. These conclusions are limited to this model, these images and prompts, and this answer format. S1 was not
   tested, so salience was not varied.

## Consequences for the design

As frozen in the design: phase 1 (representation readout across edit families) proceeds on frozen P1_S0
regardless of behavioral gate outcomes. The `test_iid` reach gate determines eligibility for confirmatory phase 2
reach analyses. Optional `test_shift` analyses follow IID completion and require the shift split's own reach gate
and sufficient remaining budget. A failed position gate leaves position specificity unresolved. Both tests remain
sealed.
**Winner dev calibration (P1_S0, counterbalanced, 30 dev groups, 1,260 rows, local run
`runs/q4_affordance/winner_P1_S0_dev`).** Floors were recomputed on the winner with the frozen permutation draws
(2,000 nulls, seed 20261211), groups, weights and clipping
(`runs/q4_affordance/winner_P1_S0_dev/phase0_calibration.json`). These are dev observations and floors, not a
gate result; no test split was scored.

| Quantity | dev observation | Floor or threshold |
| --- | --- | --- |
| Reach balanced accuracy | 0.515 [0.481, 0.549] | 0.523 (dev null q95) |
| Radial slope | 0.0115 [0.0022, 0.0208] | 0.0062 |
| Arm slope | -0.0089 [-0.0173, -0.0004] | 0.0062 |
| Disagreement accuracy | 0.50 (no interval: one group per cell) | 0.50 (position floor) |
| Arc signed shift | 0.187 [0.076, 0.299] | 0 (fixed design threshold) |
| Arc pairs both correct | 0.00 | — |

On dev the arm slope is negative and its interval excludes zero, unlike the near-zero pilot arm slopes on
train.

## Reproduction

The v1 table uses the archived dev and train `phase0_summary.json` files and the archived dev
`phase0_calibration.json`. To compare the current estimator with the archive, run `summarize` with `--output`
pointing to a separate file. Regenerate the pilot report into a fresh directory so the report bound to
`frozen_selection.json` stays inspectable.

```
python -m experiments.affordance.phase0 summarize --scores runs/q4_affordance/behavior_train --data data/affordance/v1 --output /tmp/q4_train_summary_current.json
python -m experiments.affordance.pilot0b report --variants P0_S0=runs/q4_affordance/pilot0b/S0/P0 P1_S0=runs/q4_affordance/pilot0b/S0/P1 --probes S0=runs/q4_affordance/pilot0b/S0/probes --descriptions S0=runs/q4_affordance/pilot0b/S0/descriptions --output runs/q4_affordance/pilot0b/report_regen
```
