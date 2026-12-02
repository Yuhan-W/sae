# Q1 steering-vector generalization: results

> Code, data and design docs for this note are archived on branch `q1-selection-interchange`; Q1 has been handed over to Yuhan.

Date: 2026-12-01. Branch: `q1-selection-interchange`.
Design: `docs/experiments/2026-12-01-q1-steering-generalization.md`.
Code: `experiments/visual_binding/selection_pairs_ood.py`, `experiments/visual_binding/selection_steer_generalize.py`, `experiments/visual_binding/q1v4_generalize.sbatch`.
Run: Burst job 51454, A100, 1095 s for the evaluation step (18 min wall). Output: `runs/q1_v4/generalize` on Burst.
Smoke run: job 51160, 4 groups per condition, about 6 min, output `runs/q1_v4/generalize_51160`.
Jobs 51150 and 51305 were requeued and held by Slurm (`user_env_retrieval_failed`) on nodes b-19-66 and b-19-166 before running any code; they were cancelled, and 51454 was submitted with those nodes excluded.
GPU use for this task: about 0.4 GPU-hours (cap was 1.5).

## Question

In the original Q1 test data, adding one fixed vector c * u_F21 to the receiver's final-token residual at layer 21 moved 105 of 120 answers to the shape on the receiver's other (right-hand) side, the side the donor asked about.
Does the same fixed vector, fit only on the original data, still do this when the question wording changes, the scene changes, or both?

## Setup

Three new datasets, 60 dev + 60 test groups each, with every (donor-left, content, original, transfer) quadruple from the original data excluded:

| Condition | Change from the original data | Pairs per group |
|---|---|---:|
| T | three held-out question templates, each ending with " Answer with one word." | 3 |
| S | original two templates; object radius (fraction of image size) from (0.15, 0.165, 0.18) instead of (0.105, 0.12, 0.135), and three new background colors | 2 |
| TS | both changes | 3 |

Deviations from the written design:

- Group counts: the design describes 60 groups per condition and evaluation on the test half (30 test groups). The implementation plan used 60 dev + 60 test groups per condition, so each condition has twice as many test groups as the design implies. The decision thresholds are unchanged.
- Direction and scale: the design takes u_F21 and c from the existing fit. Here they were recomputed on the original dev split with the same procedure (first right-singular vector of the dev final-token edits, oriented to a positive mean projection; c is the median projection). The recomputed vector was not compared numerically with the archived fit, so the verdicts below apply to the recomputed vector.
- Horizontal position jitter was planned for S, but `dataset.render` does not support it, so S changes only radius and background.

All 120 ordered (content, original, transfer) triples of distinct shapes already occur in the original data (it uses every one of them), so only the donor-left shape differs: full quadruples are new, triples are not.

In every pair the receiver is asked about the left object and the donor about the right object. A pair is included only when both the receiver and the donor baseline answers are correct.

Edits at layer 21, final prompt token, on the test split:

- `baseline`: no edit.
- `raw`: write the donor's final-token state (upper reference).
- `const`: add c * u_F21 from the original dev split (see the deviation above).
- `const_refit`: add c' * u'_F21, refit with the same procedure on the new condition's dev split.
- `random`: five fixed random unit directions, each scaled to the norm of the `const` edit.

Pre-registered verdict rules (from the design): Generalizes if `const` flips at least 70% of included pairs, reaches at least 50% of `raw`'s median selection shift, and random directions flip at most 5%. Partial if `const` flips 30-70%, or meets the 70% flip bar but not the 50% shift bar. Does not generalize if `const` flips under 30%. Model fails task if baseline accuracy is below 80%.
The direction cosine cos(u_F21, u'_F21) >= 0.7 is supporting evidence only and does not decide the verdict.

## Results

| Condition | Baseline accuracy | Included pairs | cos(u_F21, u'_F21) | Verdict |
|---|---:|---:|---:|---|
| T | 100.0% | 180/180 | 0.979 | Generalizes |
| S | 100.0% | 120/120 | 0.994 | Generalizes |
| TS | 100.0% | 180/180 | 0.977 | Generalizes |

Selection margin: log p(transfer) - log p(original), where transfer is the receiver's right-hand shape and original its left-hand shape. The selection shift is the change of this margin from the unedited baseline.
Shifts are averaged within each group; the table gives the median over groups and a group-bootstrap 95% CI. Fraction of raw is the ratio of medians.
Flip rate and outcome counts are over included pairs; for `random` they count pair-by-direction trials (five directions per pair).
Outcomes: original (receiver's left shape), transfer (receiver's right shape), content (the donor's right shape, i.e. the donor's own answer), other.

| Condition | Edit | Median selection shift [95% CI] | Fraction of raw | Flip rate | original | transfer | content | other |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| T | `baseline` | 0.00 [0.00, 0.00] | 0.00 | 0.0% | 180 | 0 | 0 | 0 |
| T | `raw` | 18.25 [17.51, 20.06] | 1.00 | 100.0% | 0 | 180 | 0 | 0 |
| T | `const` | 14.09 [13.71, 14.60] | 0.77 | 95.6% | 8 | 172 | 0 | 0 |
| T | `const_refit` | 14.07 [13.63, 14.66] | 0.77 | 96.1% | 7 | 173 | 0 | 0 |
| T | `random` | 0.37 [0.24, 0.44] | 0.02 | 0.0% | 900 | 0 | 0 | 0 |
| S | `baseline` | 0.00 [0.00, 0.00] | 0.00 | 0.0% | 120 | 0 | 0 | 0 |
| S | `raw` | 21.47 [20.14, 22.57] | 1.00 | 97.5% | 0 | 117 | 3 | 0 |
| S | `const` | 16.19 [15.59, 16.81] | 0.75 | 91.7% | 10 | 110 | 0 | 0 |
| S | `const_refit` | 16.34 [15.78, 16.94] | 0.76 | 91.7% | 10 | 110 | 0 | 0 |
| S | `random` | 0.36 [0.29, 0.42] | 0.02 | 0.0% | 600 | 0 | 0 | 0 |
| TS | `baseline` | 0.00 [0.00, 0.00] | 0.00 | 0.0% | 180 | 0 | 0 | 0 |
| TS | `raw` | 18.51 [17.03, 19.73] | 1.00 | 99.4% | 0 | 179 | 1 | 0 |
| TS | `const` | 14.43 [13.71, 15.06] | 0.78 | 96.7% | 6 | 174 | 0 | 0 |
| TS | `const_refit` | 14.38 [13.80, 15.08] | 0.78 | 95.6% | 8 | 172 | 0 | 0 |
| TS | `random` | 0.34 [0.24, 0.47] | 0.02 | 0.0% | 900 | 0 | 0 | 0 |

## Interpretation

- The fixed vector c * u_F21, recomputed on the original dev split, meets every pre-registered Generalizes criterion in all three conditions: it moves 92-97% of answers to the receiver's right-hand shape (172/180, 110/120, 174/180), reaches 75-78% of the raw median shift, and the norm-matched random directions flip none of the 2400 trials.
- The directions refit on each new condition's dev split align closely with the original-data direction (cosine 0.979, 0.994, 0.977), and refitting gives similar aggregate shifts and flip rates (for example TS: median 14.43 with 174/180 transfers for `const`, 14.38 with 172/180 for `const_refit`). Whether the same pairs flip under both vectors was not analyzed.
- Every pair that does not flip under `const` keeps its original answer (8, 10 and 6 pairs); none moves to `content` or `other`. This is consistent with a threshold along u_F21, where a single median c is too small for some pairs; it was not tested here, because c was not varied per pair.

## Limits

- The shifts stay inside the same task family: two objects, a left/right position question, the same shape vocabulary. Baseline accuracy is 100% everywhere, so these are easy shifts for the model.
- Direction asymmetry: every receiver was asked about the left and every donor about the right, so the test shows steering from a left question toward the right-hand shape only. It cannot tell a general "switch to the unasked side" from a fixed push toward the right. The reverse direction (right question, steering toward the left-hand shape) is a follow-up.
- S changes only radius and background. Object positions, object count, and image layout are unchanged.
- The new templates still ask about the same spatial relation; they test wording, not a different relation.
- The verdicts apply to the recomputed original-dev vector, which was not compared numerically with the archived fit.
- One layer (21), one model, and one seed for the direction fits.

## Reproduce

```bash
cd /scratch/jm11683/sae
GROUPS_LIMIT=4 sbatch experiments/visual_binding/q1v4_generalize.sbatch   # smoke
sbatch experiments/visual_binding/q1v4_generalize.sbatch                  # full
```
