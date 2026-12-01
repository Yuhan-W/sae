# Q1 steering-vector generalization: results

Date: 2026-12-01. Branch: `q1-selection-interchange`.
Design: `docs/experiments/2026-12-01-q1-steering-generalization.md`.
Code: `experiments/visual_binding/selection_pairs_ood.py`, `experiments/visual_binding/selection_steer_generalize.py`, `experiments/visual_binding/q1v4_generalize.sbatch`.
Run: Burst job 51454, A100, 1095 s for the evaluation step (18 min wall). Output: `runs/q1_v4/generalize` on Burst.
Smoke run: job 51160, 4 groups per condition, about 6 min, output `runs/q1_v4/generalize_51160`.
Jobs 51150 and 51305 were requeued and held by Slurm (`user_env_retrieval_failed`) on nodes b-19-66 and b-19-166 before running any code; they were cancelled, and 51454 was submitted with those nodes excluded.
GPU use for this task: about 0.4 GPU-hours (cap was 1.5).

## Question

In the original Q1 data, adding a fixed vector c * u_F21 to the receiver's final-token residual at layer 21 flips the selected shape to the donor's choice.
Does the same fixed vector, fit only on the original data, still work when the question wording changes, the scene changes, or both?

## Setup

Three new datasets, 60 dev + 60 test groups each, with every (donor-left, content, original, transfer) quadruple from the original data excluded:

| Condition | Change from the original data | Pairs per group |
|---|---|---:|
| T | three held-out question templates, each ending with " Answer with one word." | 3 |
| S | original two templates; circle radius from (0.15, 0.165, 0.18) and three new background colors | 2 |
| TS | both changes | 3 |

Horizontal position jitter was planned for S but `dataset.render` does not support it, so S changes only radius and background.
Some (content, original, transfer) triples repeat from the original data by construction; only full quadruples are new.

Edits at layer 21, final token, on the test split:

- `baseline`: no edit.
- `raw`: write the donor's final-token state (upper reference).
- `const`: add c * u_F21, with u_F21 and c refit on the original dev split (same procedure as the earlier fit).
- `const_refit`: add c' * u'_F21, refit on the new condition's dev split.
- `random`: five fixed random unit directions at the same norm.

Pre-registered verdict rules (from the design): Generalizes if `const` flips at least 70% of included pairs, reaches at least 50% of `raw`'s median shift, and random directions flip at most 5%. Partial at 30-70%, Does not generalize below 30%, Model fails task if baseline accuracy is below 80%.
Direction cosine cos(u_F21, u'_F21) >= 0.7 is supporting evidence only.

## Results

| Condition | Baseline accuracy | Included pairs | cos(u_F21, u'_F21) | Verdict |
|---|---:|---:|---:|---|
| T | 100.0% | 180/180 | 0.979 | Generalizes |
| S | 100.0% | 120/120 | 0.994 | Generalizes |
| TS | 100.0% | 180/180 | 0.977 | Generalizes |

| Condition | Edit | Median selection shift [95% CI] | Fraction of raw | Flip rate | original | transfer | content | other |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| T | `raw` | 18.25 [17.51, 20.06] | 1.00 | 100.0% | 0 | 180 | 0 | 0 |
| T | `const` | 14.09 [13.71, 14.60] | 0.77 | 95.6% | 8 | 172 | 0 | 0 |
| T | `const_refit` | 14.07 [13.63, 14.66] | 0.77 | 96.1% | 7 | 173 | 0 | 0 |
| T | `random` | 0.37 [0.24, 0.44] | 0.02 | 0.0% | 900 | 0 | 0 | 0 |
| S | `raw` | 21.47 [20.14, 22.57] | 1.00 | 97.5% | 0 | 117 | 3 | 0 |
| S | `const` | 16.19 [15.59, 16.81] | 0.75 | 91.7% | 10 | 110 | 0 | 0 |
| S | `const_refit` | 16.34 [15.78, 16.94] | 0.76 | 91.7% | 10 | 110 | 0 | 0 |
| S | `random` | 0.36 [0.29, 0.42] | 0.02 | 0.0% | 600 | 0 | 0 | 0 |
| TS | `raw` | 18.51 [17.03, 19.73] | 1.00 | 99.4% | 0 | 179 | 1 | 0 |
| TS | `const` | 14.43 [13.71, 15.06] | 0.78 | 96.7% | 6 | 174 | 0 | 0 |
| TS | `const_refit` | 14.38 [13.80, 15.08] | 0.78 | 95.6% | 8 | 172 | 0 | 0 |
| TS | `random` | 0.34 [0.24, 0.47] | 0.02 | 0.0% | 900 | 0 | 0 | 0 |

Baselines produce zero shift and keep every original answer in all three conditions.

## Interpretation

- The fixed c * u_F21 vector from the original data generalizes under every pre-registered criterion in all three conditions: 92-97% flips, 75-78% of the raw shift, 0% random flips.
- Refitting on the new data finds nearly the same direction (cosine 0.98-0.99) and gives the same effect as the original vector. The steering works because the model uses the same direction, not because a different direction happens to work.
- Every non-flip under `const` is an `original` outcome, never `content` or `other`. The vector either moves the answer to the donor's choice or leaves it alone. This fits the threshold reading from the swap experiment: a single median c falls short for a few pairs that need a larger push. This is a guess; c was not varied per pair here.

## Limits

- The shifts stay inside the same task family: two objects, a left/right position question, the same shape vocabulary. Baseline accuracy is 100% everywhere, so these are easy shifts for the model.
- S changes only radius and background. Object positions, object count, and image layout are unchanged.
- The new templates still ask about the same spatial relation; they test wording, not a different relation.
- One layer (21) and one model.

## Reproduce

```bash
cd /scratch/jm11683/sae
GROUPS_LIMIT=4 sbatch experiments/visual_binding/q1v4_generalize.sbatch   # smoke
sbatch experiments/visual_binding/q1v4_generalize.sbatch                  # full
```
