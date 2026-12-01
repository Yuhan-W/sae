# Q1 design: does the fixed u_F21 steering vector generalize?

Date: 2026-12-01. Follows `docs/results/2026-11-30-q1-sae-v2-and-direction.md` and
`docs/results/2026-12-01-q1-swap-mechanism.md`. Status: approved by the user on 2026-12-01.

## Question
On the original test set, one fixed vector c * u_F21 (the same for every image) written at the final
prompt token, layer 21, flips 105 of 120 answers to the other side. Is that a general "which side"
switch in Qwen2-VL-7B, or does it only work for the two question templates and the scene style it
was fit on?

## What stays fixed
- Model, revision, dtype, layer 21, final prompt token.
- u_F21 and the scale c are taken from the existing fit (dev split, original templates and scenes).
  Nothing is refit on the new conditions for the main test.
- Scoring as before: M_sel = log p(other side's shape) - log p(asked side's shape), outcome counts over
  the six shapes, group-bootstrap 95% CIs.
- Sign: the vector is applied with the orientation that pushes toward the side not asked about, the
  same rule the existing constant-steering condition uses for each template.

## New conditions (all held out: never used to fit u_F21 or c)
Each condition has 60 groups x its templates, new shape quadruples, seed disjoint from earlier data.

1. T: new question wordings, original scene style. Three paraphrases:
   "Which shape is on the {side} side of the image?", "Name the shape that is on the {side}.",
   "On the {side}, what shape do you see?" (the position word is "left" or "right"; the final prompt
   token is located by the existing chat template).
2. S: original templates, shifted scenes. Within what `dataset.render()` supports: different object
   radius range, different background colors, and horizontal jitter of the two objects. The exact
   knobs are set after reading the generator; nothing outside its current options.
3. TS: new wordings and shifted scenes together.

Per row and condition, run:
- baseline (no edit); must be correct for the row to count, as before;
- raw: full donor final-token state at L21 (the in-condition reference);
- const: the fixed c * u_F21 from the original fit;
- const_refit: c' * u'_F21 refit on this condition's dev half (an upper reference, reported only);
- random: a random unit direction at the norm of const (5 draws).

Also report cos(u_F21, u'_F21) per condition.

## Pre-registered reading (per condition, test half)
- Generalizes: const flips at least 70% of included rows AND reaches at least 50% of raw's median
  M_sel shift, AND random flips at most 5%.
- Partial: const flips 30-70%, or meets the flip bar but not the 50% shift bar.
- Does not generalize: const flips under 30%.
- Supporting, not deciding: cos(u_F21, u'_F21) >= 0.7 says the same direction is used; a refit that
  works while the original does not says the switch exists but its direction moves.
If baseline accuracy in a condition falls under 80%, that condition is reported as "model fails the
task" and not judged.

## Budget
Estimate 0.5 GPU-hours, smoke test (4 groups per condition) about 0.1, cap 1.5 GPU-hours.

## Implementation (committee, standard tier)
1. Extend `selection_pairs.py` with held-out template lists and scene-shift options (or a new small
   generator module), keeping the existing data untouched.
2. New `experiments/visual_binding/selection_steer_generalize.py`.
3. `q1v4_generalize.sbatch` with a GROUPS_LIMIT smoke mode, as before.
CPU tests with the tiny random Qwen2-VL fixture. Ask before commit or push.
