# Q1 follow-up: better text SAEs and the shared side direction

Date: 2026-11-30. Follows `docs/results/2026-11-30-q1-selection-interchange.md` (commit 73b6908,
branch `q1-selection-interchange`). GPU budget for this follow-up: 1.5 GPU-hours (hard cap 2.0).

## Why
1. Phase B's text SAEs (width 4096, k 32, 2000 steps, 56k tokens) had 74-77% dead latents, so
   "SAE latents do not carry the selection edit compactly" may be an artifact of a small SAE.
2. The swapped-site control flipped 89/120 answers at final L21, suggesting the final token and
   the position word share a "which side" code. We have not measured whether the L21 final-token
   PCA-1 direction equals the position-word direction.

## Diagnosis of the dead latents (from reading the code)
- Training text is 3200 prompts from two templates: about 17 question tokens each, nearly the
  same words every time. The only variation is the image. A 4096-latent dictionary on such a
  low-diversity distribution will leave most latents unused whatever the loss.
- AuxK is on (coef 1/32, aux_k defaulting to 2k = 64, dead after 200 steps) but `--aux-k` is not
  exposed on the CLI and there is no resampling.
- Dead fraction is measured on the validation split (about 5.6k tokens), a coarse estimate.

So more data of the same kind may not help much. The plan tests three fixes separately.

## Arms (SAE selection stage, layer 21, seed 0, width 4096, k 32)
| Arm | Data | Anti-dead |
|---|---|---|
| A | task tokens, up to 10x (target 4000 groups; reduce to 2000 if the smoke timing says the collection would exceed 35 min) | default AuxK (1/32) |
| B | same as A | AuxK coef 1/4, aux_k 256, dead-latent resampling every 1000 steps until 60% of training |
| C | A's task tokens + generic English text tokens (about 1M, from public-domain books), mixed so task tokens are 30% of each batch on average | same as B |

Steps: 8000, batch 4096, lr 5e-4. Report val FVU, L0, dead fraction on (i) held-out task tokens
and (ii) the arm's own validation mix, and dead fraction measured over the full training set.

Pre-registered choice of arm (before any decomposition is run): among arms with task-val FVU
<= 0.01, pick the one with the lowest own-mix dead fraction measured over the training set; if
two are within 2 points, pick the simpler (A < B < C). Then train seeds 1 and 2 of the chosen
arm at L21, and seeds 0-2 at L12. Success criterion for "better SAE": dead fraction < 10%.

## Decomposition rerun
`selection_decompose` unchanged, with the 3 new SAEs per site, at final@L21 and position@L12, on
`runs/q1_selection/data_g60x60` (dev for ranking/PCA, test for reporting), ks 1,4,16,64, 5 random
draws. Same 80%-of-raw rule, consistent across 3 seeds.

## Direction comparison (new script `selection_direction_compare.py`)
Directions, all fit on dev as the first right-singular vector of the stacked edits dh = h_d - h_r
(uncentered, as in `fit_selection`), oriented so the mean dev projection is positive:
- u_F21: final token, layer 21. u_P21: position word, layer 21. u_P12: position word, layer 12.
- Also u_F21_same: final token L21, same-query condition (donor image asked "left").

Geometry (no GPU beyond dev forwards): pairwise cosines; principal angles between top-4
subspaces; for each new SAE, max |cos| between u_F21 and any decoder column, and the rank of that
latent in the decomposition ranking.

Patching on test, receiver final token L21 unless noted, additive edits; score as in
`selection_decompose` (median dM_sel over groups, group bootstrap CI, fraction of raw):
1. `raw` (dh_F21).
2. `proj_F21`: (dh . u_F21) u_F21 (reproduces PCA-1).
3. `proj_P21`: (dh . u_P21) u_P21, i.e. only the part of the final-token edit along the
   position-word direction.
4. `proj_P12`: same with u_P12.
5. `const_F21`, `const_P21`: a fixed vector c * u with c = median dev projection of dh_F21 on u
   (the same for every group; tests a donor-free steering direction).
6. `rand1`: projection on a random unit direction (5 draws), norm-matched to `proj_F21`.
7. `proj_F21_samequery`: same-query edit projected on u_F21 (the PCA-1 same-query control; the
   full residual swap leaked 1.85 nats here).
8. Reverse at position@L12: `proj_F21_at_P12`: (dh_P12 . u_F21) u_F21 written at the position
   word, layer 12, vs `raw` there.

Interpretation: if cos(u_F21, u_P21) is high (> 0.5) and `proj_P21` recovers >= 50% of raw, the
final token reuses the position-word side code. If cosines are near 0 (random baseline about
1/sqrt(3584) = 0.017) and `proj_P21` recovers little, the swapped-site flip came from something
else in the position-word state.

## Compute plan
Smoke: 4 groups, all scripts, 30 min cap. Full: collection (<= 35 min), SAE training (5 arms x
~3 min on A100), two decompositions (about 25 min each at 60 groups based on 47928 timing; check),
direction comparison (<= 15 min). Log GPU time per job.

## Revision (after reading job 47928 timing)
47928 timing: collection of 400 groups = 564 s; 2000 SAE steps = 192 s (CPU row gathering);
each decomposition at 60 groups with 3 SAEs = 26 min. The original plan would cost about 3.5
GPU-hours, so:
- Task data: 1200 groups (3x; about 28 min) instead of 4000. Generic text adds about 1M tokens.
- SAE training keeps the data on the GPU (`--data-on-device`); 6000 steps.
- SAEs only at L21 (arms A/B/C seed 0, then 2 more seeds of the chosen arm). The position@L12
  decomposition is optional (only if budget remains), because the L12 edit is mostly token identity.
- Expected total about 1.6 GPU-hours, hard cap 2.0.
