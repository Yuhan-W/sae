# Q2 phase 2: does an SAE code carry the Stroop ink edit?

Date: 2026-12-06. Design: `docs/experiments/2026-12-02-q2-stroop.md` (phase 2, items 1-4). Code:
`experiments/stroop/` (`sae_collect.py`, `sae_summary.py`, `sae_codes.py`, `sae_transfer.py` and
their Slurm scripts), uncommitted at the time of the runs on branch `q2-stroop` (base `0bc98c9`).
The readout (question 4) was recomputed on 2026-12-06 from the saved codes after a code audit; see
"Readout revision" below. The first readout is superseded and kept only for comparison.
Model: Qwen2-VL-7B-Instruct, revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, bf16, one A100 on
NYU Burst. Evaluation dataset: the phase 0/1 dataset (seed 20261202): dev 132 groups, test_iid 54,
test_font 54. SAE training data: the separate `sae_train` split of the same generator.

## Question

Phase 1 located a usable ink-change signal at the image tokens (site a, layers 6 and 12) and at the
final prompt token (site c, layers 21 and 24), and found that conflict (incongruent color words)
lowers the ink effect of a real recolor while the pooled glyph-token ink direction is not reliably
degraded. That supports, at the sampled sites, the operational "readout" account; phase 1 left the
location of the attenuation unresolved and does not rule out changes elsewhere in the encoder.
The four site-layers here are the phase 1 test layers with a passing transfer rule at sites a and c
(phase 1 also tested a18 and c27, which failed the rule; at c27 random writes also moved the margin).
The task-word site b24 also passed in phase 1 (with tiny aligned effects) but was not included; the
reason for restricting phase 2 to sites a and c was not recorded. The selection used phase 1 test
outcomes, and phase 2 reuses the same test groups. Phase 2 asks whether sparse
autoencoder (SAE) codes at those sites carry the same edit:

1. **Geometry.** How much of the raw edit dh = h(I') - h(I) does the SAE-decoded edit
   D[z(I') - z(I)] reproduce?
2. **Behavioral fidelity.** Does writing the decoded edit at the receiver move the ink margin as far
   as writing the raw edit?
3. **Budget.** How many SAE latents are needed to carry the edit, compared with the same number of
   PCA directions or random directions?
4. **Stroop readout of the code.** Do ink-selective latents show the conflict attenuation that the
   raw residual shows?

**Outcome.**

1. **The SAEs fail the pre-registered acceptance at every site.** Task-val FVU is 0.066 (a6) and
   0.077 (a12) against a 0.05 threshold, and 0.015 (c21) and 0.022 (c24) against 0.01. Training
   dead fractions pass (< 1%). All later results use these SAEs and are qualified by this failure.
2. **Decoded edits recover the median behavior.** The decoded edit's squared norm is 0.76-0.90 of
   the raw edit's (all image tokens or the final token; squared error 0.10-0.28; cosine 0.85-0.95),
   yet writing it moves the median ink margin by 0.95-1.09 of the raw write in every site, split,
   pair type and seed (144 cells; ratio of median ink-margin shifts, full decoded write versus raw
   write). This compares two complete writes on group medians of one margin; the residual
   dh - D[dz] was not written on its own.
3. **A few dense directions suffice behaviorally; the SAE basis is less compact.** At the final
   token one PCA direction per ordered ink pair and template (fit on dev) recovers 0.970-1.015 of the
   raw median ink effect on neutral pairs. Of the tested budgets (1, 4, 16, 64), the smallest at
   which the SAE meets the pre-registered "carries" rule (>= 0.80 for all three seeds, unscaled) is
   k = 4 at c21 and c24 (0.85-0.93) and k = 64 at a6 and a12 (0.87-0.93). At the image tokens 4
   PCA directions recover 0.91-0.97. The largest norm-matched random point fraction is 0.122.
4. **Revised readout: the color-word change in the ink signal also occurs on congruent trials, and
   the SAE aggregate matches it only in direction at site a and inconsistently at site c.** With the
   same within-group ink contrast on both sides, the raw residual changes in the same direction for
   incongruent and congruent words at every site (the congruent-minus-incongruent difference was not
   estimated directly). At the final token (site c) the ink contrast in color-word groups is 12-37%
   below neutral for both cohorts (incongruent -0.12 to -0.33, congruent -0.17 to -0.37); within the
   neutral font-size range the incongruent reduction persists. At the image tokens (site a) the
   contrast is higher than neutral for both cohorts (+0.16 to +0.46); within that range the
   incongruent point estimates are about a quarter (iid) to two fifths (held-out fonts) smaller, and
   no congruent estimate is available. The SAE aggregate exceeds the raw aggregate in all 24 site a
   cells (10 intervals exclude 0; the two aggregates weight inks differently) and agrees only
   inconsistently at site c (18 of 48 flags, both signs, seed-dependent). A permutation-calibrated
   absorption test flags no latent at site a and 59-82% of eligible latents at site c. The first
   readout's level-based site a pattern (raw near 0 on incongruent, raw far above SAE on congruent)
   and its absorption counts are withdrawn (asymmetric metric and an uncalibrated screen).
5. **Follow-up (conflict pairs, c24, test_iid).** The rank-1 PCA projection fit on dev neutral
   pairs recovers a smaller share of the (already smaller) raw ink effect on color-word pairs than
   on neutral pairs: 0.89 [0.84, 0.92] versus 0.970 [0.945, 1.002] (follow-up run), and 0.75 [0.72, 0.85] on
   incongruent->congruent pairs; six letter-string groups give 0.96 [0.92, 0.98]. The unscaled SAE
   k = 4 write fails the carries rule on pooled conflict and on both congruency transitions, while
   norm-matched SAE k = 4 passes on all six pair types. The
   full decoded write still recovers 0.96-1.02 on every pair type. This is consistent with part of
   the final-token conflict edit lying off the neutral axis, but the writes measure margin effects,
   not projected energy, and the cohorts are unmatched.

## Runs

| Step | Slurm job | Elapsed | Output (Burst, under `/scratch/jm11683/sae-q2/runs/q2_stroop/`) |
|---|---|---|---|
| Collection smoke (2 groups) | 59853 | 06:50 | `sae_collect_smoke/` |
| Collection (312 groups, C4 L24, shape export) | 59860 | 30:30 | `sae_collect/`, `generic/layer_24.npy` |
| SAE training a6, a12 (3 seeds each, concurrent) | 59861, 59862 | 29:27, 29:04 | `sae/a6_s*`, `sae/a12_s*` |
| SAE training c21, c24 (first attempt) | 59863, 59864 | NODE_FAIL x3 each | none (cancelled) |
| SAE training c21, c24 (one seed at a time) | 59918, 59919 | about 22 min each | `sae/c21_s*`, `sae/c24_s*`, `sae/sae_summary.*` |
| Codes: capture, prepare, readout | 59920 | 14:10 | `sae_codes/`, `sae_codes/prepared/`, `sae_codes/readout/` |
| Edit writes (108 test groups) | 59921 | 1:24:54 | `sae_transfer/` (4896 rows, 0 excluded) |
| Follow-up: conflict budget (c24, test_iid) | 59962 (first submission 59959 held by Slurm, cancelled) | 09:59 | `sae_transfer_conflict/` |
| Readout revision (CPU only, from saved codes) | interactive OOD session, partition n2c48m24, 2026-12-06 | 12 s | `sae_codes/readout_v2/` |

Run checks:
- Every run checks provenance: the codes capture against the SAE checkpoint hashes, the prepared
  bases against the capture run ID, and the transfer run against the capture model identity.
- Every identity write (`self`) reproduced the clean margin exactly; the run fails otherwise.
- Writes were split into equal-size batches; `clean_chunk_diff` records any drift of the clean margin
  between batches (tolerance 1e-3).
- The next three numbers were computed from the per-group `rows.json` files on Burst (all 108 main
  and 54 follow-up groups), not from the summaries: the recorded drift was 0 in all 4896 main rows
  and all 324 follow-up rows (author-computed; the summaries in the run folders do not aggregate
  these); `zero_norm` (a restricted edit that was exactly zero) was 0 in every
  row; rounding to the bf16 residual changed the written norm (`norm` vs `requested_norm`) by at
  most 0.3%, except for decoded writes at site c (at most 6.8%).
- No pair was excluded (the exclusion rule is the phase 1 rule).

Local copies of the four summaries (`sae_summary.md`, `readout.md`, transfer and follow-up
`summary.md`) are in `runs/q2_stroop_p2_dl/` (not tracked), and the revised
readout (`readout.md`, `readout.json`) in `runs/q2_stroop_p2_dl/readout_v2/`. Per-seed training curves and train FVU
are in `sae/<name>_s<seed>/metrics.json` on Burst.

Elapsed times are from the Slurm logs and `sacct`. The c21/c24 node failures (`NODE_FAIL`, each
after 6-12 minutes) occurred only for the text jobs, which ran three seeds concurrently, each loading
the C4 tokens into host memory; attributing them to host memory is an inference, not a logged cause.
GPU use for phase 2 was about 5 GPU-hours by elapsed time, including about 0.9 GPU-hours lost to node
failures. Cumulative Q2 use is an accounted subtotal of about 7.5 of the 8 GPU-hour cap by the
same accounting (the phase 0 smoke run and untimed allocation overheads are not included).

## Method

**SAEs.** TopK, width 4096, k = 32, three seeds (0, 1, 2) per site and layer; 6000 steps of batch
4096, AuxK (k_aux 256, coefficient 0.25), dead-latent resampling every 1000 steps. Training rows come
from the `sae_train` split. The split has 780 groups (ten layouts per word and font); collection
used the first four layouts per cell, 312 groups (deviation, to bound collection cost), with all
seven inks (including black) and all four prompts. Groups whose index is divisible by ten are held
out as task validation (32 groups; 280 train).
- **a6:** glyph tokens plus an equal number of sampled background tokens from ink template 0, plus
  shape-scene layer-6 tokens from the Q1 Burst run `qwen2vl7b_seed20261115_g200`. The shape export
  matches the Stroop training-row count; 5% of it is then held out as extra-source validation.
- **a12:** the same Stroop tokens without the shape mix (deviation: the shape collection has no
  layer-12 tokens).
- **c21, c24:** question-span tokens (from the first token after `vision_end` through the final
  prompt token) plus up to 352,000
  generic C4 tokens at the same layer. L21 C4 comes from Q1; L24 C4 was collected for this run
  (deviation: Q1 has no L24 C4 collection).

**Acceptance (pre-registered).** Task-val FVU <= 0.05 (visual) or <= 0.01 (text), and training dead
fraction < 10%, for every seed.

**Writes.** On each phase 1 test pair (three ordered ink pairs per group and template, seeded as in
phase 1), the receiver is image I and the donor I'. At a site and layer:
- `raw`: replace the receiver states with the donor states (the phase 1 oracle). At site a this
  replaces all 256 image-token states, at site c the one final-token state.
- `dec_s`: add R(I') - R(I), where R is the SAE reconstruction of seed s.
- Budget writes (neutral pairs, ink prompts): `sae_k`: add the decoded change restricted to the k
  latents ranked highest on dev for that ordered ink pair (ranked by decoded energy);
  `pca_k`: project dh onto the top-k uncentered principal directions of the dev edits for that
  ordered pair (rank at most 48 at site c); `rand_k`: project onto 3 seeded random orthonormal
  k-dimensional subspaces. `_nm` variants rescale the edit to the raw Frobenius norm.
- Effects are changes in the margin: ink M = log p(c') - log p(c); word M = log p(w) - log p(k) with
  the phase 1 competitor rule: k is the donor ink c', except when c' equals the printed word w (where
  the registered margin would be identically zero), in which case k is the receiver ink c. This
  affects the word rows of incongruent->congruent pairs. Rows are averaged within group before taking medians.
- A **fraction** is median(write effect) / median(raw effect), with a paired group bootstrap
  interval (one resampling index matrix per cell, shared by all writes). Random writes were run
  only norm-matched.

**Readout (revised).** Ink selectivity of a latent is the fraction of variance explained by ink on
the 48 dev neutral groups (eta_ink, after removing each group's mean across inks); word selectivity
is the fraction explained by printed word on dev neutral and color-word groups (after removing each
ink's mean across groups). For each ink c, latents with eta_ink >= 0.5, nonzero on at least 1% of
dev neutral observations, preferring c, and with a positive contrast on test neutral groups are
eligible. Each group is rendered in all six inks, so for a value v (a latent, or the raw residual
projected onto the dev ink direction of c) the within-group ink contrast is
s_c = v(ink c) - mean of v over the other five inks of the same group. The change is
(mean s_c on the color cohort - mean s_c on neutral) / (mean s_c on neutral), computed in exactly
the same way for latents and for raw projections. A shift shared by all inks of a group (for example
a word-identity or glyph-size offset) cancels on both sides. 0 means "as in neutral"; negative means
a weaker ink contrast. The cohorts for ink c are incongruent groups (word is another color) and
congruent groups (word is c). The SAE value averages eligible latents (counts differ by ink); the raw
value averages the six inks equally. A flag marks a SAE-minus-raw paired group-bootstrap interval
(1000 draws) that excludes 0. Test cohorts are small: 12 neutral groups, 30 incongruent and 6
congruent groups per ink and split.

**Font-size control.** Glyph size is read from the dataset manifest (font size) and the saved glyph
masks (token coverage), checked against the coverage recorded at capture (relative tolerance 1e-6,
dataset ID matched). The size-matched readout repeats the contrast with color groups restricted to
the neutral cohort's font-size range of that split, and reports NA when fewer than 6 groups remain
for any ink.

**Absorption (revised).** For latents nonzero on at least 1% of dev color-word observations, the
word-by-ink interaction eta is compared with a null made by permuting printed-word labels across
whole dev color groups (1000 permutations, seed 20261203); p-values are corrected by
Benjamini-Hochberg at FDR 0.05. This screen does not test that a latent fires only for one
conjunction.

## Results

### SAE acceptance

Ranges are over the three seeds.

| SAE | Task-val FVU | Subset FVU | Train dead | Val dead | Extra-source val FVU |
|---|---|---|---|---|---|
| a6 | 0.0659-0.0665 | glyph 0.0792-0.0796, background 0.0627-0.0636 | 0.34-0.44% | 10.8-11.5% | shape 0.0444-0.0450 |
| a12 | 0.0774 | glyph 0.0801-0.0803, background 0.0827-0.0829 | 0.61-0.78% | 4.9-5.3% | - |
| c21 | 0.0149-0.0152 | final 0.0480-0.0495, non-final 0.0147-0.0150 | 0% | 45.3-47.5% | C4 0.3483-0.3495 |
| c24 | 0.0222-0.0224 | final 0.0445-0.0451, non-final 0.0220-0.0223 | 0% | 44.8-47.1% | C4 0.3630-0.3640 |

All four fail. For a12 seed 0 the final training-set FVU is 0.046 against 0.077 on task validation
(`sae/a12_s0/metrics.json`), a train-validation gap; one seed's gap does not separate generalization
from capacity, optimization or sampling limits, and the other seeds were not inspected. The text
SAEs reconstruct the final prompt token (the site of the writes) worse than the other question
tokens and held-out C4 poorly (FVU 0.35-0.36), and 45-48% of latents are dead on the task
validation rows. Why the C4 mix did not yield a better C4 fit was not investigated.

**Diagnosis of the acceptance failure (added 2026-12-06, from seed-0 `metrics.json` and
`config.json`; no new runs).**
- The FVU computation is standard: squared reconstruction error over squared deviation from the
  evaluation set's own mean, in raw units, on group-held-out rows (every tenth group).
- The thresholds were not calibrated. The visual bar (0.05) had no pilot; the text bar (0.01) was
  carried over from Q1 arm C (0.008 on Q1 question tokens). The dictionaries are narrow: 4096 latents
  for a 3584-dimensional residual (about 1.14 times d_model).
- Visual SAEs meet the bar on their training rows (seed 0 train FVU 0.041 at a6, 0.046 at a12)
  and miss it on held-out groups (0.066, 0.077). a12 had 89,362 training rows; 6000 steps of batch
  4096 draw about 275 passes over them. The training rows come from 4 of the 10 layouts per word
  and font (see Deviations). This pattern points to overfitting a small, repetitive training set
  rather than to insufficient capacity alone; a6 reaches 0.044 on held-out shape-scene tokens.
- Text SAEs: on the training mix the mean squared error per token is 3092 (c21) and 10,297 (c24),
  against 110 and 444 on held-out question tokens and 4619 and 15,162 on held-out C4. Solving
  p x task + (1 - p) x C4 = mix with the validation values gives a task row share of about 34% at
  c21 and 33% at c24 (an approximation that uses validation errors for training rows); C4 then
  supplies about 98% of the training loss, so question tokens have little weight in the objective.
- Training had flattened under a constant learning rate (train MSE fell about 3% over the second
  half at a6), so more steps of the same recipe are unlikely to close the gap.

### Geometry of the decoded edit (ink prompts, test_iid, seed 0)

Captured = ||decoded||^2 / ||dh||^2 and Error = ||dh - decoded||^2 / ||dh||^2 (squared-norm
fractions, not variance explained; they need not sum to 1 because of a cross term, for example
-0.046 at a6).

| Site | Captured | Error | cos(dh, decoded) | Support Jaccard |
|---|---|---|---|---|
| a6 (all tokens) | 0.79 [0.78, 0.80] | 0.25 [0.25, 0.27] | 0.86 [0.85, 0.87] | 0.45 |
| a12 (all tokens) | 0.77 [0.76, 0.78] | 0.27 [0.26, 0.28] | 0.86 [0.85, 0.86] | 0.40 |
| c21 | 0.78 [0.77, 0.78] | 0.23 [0.22, 0.23] | 0.88 [0.88, 0.88] | 0.75 |
| c24 | 0.90 [0.89, 0.91] | 0.10 [0.09, 0.11] | 0.95 [0.94, 0.95] | 0.66 |

Across seeds and splits (all-token or final-token scope) Captured is 0.76-0.90, Error 0.10-0.28
and the cosine 0.85-0.95; support Jaccard varies more at c21 (0.75-0.80). Across both splits and all
seeds, glyph-token error at site a is 0.27-0.30 and background-token error 0.25-0.28.

### Behavioral fidelity of the decoded edit

Ink-margin fraction of the decoded write (three seeds), pooled templates:

| Split | Site | Raw effect, neutral (nats) | Neutral | Conflict | Letters |
|---|---|---|---|---|---|
| test_iid | a6 | 16.68 | 0.99-1.00 | 1.00 | 0.98-1.00 |
| test_iid | a12 | 16.68 | 0.99-1.00 | 0.99-1.00 | 0.99-1.00 |
| test_iid | c21 | 2.48 | 0.96-0.97 | 1.02-1.03 | 0.96-0.97 |
| test_iid | c24 | 9.14 | 1.00-1.01 | 1.00 | 0.99-1.00 |
| test_font | a6 | 15.61 | 1.00-1.01 | 0.98-0.99 | 0.97-0.98 |
| test_font | a12 | 15.64 | 1.00-1.01 | 0.99 | 0.98-0.99 |
| test_font | c21 | 2.36 | 0.95-0.98 | 1.02-1.04 | 0.95-0.97 |
| test_font | c24 | 8.61 | 1.01-1.02 | 0.98-1.00 | 1.00-1.01 |

Over all 144 ink cells (every pair type, including the three conflict subtypes) the point
fractions range from 0.950 to 1.087 (both extremes at c21 on test_font) and the lowest interval
bound is 0.847 (c21, test_iid, incongruent->congruent, seed 2). On the word question the decoded
write often tracks the raw write: test_iid neutral a6 raw -1.84 nats, decoded -1.68 to -1.86; c24
conflict raw -0.17, decoded -0.11 to -0.13 (test_font). Divergent examples are c21 test_font pooled
conflict, raw -0.065 versus decoded -0.003 to -0.011, and c21 test_font incongruent->congruent,
raw -0.005 versus decoded +0.031 to +0.074; c21 word effects are small and variable, and no
word-fidelity tolerance was pre-registered. On iid neutral pairs at a6 a real recolor also moves
the word margin (natural -1.88), matching the raw and decoded writes there; the two-candidate margin cannot say
whether it comes from the word or the competitor score.

**Interpretation.** The squared reconstruction error is 0.100-0.276 of the raw edit's squared
norm, yet the full decoded write gives a similar median ink-margin shift (ratio 0.950-1.087). Together with the budget
results below, this suggests that the part of the edit that matters for the ink margin is captured
by the SAE despite its failed overall FVU. Group medians can hide trial-level differences, and the
residual dh - D[dz] was not written on its own.

### Budget: how many directions carry the edit (neutral ink pairs, pooled templates)

Fraction of the raw ink effect. SAE entries give the range over three seeds; `*` marks the
pre-registered "carries" verdict (all three seeds >= 0.80).

| Split | Site | Method | k = 1 | k = 4 | k = 16 | k = 64 |
|---|---|---|---|---|---|---|
| test_iid | a6 | SAE | 0.01-0.17 | 0.22-0.38 | 0.67-0.72 | 0.90-0.92* |
| | | PCA | 0.25 | 0.91 | 0.99 | 1.01 |
| | | random (nm) | 0.01 | 0.02 | 0.03 | 0.08 |
| test_iid | a12 | SAE | 0.12-0.18 | 0.37-0.43 | 0.67-0.74 | 0.91-0.93* |
| | | PCA | 0.12 | 0.96 | 1.00 | 1.01 |
| | | random (nm) | 0.01 | 0.02 | 0.03 | 0.06 |
| test_iid | c21 | SAE | 0.37-0.42 | 0.92-0.93* | 0.96-0.98* | 0.96-0.97* |
| | | PCA | 1.01 | 1.01 | 1.01 | 1.00 |
| | | random (nm) | 0.02 | 0.04 | 0.06 | 0.11 |
| test_iid | c24 | SAE | 0.32-0.35 | 0.85-0.90* | 1.00* | 1.00-1.01* |
| | | PCA | 0.97 | 0.97 | 0.99 | 0.99 |
| | | random (nm) | 0.02 | 0.03 | 0.06 | 0.12 |
| test_font | a6 | SAE | 0.04-0.14 | 0.21-0.40 | 0.63-0.71 | 0.87-0.89* |
| | | PCA | 0.25 | 0.91 | 1.00 | 1.01 |
| test_font | a12 | SAE | 0.12-0.17 | 0.36-0.43 | 0.68-0.69 | 0.87-0.88* |
| | | PCA | 0.06 | 0.97 | 1.01 | 1.02 |
| test_font | c21 | SAE | 0.34-0.52 | 0.88-0.90* | 0.94-0.96* | 0.96-0.98* |
| | | PCA | 0.98 | 0.97 | 0.96 | 0.95 |
| test_font | c24 | SAE | 0.28-0.36 | 0.85-0.89* | 1.01* | 1.01-1.02* |
| | | PCA | 0.99 | 0.98 | 0.99 | 1.00 |

Intervals (examples, test_iid): c24 PCA k = 1 0.97 [0.95, 1.00]; c24 SAE k = 4 0.85 [0.78, 0.89],
0.90 [0.84, 0.95], 0.90 [0.82, 0.94]; a6 PCA k = 4 0.91 [0.87, 0.95]; a6 SAE k = 64 (seed 0)
0.92 [0.90, 0.95]. Norm-matched random subspaces differ between test_font and test_iid by at most
0.016 and never exceed 0.122.

Norm-matched writes rescale the restricted edit to the raw edit's norm. Norm-matched SAE k = 4 at
c24 gives 0.983-1.027; norm-matched PCA k = 4 at site a gives 1.116-1.208; norm-matched random
subspaces stay at or below 0.122. So at equal norm the selected directions move the margin far more
than random directions, that is, they are aligned with the margin rather than merely carrying norm.
Under norm matching the smallest tested passing SAE budget is k = 16 at a6 and k = 4 at a12, c21 and
c24.

**Interpretation.** Budgets are only tested at k in {1, 4, 16, 64}, so "smallest" below means the
smallest tested passing budget. At the final token one dev-fitted PCA direction per ink pair and
template suffices behaviorally (c21, c24 k = 1), while the unscaled SAE needs k = 4 (no SAE seed
passes at k = 1). At the image tokens 4 shared PCA directions carry the edit, but the unscaled SAE
needs k = 64 (k = 16 a6 or k = 4 a12 when norm-matched). Dense, task-fit PCA is the more compact
basis at both sites. Both bases are fit on dev
edits (the SAE only ranks latents on dev; PCA also chooses its directions on dev), so PCA has an
advantage by construction; the SAE result is still the relevant one for whether its latents
isolate the variable.

### Stroop readout of the code (revised)

Change in within-group ink contrast on test color-word groups relative to neutral (paired group
bootstrap, 95% intervals; raw values are identical across SAE seeds). Selected cells; the full
table (both templates, all seeds) is in `sae_codes/readout_v2/readout.md`.

| Site | Split | Cohort | Raw | SAE seeds 0 / 1 / 2 | Flags (SAE != raw) | Raw, size-matched |
|---|---|---|---|---|---|---|
| a6 | iid | incongruent | 0.46 [0.26, 0.71] | 0.72 / 0.79 / 0.76 | 3/3 | 0.34 [0.17, 0.57] |
| a6 | iid | congruent | 0.45 [0.23, 0.71] | 0.62 / 0.65 / 0.49 | 0/3 | NA |
| a12 | iid | incongruent | 0.41 [0.23, 0.63] | 0.82 / 0.80 / 0.82 | 3/3 | 0.30 [0.13, 0.52] |
| a12 | font | incongruent | 0.18 [0.01, 0.42] | 0.31 / 0.33 / 0.39 | 2/3 | 0.11 [-0.06, 0.33] |
| c21_t0 | iid | incongruent | -0.22 [-0.29, -0.14] | 0.10 / -0.24 / -0.21 | 1/3 | -0.20 [-0.28, -0.11] |
| c21_t0 | iid | congruent | -0.27 [-0.34, -0.19] | 0.18 / -0.38 / -0.40 | 2/3 | NA |
| c24_t0 | iid | incongruent | -0.30 [-0.36, -0.21] | -0.31 / -0.22 / -0.25 | 2/3 | -0.29 [-0.36, -0.21] |
| c24_t0 | iid | congruent | -0.33 [-0.39, -0.26] | -0.31 / -0.12 / -0.43 | 0/3 | NA |
| c24_t1 | font | incongruent | -0.26 [-0.30, -0.23] | -0.25 / -0.25 / -0.14 | 1/3 | -0.25 [-0.28, -0.21] |

Glyph size. Color-word groups are drawn larger than neutral groups: mean font size 64 (neutral)
versus 70-83 (incongruent, by ink) on test_iid and 76 versus 88-104 on test_font; the congruent
red groups average 131 and 153. The size-matched readout keeps 19-25 incongruent groups per ink;
every congruent cell is NA (red keeps 0 groups), so the congruent cohort has no size control.

- **The change also occurs on congruent trials.** In every site, template and split the raw
  incongruent and congruent changes have the same sign (site a +0.16 to +0.46; site c -0.12 to
  -0.37). At site c the congruent value is more negative in every cell (for example c21 t0 font
  -0.29 versus -0.22). The intervals compare each cohort with neutral; the congruent-minus-incongruent
  difference was not estimated, and with 6 congruent groups per ink and no size control for that
  cohort, the size of any additional congruency effect is unresolved.
- **Site c.** Final-token ink contrast is lower in color-word groups than in neutral groups at both
  layers and templates (incongruent -0.12 to -0.33; every interval below 0). Restricting color groups
  to the neutral font-size range moves the incongruent values by at most about 0.021 (for example
  c21 t0 iid -0.222 to -0.203), so the reduction persists within that range. The restriction does
  not balance the size distribution or hold word identity fixed, so size, glyph shape and word
  identity remain possible contributors.
- **Site a.** Image-token ink contrast is higher in color-word groups (incongruent +0.18 to +0.46).
  Within the neutral font-size range it is about a quarter smaller (iid, for example a6 0.461 to
  0.344) to two fifths smaller (font, a6 0.191 to 0.115, interval including 0). The restriction also
  changes which words and layouts contribute, so the drop cannot be assigned to glyph size alone.
- **SAE versus raw.** These compare the two reported aggregates: the SAE value averages eligible
  latents (for a6 seed 0, 5, 12, 8, 11, 6 and 7 dev-selected latents per ink before the test filter)
  while raw weights the six inks equally, so a gap can arise from ink weighting even if the two
  agree within each ink. At site a the SAE aggregate exceeds raw in all 24 cells (2 layers x 2 splits x
  2 cohorts x 3 seeds; 10 intervals exclude 0, all 6 test_iid incongruent cells among them), with
  wide, right-skewed intervals (a12 seed 1 iid incongruent 0.80 [0.32, 3.49]). Size matching keeps
  the excess (SAE-minus-raw 0.17-0.28 on test_iid incongruent) but only 2 of 6 of those intervals
  then exclude 0. At site c the SAE usually has the raw sign, but 18 of 48 cells are flagged with
  both signs and no pattern shared across seeds (c21 t0 iid incongruent: raw -0.222, SAE +0.095 / -0.240 / -0.214, only seed 0 flagged;
  c24 t1 seed 2 is flagged in all four cells, seeds 0 and 1 in three and none).
- **Absorption.** At site a no latent passes FDR 0.05 in any seed (1301-1668 eligible), and the
  median observed interaction eta (0.16-0.19) is below the permutation null median (0.20-0.23). At
  site c 40-71 of 62-93 eligible latents per seed pass (59-82%), with observed median eta 0.18-0.44
  against null 0.08-0.19. Flagged site c latents peak on the congruent word-ink combination in
  29-53% of cases (one of six combinations per word would give 17%).

**Interpretation.** Under a metric applied identically to latents and raw projections, the raw
residual shows lower final-token ink contrast in color-word groups than in neutral groups (12-37%),
on congruent as well as incongruent trials; for the incongruent cohort the reduction persists within
the neutral font-size range. Whether it reflects word meaning, glyph size or shape, or word identity
is not resolved. Under the first (level) metric the congruent site c estimates varied by layer and
template (+0.08 to +0.16 at c24 t0, -0.04 to -0.10 elsewhere); the revised contrast makes the congruent
reduction consistent across the sampled layers, templates and splits. The level metric compared
absolute preferred-ink values, which are susceptible to word or glyph offsets that the within-group
subtraction cancels. The phase 1 behavioral finding that conflict lowers the
recolor effect is not tested here; this readout measures representation contrast, not margins.
At the image tokens the SAE aggregate reproduces the direction of the raw change in all 24 cells
with larger point estimates throughout; at the final token its difference from raw excludes zero in
18 of 48 cells, with both signs. This aggregate of selected latents is therefore not a dependable
substitute for the raw readout at either site; because the aggregates weight inks differently, the image-token excess is not yet attributed
to the SAE representation itself (that needs per-ink averages with equal ink weights on both sides). The site c absorption result means the text-side latents encode word-ink
combinations beyond additive word and ink effects more often than chance; because font size depends
on the word (short words are drawn larger, as the congruent red groups show), a size-by-ink
interaction could produce part of it, and this test does not separate the two.

**Readout revision.** A code audit before this note's revision found three problems in the first
readout (`sae_codes/readout/`): (1) the SAE side used the absolute latent level at the preferred ink
while the raw side projected onto ink-centered directions, so the two sides did not treat
ink-independent offsets the same way; the revised within-group subtraction cancels such an offset
in each channel on both sides (at a6 test_iid the raw value moved from 0.14 incongruent and 1.71
congruent under the level metric to 0.46 and 0.45; the a6 SAE values changed little, 0.72 to 0.72
and 0.63 to 0.62 for seed 0, although some SAE cells changed materially, for example a12 seed 2
iid congruent 1.02 to 0.52);
(2) color-word groups are larger than neutral groups, which no readout controlled; (3) the
absorption screen (interaction eta >= 0.5) had no calibrated null for the observed latents, so its
counts (242-308 at site a, 14-27 at site c) were not evidence. The revised code uses the symmetric contrast, adds the glyph-size
table and size-matched readout, and replaces the screen with the permutation test; the level
readout is still written (`conflict_level`) for comparison. The capture data and SAEs are unchanged.

### Follow-up: budget writes on conflict pairs (c24, test_iid)

Budget writes for every pair type on ink prompts, c24 only, k in {1, 4}, test_iid only (job
59962). The neutral cell agrees with the main run to displayed precision (point estimates PCA
k = 1 0.97, SAE k = 4 0.85, 0.90, 0.90); its own interval is 0.970 [0.945, 1.002], against
0.970 [0.947, 1.000] in the main run, because the bootstrap resamples differ.

| Pair type | Groups | Raw effect (nats) | PCA k = 1 | PCA k = 4 | SAE k = 4 (seeds 0 / 1 / 2) | Random k = 4 (nm) | Decoded |
|---|---|---|---|---|---|---|---|
| neutral | 12 | 9.14 [8.85, 10.14] | 0.970 [0.945, 1.002] | 0.97 [0.95, 1.00] | 0.85 / 0.90 / 0.90 | 0.03 | 1.00-1.01 |
| letters | 6 | 9.58 [9.03, 10.28] | 0.96 [0.92, 0.98] | 0.97 [0.94, 0.99] | 0.82 / 0.88 / 0.84 | 0.04 | 0.99-1.00 |
| conflict (pooled) | 36 | 7.26 [6.86, 7.74] | 0.89 [0.84, 0.92] | 0.90 [0.85, 0.93] | 0.73 / 0.83 / 0.79 | 0.03 | 1.00 |
| cong->incong | 36 | 8.06 [7.29, 8.81] | 0.88 [0.82, 0.91] | 0.88 [0.84, 0.91] | 0.77 / 0.83 / 0.75 | 0.03 | 0.96-0.99 |
| incong->cong | 36 | 5.77 [5.23, 6.24] | 0.75 [0.72, 0.85] | 0.79 [0.74, 0.88] | 0.65 / 0.71 / 0.68 | 0.03 | 0.99-1.00 |
| incong->incong | 36 | 8.28 [8.01, 8.66] | 0.93 [0.89, 0.97] | 0.93 [0.90, 0.97] | 0.81 / 0.87 / 0.86 | 0.03 | 1.01-1.02 |

SAE intervals (pooled conflict): 0.73 [0.70, 0.79], 0.83 [0.78, 0.86], 0.79 [0.73, 0.84]. Under the
pre-registered point-estimate rule (all three seeds >= 0.80), applied here to the c24 test_iid
follow-up, the SAE k = 4 edit carries on neutral, letters and incong->incong pairs (0.805/0.874/0.859,
intervals crossing 0.80), and fails on pooled conflict (seeds 0 and 2: 0.731, 0.787), cong->incong
(seeds 0 and 2) and incong->cong pairs (all seeds). PCA k = 1 passes every pair type except
incong->cong (0.75). Norm-matched SAE k = 4 passes on all six pair types (pooled conflict 0.949,
1.014, 0.983).

Norm-matching the rank-1 PCA edit brings pooled conflict back to 0.97 [0.92, 1.00] and incong->cong
to 0.90 [0.81, 0.98] (neutral 1.01 [1.00, 1.02]). Rescaled to the full edit's norm, the projection onto the neutral axis
recovers the conflict effect. One reading is that a larger share of the conflict edit's norm lies
off that axis; the off-axis share was not measured directly.

**Interpretation.** On conflict pairs, and most on incong->cong pairs (donor ink matches the
printed word), the unscaled rank-1 and SAE k = 4 edits recover less of the raw effect than on
neutral pairs, while the norm-matched rank-1 edit recovers most of the raw median effect
(incong->cong 0.895 [0.814, 0.980]). This is consistent with part
of the conflict edit lying off the neutral axis while still moving the margin, but the residual was
not written separately (an untested hypothesis). The 6 letter-string groups show a smaller drop
than pooled conflict (rank-1 0.957 versus 0.970 neutral and 0.887 conflict; SAE k = 4 letters below
neutral in all seeds); this ordering is descriptive, with no interval on the differences, and does
not establish that the effect is specific to color words. The cohorts
are not matched on ink pair, font or layout (as in phase 1), the comparison is between independent
cohorts, and it rests on one split and one site.

## Deviations from the design

- All four SAEs failed the pre-registered acceptance. The evaluation was run anyway and every claim
  above is qualified; the design did not specify a fallback.
- a12 was trained without the shape-scene mix; L24 C4 tokens were collected for this run.
- The text SAE jobs were rerun with one seed at a time, with the same intended seeds and training
  configuration, after repeated node failures (suspected host-memory pressure with three concurrent
  seeds).
- Phase 2 covers sites a and c only; b24, which passed in phase 1, was omitted for an unrecorded
  reason, and the site-layers were chosen from phase 1 test outcomes rather than dev.
- The design asks for correct-only numbers alongside conflict results; neither the main run nor the
  follow-up reports them, so decoded-fidelity and budget results on conflict pairs are all-trial
  only.
- `sae_train` collection used 4 of the 10 layouts per word and font (312 of 780 groups; 280 train,
  32 task validation) to bound collection cost.
- Main-run budget writes used neutral pairs only and random subspaces were run only norm-matched;
  both are implementation choices, not design requirements. The conflict follow-up covers c24,
  k in {1, 4}, test_iid only, because of the GPU cap, and includes all trials (no correct-only
  comparison).
- Fractions are ratios of group medians, as in phase 1.
- The readout metric, the font-size control and the absorption test were changed after the first
  readout results were seen, prompted by an audit of the code and design (see "Readout revision").
  The revised readout is a post hoc correction, not a pre-registered analysis.
- Readout eligibility (both the first and the revised readout) also requires a positive contrast on
  the 12 test neutral groups of that split, which supply the denominator, and the filter is
  reapplied in each bootstrap draw. The design has dev choose sparse components, so the readout is
  conditional on a positive observed neutral contrast and is not a held-out test of dev-selected
  latents.

## Limitations

- One SAE architecture and size (TopK, 4096 latents, k = 32). Wider SAEs or more training images
  might pass acceptance and change the budget and readout results.
- PCA bases and latent rankings are fit on 48 dev neutral groups per ordered ink pair; at site c the
  PCA rank is capped at 48.
- Small test cohorts (12 neutral groups, 30 incongruent and 6 congruent groups per ink and split)
  make the readout intervals wide; the congruent cohort has no size-matched estimate.
- The size control matches the font-size range, not the distribution, and font size is tied to the
  printed word, so size and word identity are partly confounded in both the readout and the
  absorption test.
- The writes test sufficiency at one site and layer at a time; they do not show that the model uses
  the SAE latents.
- Same synthetic-stimulus limits as phases 0 and 1.
