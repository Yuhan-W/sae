# Q2 phase 2: does an SAE code carry the Stroop ink edit?

Date: 2026-12-06. Design: `docs/experiments/2026-12-02-q2-stroop.md` (phase 2, items 1-4). Code:
`experiments/stroop/` (`sae_collect.py`, `sae_summary.py`, `sae_codes.py`, `sae_transfer.py` and
their Slurm scripts), uncommitted at the time of the runs on branch `q2-stroop` (base `0bc98c9`).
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
4. **The code-level conflict readout disagrees with the raw readout.** At site a the raw ink
   projection shows no detectable incongruent change (intervals include 0), while ink-selective SAE
   latents report an increase; the SAE-minus-raw interval excludes 0 in all 12 visual incongruent
   cells (2 sites x 2 splits x 3 seeds). At site c the raw projection shows attenuation in every
   incongruent cell (-0.13 to -0.35 of the neutral selectivity); the SAE estimates and flags vary
   by seed and template (for example c21 t0 iid: +1.08, +0.01, -0.17).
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
`summary.md`) are in `runs/q2_stroop_p2_dl/` (not tracked). Per-seed training curves and train FVU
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

**Readout.** Ink selectivity of a latent is the fraction of variance explained by ink on the 48 dev
neutral groups (eta_ink, after removing each group's mean across inks); word selectivity is the
fraction explained by printed word on dev neutral and color-word groups (after removing each ink's
mean across groups). For each ink, latents with eta_ink >= 0.5, nonzero on at least 1% of dev
neutral observations, preferring that ink, and with a positive preferred-ink effect on test neutral
groups are compared on test color-word groups against neutral groups:
attenuation = (mean on conflict - mean on neutral at the preferred ink) / (neutral preferred-ink
effect). 0 means "as in neutral", -1 means "down to the other-ink level". The same contrast is
computed for the raw residual projected onto the dev ink direction of each ink (one projection per
ink). The SAE value averages over eligible latents (counts differ by ink); the raw value averages the
six inks equally. A flag marks a SAE-minus-raw interval that excludes 0. Test cohorts are small: 12
neutral and 36 color groups per split. Absorption flags latents whose word-by-ink interaction eta is
at least 0.5 and that are nonzero on at least 1% of dev color observations; this screen does not
test that a latent fires only for one conjunction.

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
conflict raw -0.17, decoded -0.11 to -0.13 (test_font). The exception is c21 test_font pooled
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

### Stroop readout of the code

Attenuation of ink-selective latents on test color-word groups relative to neutral (paired group
bootstrap, 95% intervals), and the same contrast in the raw projection.

| Site | Split | Cohort | SAE seeds 0 / 1 / 2 | Raw | Flags (SAE != raw) |
|---|---|---|---|---|---|
| a6 | iid | incongruent | 0.72 / 0.73 / 0.77 | 0.14 [-0.02, 0.33] | 3/3 |
| a6 | iid | congruent | 0.63 / 0.74 / 0.64 | 1.71 [1.38, 2.10] | 2/3 |
| a12 | iid | incongruent | 0.82 / 0.85 / 0.87 | 0.05 [-0.09, 0.21] | 3/3 |
| a12 | font | incongruent | 0.35 / 0.39 / 0.46 | -0.12 [-0.23, 0.04] | 3/3 |
| c21_t0 | iid | incongruent | 1.08 / 0.01 / -0.17 | -0.23 [-0.29, -0.16] | 2/3 |
| c24_t0 | iid | incongruent | -0.18 / -0.10 / -0.27 | -0.33 [-0.39, -0.27] | 3/3 |
| c24_t1 | iid | incongruent | -0.30 / -0.30 / 0.01 | -0.23 [-0.26, -0.19] | 1/3 |
| c24_t1 | font | incongruent | -0.30 / -0.31 / -0.04 | -0.24 [-0.27, -0.21] | 1/3 |

The full table (both splits, both templates, both cohorts, all seeds) is in
`sae_codes/readout/readout.md`. SAE intervals at site a are wide and skewed (for example a6 seed 0
iid incongruent 0.72 [0.27, 2.36]).

- **Site a.** The raw projection shows no detectable incongruent change (intervals include 0,
  though a12 font, -0.12 [-0.23, 0.04], leaves some attenuation possible), and a larger ink signal
  on congruent trials (the printed word names the
  ink). The selected-latent readout increases more than the raw projection on incongruent trials
  (all 12 visual incongruent cells flagged) and, relative to the raw projection, a much smaller increase on congruent trials
  (raw 1.71 vs SAE 0.63-0.74 at a6 iid). Reading conflict off these latents would suggest an
  encoding effect that the raw projection does not show. Note that phase 1 tested a different
  quantity (recolor-direction cosine), and an increase is not the degradation the encoding
  hypothesis predicts.
- **Site c.** The raw projection shows attenuation in every incongruent cell (-0.13 to -0.35).
  Elsewhere at site c (c21 both templates, c24 template 1) the SAE estimates and flags vary by seed
  (c21 t0 seed 0: +1.08). At c24
  template 0 the SAE point estimates are negative for every seed on both splits (iid -0.10 to -0.27,
  font -0.01 to -0.26) and reliably less attenuated than raw (all six SAE-minus-raw intervals exclude
  0); only seed 2 has an SAE interval wholly below 0. The code alone therefore gives at most weak,
  seed-dependent evidence of attenuation.
- **Absorption.** At site a about 240-310 of 4096 latents per seed pass the dev word-by-ink
  interaction screen; at site c 14-27. The congruent peak fraction (how often a flagged
  latent peaks on the congruent combination) is 0.12-0.21 at site a and 0.25-0.52 at site c.

**Interpretation.** At site a the two readouts disagree: the latent readout shows a change on
incongruent trials that the raw projection does not. Under the design's RQ2 reading this
discrepancy points to an SAE artifact rather than a model effect, but the two readouts also average
differently (eligible latents per ink versus six equally weighted ink directions), so the
discrepancy alone does not prove the latents create the effect. At site c the latent readout is
unstable across seeds and is not evidence either way, while the raw residual carries the readout
attenuation found in phase 1.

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

## Limitations

- One SAE architecture and size (TopK, 4096 latents, k = 32). Wider SAEs or more training images
  might pass acceptance and change the budget and readout results.
- PCA bases and latent rankings are fit on 48 dev neutral groups per ordered ink pair; at site c the
  PCA rank is capped at 48.
- Small test cohorts (12 neutral, 36 color groups per split) make the readout intervals wide.
- The writes test sufficiency at one site and layer at a time; they do not show that the model uses
  the SAE latents.
- Same synthetic-stimulus limits as phases 0 and 1.
