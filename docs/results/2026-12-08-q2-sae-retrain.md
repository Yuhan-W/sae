# Q2 phase 2b: do the phase 2 SAE conclusions survive retrained SAEs?

Date: 2026-12-08. Design: `docs/experiments/2026-12-06-q2-sae-retrain.md` (fixed before any phase 2b
run). Phase 2 results: `docs/results/2026-12-06-q2-stroop-sae.md`. Code: `experiments/stroop/` and
`experiments/sae_analysis/train.py`, uncommitted at the time of the runs on branch `q2-stroop`
(base `ece4aff`). Model: Qwen2-VL-7B-Instruct, revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`,
bf16, one A100 per job on NYU Burst. Evaluation dataset unchanged (seed 20261202: dev 132 groups,
test_iid 54, test_font 54).

## Question

Phase 2 found that SAE-decoded ink edits reproduce the raw edit behaviorally, that the SAE basis is
less compact than dev-fit PCA, and that an aggregate of ink-selective latents is not a dependable
substitute for the raw readout. All four phase 2 SAEs failed the FVU acceptance. Phase 2b retrains
the SAEs (all 10 layouts, learning-rate warmup and decay, source-balanced text loss, a width pilot)
and asks:

1. Do the retrained SAEs pass the downstream acceptance bar fixed in advance (splice recovery)?
2. With these SAEs, do the budget, fidelity and readout results change?

## Outcome

1. **Acceptance: a6 and a12 pass; the test is uninformative at c21 and c24.** Every visual seed
   has replay-reference splice recovery 1.0003-1.0008 (bar 0.90) and training dead fraction
   1.0-3.2% (bar 10%). At the final token, replacing the state with the per-template mean barely
   raises the ink loss (mean-minus-replay gap 0.0025 nats at c21 and 0.0665 at c24, below the
   0.1-nat bar), so the pre-registered rule marks both text sites uninformative. **The visual splice
   criterion was near ceiling for every tested visual checkpoint:** seed 0 of the phase 2 a6 and a12
   SAEs, which failed the FVU bar, also exceeds 0.90 (1.00065 and 1.00067), so the test did not
   distinguish these checkpoints. Only phase 2 seed 0 was tested, whereas acceptance requires three
   seeds. On dev neutral prompts the clean loss is 0.0095 nats in the phase 2b visual splice runs (0.0097 at
   the text sites and for the phase 2 seed 0 controls) and accuracy is 1.0; the test shows
   that the reconstruction preserves neutral ink naming, not that the SAE is faithful more broadly.
   Task-validation FVU is lower than in phase 2 at every site (c21 0.009 versus 0.015, c24 0.011
   versus 0.022, a6 0.059 versus 0.066, a12 0.067 versus 0.077), but the comparison is unpaired:
   only 16 of phase 2's 32 validation groups remain held out.
2. **Full decoded writes still reproduce the median behavior.** The fidelity measure is the ratio
   of the group-median ink-margin shift under the decoded write to that under the raw write. Over
   144 pooled ink cells (site, split, pair type including the pooled conflict cell and its three
   subtypes, seed; the cells share groups) it is 0.922-1.052 (phase 2: 0.950-1.087). The decoded edit
   captures more of the raw edit than in phase 2 (squared-norm error, ranges of group-median point
   estimates over splits and seeds: c24 0.066-0.069 versus 0.100-0.104; a6 0.235-0.243 versus
   0.252-0.264; a12 0.244-0.253 versus 0.267-0.276).
3. **Budget: several verdicts changed.** The smallest tested unscaled budget that meets the
   "carries" rule (all three seeds >= 0.80 on neutral pairs) is k = 64 at a6 (unchanged); at a12 it
   improved only on test_iid, from k = 64 to k = 16 (test_font still k = 64, one seed 0.799); at c21
   it is k = 4 on test_iid but k = 16 on test_font (phase 2: k = 4 on both); and at c24 it is k = 16
   (phase 2: k = 4). At c24 k = 4 the fractions fell from 0.85-0.90 to 0.70-0.82. Norm-matched, k = 4
   carries at every site and split (phase 2: k = 16 at a6). Dev-fit PCA is unchanged by construction
   and still needs fewer directions (k = 1 at c21 and c24, k = 4 at site a).
4. **Readout: the phase 2 pattern holds at site a; more site c intervals exclude zero.** The raw
   readout does not depend on the SAE and is unchanged. At site a the SAE aggregate again exceeds raw
   in all 24 cells (10 difference intervals exclude 0, as in phase 2). At site c, 31 of 48 cellwise
   95% difference intervals exclude zero (phase 2: 18 of 48), 24 of them with the SAE change above
   raw; flags occur for every site and seed (3 to 7 of 8 cells each). The cells share groups across
   seeds and templates, and no interval is computed for the between-phase change in the count. The
   absorption test again flags no site a latent and 63-86% of eligible site c latents (phase 2:
   59-82%).
5. **Conflict follow-up (c24, test_iid).** The PCA results are unchanged. The unscaled SAE k = 4
   write now passes the carries rule on no pair type (phase 2: three of six; now neutral 0.75-0.82,
   the others 0.51-0.79); norm-matched SAE k = 4 passes on five of six pair types and fails on
   incong->cong (seed 2 0.775 [0.730, 0.877]; phase 2 passed all six).

**Interpretation.** Three broad phase 2 findings persisted: full decoded writes reproduce the
median ink-margin shift, dev-fit PCA needs fewer directions than the ranked SAE latents on neutral
pairs, and the selected-latent aggregate continues to disagree with the raw readout. Several budget
verdicts changed. Under the retraining recipe, the a12 top-4 and top-16 writes recover larger
fractions of the raw margin shift, while the smallest passing unscaled text-site budget stayed the
same or increased despite lower FVU. The phase comparison changes several recipe elements at once,
so it does not isolate the effect of source balancing. Note also that PCA fits its directions to
dev edits, whereas the SAE procedure only ranks existing latents on dev. Because the visual splice
criterion is near ceiling for the phase 2 checkpoints too, "accepted" adds little evidence of SAE
quality beyond the FVU and fidelity numbers reported alongside it.

## Runs

| Step | Slurm job | Output (Burst, under `/scratch/jm11683/sae-q2/runs/q2_stroop/`) |
|---|---|---|
| Collection (780 groups, all layouts) | 63999 (one GPU, 39:47) | `sae_collect_v4/` |
| Shape export for a6 | 64911 (CPU) | `sae_collect_v4/shape_L6.npy` |
| Width pilot (a12, c24 seed 0 at 4096 / 16384 / 28672) and splices | 64004-64023, 65628-65639 (retries after node loss) | `pilot_v4_w<W>/` |
| Steps check (4096, 12000 steps) and splice | 65733-65743, 65779 | `pilot_v4_w4096_s12k/` |
| Splice of phase 2 SAEs (seed 0) | 62713 | local copy `runs/q2_stroop_p2b_dl/splice_phase2/` |
| Main training, 12 tasks (4 SAEs x 3 seeds, one task per job) | 65949-65996 (each task with up to 3 retries) | `sae_v4/<name>_s<seed>/` |
| Training summary | 65997 | `sae_v4/sae_summary.*` |
| Splice acceptance | 65998 (18 min) | `sae_v4/splice/` |
| Codes: capture, prepare, readout | 66266 (retries 66267-66268 not needed) | `sae_codes_v4/` |
| Edit writes, 108 test groups | 66331 (1:25:49) | `sae_transfer_v4/` |
| Conflict follow-up (c24, test_iid) | 66334 | `sae_transfer_conflict_v4/` |

Local copies of the summaries are in `runs/q2_stroop_p2b_dl/main/` (not tracked).

Run checks:
- Splice: every pooled cell covers all 48 dev neutral groups and 576 prompts; the replay shifts the
  loss by at most 0.74% of the mean-minus-replay gap (c21) and 0.01% at site a (bar 10%).
- Transfer: 108 of 108 groups, 4896 rows, 0 excluded; the follow-up has 54 groups, 324 rows,
  0 excluded. Computed from every `rows.json` (author-computed, not in the summaries): the recorded
  clean-margin drift between batches is 0 in all rows, every identity write reproduces the clean
  margin exactly, `zero_norm` is 0 in every row, and rounding to the bf16 residual changes the written
  norm by at most 0.07% at site a and 0.3% for site c restricted writes, and by at most 7.3% for
  decoded writes at site c (phase 2: 6.8%).
- Provenance: capture records the SAE checkpoint hashes, prepare and transfer check them, and readout
  checks the dataset ID against the capture and uses the saved glyph masks (`--data`).

Before the evaluation jobs, a strong-model audit of the submission (three rounds) led to two changes:
the readout gets `--data` (saved masks, as in the phase 2 revised readout), and the transfer jobs
are submitted only after a successful codes job.

## Pilot (width and steps)

Seed 0, 6000 steps unless noted.

| Width | SAE | Task-val FVU | Val dead | Train dead | C4-val FVU | Replay recovery |
|---|---|---|---|---|---|---|
| 4096 | a12 | 0.0674 | 6.3% | 2.9% | - | 1.00074 |
| 4096 | c24 | 0.0114 | 31.7% | 0.0% | 0.373 | 1.00922 (gap 0.0665, unusable) |
| 16384 | a12 | 0.0626 | 34.2% | 16.8% | - | 1.00049 |
| 16384 | c24 | 0.0085 | 77.7% | 0.0% | 0.279 | 1.01057 (unusable) |
| 28672 | a12 | 0.0624 | 51.9% | 32.3% | - | 1.00077 |
| 28672 | c24 | 0.0081 | 84.7% | 0.1% | 0.256 | 1.01260 (unusable) |

Width rule: only a12 is usable, so r_min is its replay recovery. All widths exceed 0.90; the
highest is 1.00077 (28672) and the smallest width within 0.01 of it is 4096. Note that both
wider a12 pilots exceed the 10% training dead fraction bar (16.8%, 32.3%), so they would have failed
acceptance; the wider c24 pilots had 77.7-84.7% task-validation dead and 0.0-0.1% training dead. Steps rule: at 12000 steps a12 FVU fell 1.3% (0.0674 to 0.0665) and replay recovery
did not improve (1.00067); c24 FVU did not change (0.0114). Neither condition was met, so the main
run used width 4096 and 6000 steps.

## Results

### SAE acceptance

Ranges over three seeds; phase 2 values in parentheses.

| SAE | Task-val FVU | Subset FVU | Task train FVU | Train dead | Val dead | Extra-source val FVU | Replay recovery | Verdict |
|---|---|---|---|---|---|---|---|---|
| a6 | 0.0589-0.0591 (0.0659-0.0665) | glyph 0.0698-0.0701, background 0.0565-0.0568 | 0.0493-0.0496 | 1.0-1.1% | 8.8-9.4% | shape 0.0433-0.0446 | 1.0004-1.0008 | pass |
| a12 | 0.0673-0.0675 (0.0774) | glyph 0.0695-0.0697, background 0.0724-0.0727 | - | 2.9-3.2% | 6.1-6.3% | - | 1.0003-1.0006 | pass |
| c21 | 0.0090-0.0091 (0.0149-0.0152) | final 0.0300-0.0319, non-final 0.0088-0.0089 | 0.0089-0.0090 | 0% | 30.0-30.7% | C4 0.3558-0.3568 | 1.105-1.143 (gap 0.0025) | uninformative |
| c24 | 0.0114-0.0115 (0.0222-0.0224) | final 0.0225-0.0230, non-final 0.0113-0.0114 | 0.0112-0.0113 | 0% | 31.2-32.7% | C4 0.3724-0.3734 | 1.007-1.011 (gap 0.0665) | uninformative |

Mean losses on dev neutral prompts (candidate-normalized ink loss, all inks and templates): clean
0.0095-0.0097, per-position mean 1.970-1.972 at site a, per-template mean 0.0122 (c21) and 0.0761
(c24). Spliced losses are at or below clean at site a (0.0082-0.0089), so recovery slightly exceeds 1.
At c21 the per-ink clean-reference recovery ranges from -0.29 to 4.30 and the replay-reference
recovery from -0.36 to 5.39; both extremes are orange, whose mean-minus-replay gap is 0.00006 nats
(the pooled c21 gap is 0.0025). The phase 2 SAEs (seed 0) give 1.00065 (a6) and 1.00067 (a12) and
are uninformative at c21 and c24. Main-run L0 is 31.996-31.999. Task-training dead fractions (task
rows only) are a6 2.9-3.4%, c21 11.8-13.3% and c24 16.4-16.8%; a12 task-training FVU is not in the
summary. Per-seed splice intervals, per-ink and per-template results and the secondary visual
pooled-mean baseline are in [`q2v4_splice_summary.md`](../../runs/q2_stroop_p2b_dl/main/q2v4_splice_summary.md)
(per-ink replay-reference values in the adjacent `.json`; local copies, not tracked). The a6 shape-row counts and
final-1,000-step pilot firing diagnostics were not extracted into the local evidence.

At a6 seed 0, task-only training FVU is 0.0496 and task-validation FVU 0.0591; the phase 2 seed 0
training FVU (0.0413) was computed on the Stroop-plus-shape training mix, so the two gaps are not
directly comparable. Visual training dead fractions rose at both layers, and a12 validation dead
rose from 4.9-5.3% to 6.1-6.3%. The text SAEs now fit question tokens better than in phase 2 (final-token FVU
0.023-0.032 versus 0.045-0.050), while held-out C4 FVU stayed high (0.36-0.37). About 30% of text
latents are dead on task validation rows (phase 2: 45-48%).

### Behavioral fidelity of the decoded edit

Ink-margin fraction of the full decoded write (three seeds), pooled templates; raw effects are
unchanged from phase 2.

| Split | Site | Raw effect, neutral (nats) | Neutral | Conflict | Letters |
|---|---|---|---|---|---|
| test_iid | a6 | 16.68 | 0.998-1.003 | 1.002-1.003 | 0.992-1.004 |
| test_iid | a12 | 16.68 | 0.997 | 1.001-1.003 | 0.997-0.999 |
| test_iid | c21 | 2.48 | 0.974-0.991 | 0.978-1.007 | 0.956-0.986 |
| test_iid | c24 | 9.14 | 1.008-1.012 | 1.002-1.008 | 1.001-1.007 |
| test_font | a6 | 15.61 | 1.007-1.013 | 0.989-0.991 | 0.975-0.983 |
| test_font | a12 | 15.64 | 1.009-1.015 | 0.990-0.998 | 0.980-0.984 |
| test_font | c21 | 2.36 | 0.962-0.964 | 0.992-1.015 | 0.961-0.982 |
| test_font | c24 | 8.61 | 1.004-1.011 | 0.999-1.002 | 1.000-1.003 |

Over all 144 cells (including the three conflict subtypes) the fractions range from 0.922 to 1.052;
the lowest interval bound is 0.832 (c21, test_iid, incong->cong, seed 0). Word-question effects show
the same pattern as phase 2: close at site a and c24 neutral (for example test_iid a6 neutral raw
-1.84, decoded -1.70 to -1.80), divergent where raw word effects are small (c21 test_font
incong->cong raw -0.005, decoded +0.087 to +0.098).

### Geometry of the decoded edit (ink prompts)

| Site | Captured | Error | cos(dh, decoded) | Support Jaccard | Phase 2 Error |
|---|---|---|---|---|---|
| a6 (all tokens) | 0.802-0.813 | 0.235-0.243 | 0.870-0.875 | 0.45-0.47 | 0.252-0.264 |
| a12 (all tokens) | 0.785-0.796 | 0.244-0.253 | 0.865-0.870 | 0.40-0.42 | 0.267-0.276 |
| c21 | 0.818-0.832 | 0.172-0.181 | 0.905-0.910 | 0.82-0.85 | 0.227-0.234 |
| c24 | 0.933-0.941 | 0.066-0.069 | 0.965-0.967 | 0.64-0.68 | 0.100-0.104 |

Ranges over both splits and three seeds (group medians); Captured and Error are squared-norm
fractions of the raw edit. Glyph-token error at site a is 0.262-0.284 and background-token error
0.234-0.251. Phase 2 errors are the same point-estimate ranges from the archived phase 2 transfer summary.

### Budget (neutral ink pairs, pooled templates)

Fraction of the raw ink effect; SAE entries are ranges over three seeds, `*` marks the carries
verdict (all seeds >= 0.80). Phase 2 SAE ranges in parentheses.

| Split | Site | SAE k = 1 | SAE k = 4 | SAE k = 16 | SAE k = 64 | PCA k = 1 / 4 | Random k = 64 (nm) |
|---|---|---|---|---|---|---|---|
| test_iid | a6 | 0.05-0.13 (0.01-0.17) | 0.25-0.37 (0.22-0.38) | 0.63-0.77 (0.67-0.72) | 0.90-0.95* (0.90-0.92*) | 0.25 / 0.91 | 0.08 |
| test_iid | a12 | 0.21-0.23 (0.12-0.18) | 0.52-0.59 (0.37-0.43) | 0.84* (0.67-0.74) | 0.93-0.94* (0.91-0.93*) | 0.12 / 0.96 | 0.06 |
| test_iid | c21 | 0.35-0.40 (0.37-0.42) | 0.80-0.85* (0.92-0.93*) | 0.96-0.99* | 0.98-0.99* | 1.01 / 1.01 | 0.11 |
| test_iid | c24 | 0.20-0.22 (0.32-0.35) | 0.75-0.82 (0.85-0.90*) | 0.99* (1.00*) | 1.01* | 0.97 / 0.97 | 0.12 |
| test_font | a6 | 0.03-0.14 (0.04-0.14) | 0.22-0.36 (0.21-0.40) | 0.60-0.77 (0.63-0.71) | 0.89-0.91* (0.87-0.89*) | 0.25 / 0.91 | 0.08 |
| test_font | a12 | 0.18-0.19 (0.12-0.17) | 0.52-0.56 (0.36-0.43) | 0.80-0.84 (0.68-0.69) | 0.93-0.94* (0.87-0.88*) | 0.06 / 0.97 | 0.08 |
| test_font | c21 | 0.36-0.41 (0.34-0.52) | 0.76-0.90 (0.88-0.90*) | 0.94-0.96* | 0.96-0.97* | 0.98 / 0.97 | 0.11 |
| test_font | c24 | 0.22-0.24 (0.28-0.36) | 0.70-0.78 (0.85-0.89*) | 0.98-1.00* (1.01*) | 1.01* | 0.99 / 0.98 | 0.12 |

Intervals (examples): test_iid c24 SAE k = 4 seed 0 0.823 [0.763, 0.849], seed 1 0.790
[0.716, 0.823], seed 2 0.748 [0.667, 0.787]; test_font a12 SAE k = 16 seed 2 0.799 [0.769, 0.854].
Norm-matched SAE k = 4 carries at every site and split (a6 0.86-1.04, a12 1.04-1.13, c21 1.02-1.18,
c24 0.94-0.99; lowest interval bound 0.65 at a6); norm-matched random subspaces have an observed maximum of about 0.1223. Smallest tested passing budget, unscaled: a6 64 / 64, a12 16 / 64, c21 4 / 16, c24 16 / 16
(test_iid / test_font; phase 2: 64 / 64, 64 / 64, 4 / 4, 4 / 4).

Fraction of the squared SAE activation change on dev edits that falls in the top-ranked latents
(`prepared.json`; mean over ordered ink pairs within each template, then ranged over templates and
seeds): at c24 k = 4 0.70-0.79 and at c21 0.74-0.83; at site a k = 64 0.29-0.39. Averaged over
templates first, the three-seed ranges are 0.719-0.783 at c24 and 0.762-0.803 at c21. This is a
different quantity from PCA's explained energy (squared singular values of raw residual edits; 0.96-0.97
at c24 k = 1), so the two are not directly comparable. Phase 2 energy fractions were not extracted,
so this does not show that the text SAEs concentrate the edit less than before.

**Interpretation.** The ranking and selection procedure is unchanged, so the budget changes reflect
the new dictionaries. Under the retraining recipe the a12 top-4 and top-16 writes recover larger
fractions of the raw margin shift, and the smallest passing unscaled text-site budget stayed the
same or increased. The comparison does not isolate the effect of source balancing or measure a
change in latent energy concentration. The pre-registered verdicts use point estimates; several sit
near the threshold: a12 k = 16 passes on test_iid (0.836-0.845) but fails on test_font (seed 2
0.799 [0.769, 0.854]); the lowest passing c21 test_iid k = 4 estimate is 0.804 [0.756, 0.870]. At
c24 test_font all three k = 4 estimates are below 0.80 (lowest 0.702). These intervals describe
individual cells; no interval on the between-phase change is reported.

### Stroop readout of the code

Change in within-group ink contrast on test color-word groups relative to neutral (paired group
bootstrap, 95% intervals). Raw values are identical to phase 2. Full table:
`sae_codes_v4/readout/readout.md`.

| Site | Split | Cohort | Raw | SAE seeds 0 / 1 / 2 | Flags (SAE != raw) | Phase 2 SAE seeds |
|---|---|---|---|---|---|---|
| a6 | iid | incongruent | 0.46 [0.26, 0.71] | 0.76 / 0.81 / 0.79 | 3/3 | 0.72 / 0.79 / 0.76 |
| a6 | iid | congruent | 0.45 [0.23, 0.71] | 0.57 / 0.63 / 0.77 | 0/3 | 0.62 / 0.65 / 0.49 |
| a12 | iid | incongruent | 0.41 [0.22, 0.63] | 0.80 / 0.85 / 0.83 | 3/3 | 0.82 / 0.80 / 0.82 |
| a12 | font | incongruent | 0.18 [0.01, 0.42] | 0.32 / 0.35 / 0.39 | 1/3 | 0.31 / 0.33 / 0.39 |
| c21_t0 | iid | incongruent | -0.22 [-0.29, -0.14] | 0.48 / -0.07 / -0.14 | 3/3 | 0.10 / -0.24 / -0.21 |
| c21_t0 | iid | congruent | -0.27 [-0.34, -0.19] | -1.19 / -0.32 / -0.17 | 1/3 | 0.18 / -0.38 / -0.40 |
| c24_t0 | iid | incongruent | -0.30 [-0.36, -0.21] | -0.27 / -0.37 / -0.34 | 1/3 | -0.31 / -0.22 / -0.25 |
| c24_t0 | iid | congruent | -0.33 [-0.39, -0.26] | -0.10 / -0.32 / -0.37 | 1/3 | -0.31 / -0.12 / -0.43 |
| c24_t1 | font | incongruent | -0.26 [-0.30, -0.23] | -0.14 / -0.27 / -0.24 | 2/3 | -0.25 / -0.25 / -0.14 |

- **Site a.** The SAE aggregate exceeds raw in all 24 cells; 10 intervals exclude 0 (all six
  test_iid incongruent cells among them), the same count as in phase 2. As before, the two aggregates
  weight inks differently, so the excess is not attributed to the SAE representation. Restricted to
size-matched groups, the test_iid incongruent differences stay positive (0.209-0.284) with 2 of 6
intervals excluding zero; congruent cells have no size-matched estimate.
- **Site c.** 31 of 48 cellwise difference intervals exclude zero (phase 2: 18), in every
  site-template and seed (c21: 4, 6 and 6 of 8 by seed; c24: 7, 3 and 5). In 24 of the 31 the SAE
  change is above raw (less reduction). The unequal ink weighting of the two aggregates applies here
  too. c21 template 0 seed 0 has very wide intervals (iid congruent SAE -1.19 [-15.05, -0.15]; its
  SAE-minus-raw interval [-14.72, 0.11] includes zero, so that cell is not flagged); a small neutral
  contrast in the denominator is a possible explanation, but the summary does not diagnose it. The
  SAE aggregate remains seed dependent and is not a substitute for the raw readout.
- **Absorption.** No site a latent passes FDR 0.05 in any seed (1150-1435 eligible; observed median
  eta 0.16-0.18 against null 0.19-0.22). At site c 35-64 of 47-91 eligible latents per seed and
  template pass (63-86%), observed median eta 0.09-0.31 against null 0.03-0.12; flagged latents peak
  on the congruent word-ink combination in 26-63% of cases (the one-in-six uniform-peak reference is 17%; the permutation test calibrates the
  interaction statistic, not this enrichment). The size-by-ink
  confound noted in phase 2 applies unchanged.

The glyph-size table and the size-matched raw values are identical to phase 2 (same dataset and
masks).

### Follow-up: budget writes on conflict pairs (c24, test_iid)

| Pair type | Groups | Raw effect (nats) | PCA k = 1 | PCA k = 4 | SAE k = 4 (seeds 0 / 1 / 2) | SAE k = 4 nm | Phase 2 SAE k = 4 | Decoded |
|---|---|---|---|---|---|---|---|---|
| neutral | 12 | 9.14 | 0.970 [0.945, 1.002] | 0.975 | 0.82 / 0.79 / 0.75 | 0.99 / 0.98 / 0.96* | 0.85 / 0.90 / 0.90* | 1.008-1.012 |
| letters | 6 | 9.58 | 0.957 [0.924, 0.984] | 0.966 | 0.79 / 0.74 / 0.68 | 0.92 / 0.96 / 0.91* | 0.82 / 0.88 / 0.84* | 1.001-1.007 |
| conflict (pooled) | 36 | 7.26 | 0.887 [0.836, 0.922] | 0.902 | 0.69 / 0.67 / 0.60 | 0.95 / 0.98 / 0.86* | 0.73 / 0.83 / 0.79 | 1.002-1.008 |
| cong->incong | 36 | 8.06 | 0.877 [0.817, 0.909] | 0.876 | 0.68 / 0.65 / 0.62 | 0.96 / 0.94 / 0.87* | 0.77 / 0.83 / 0.75 | 0.987-0.995 |
| incong->cong | 36 | 5.77 | 0.754 [0.718, 0.849] | 0.788 | 0.64 / 0.57 / 0.51 | 0.89 / 0.92 / 0.78 | 0.65 / 0.71 / 0.68 | 0.985-1.001 |
| incong->incong | 36 | 8.28 | 0.932 [0.890, 0.973] | 0.934 | 0.73 / 0.70 / 0.64 | 0.99 / 0.97 / 0.92* | 0.81 / 0.87 / 0.86* | 1.000-1.011 |

The PCA columns and raw effects match phase 2 (same bases and pairs). For unscaled PCA and all three
unscaled SAE seeds, neutral and letters are the two highest pair types and incong->cong is the lowest;
the interior ordering differs (PCA places pooled conflict above cong->incong, SAE seed 2 gives 0.604
versus 0.624). The SAE
k = 4 fractions are lower than in phase 2 on every pair type, in line with the lower neutral budget
fractions above; the conflict-to-neutral ratio also fell slightly (pooled conflict over neutral, by
seed: 0.835, 0.852, 0.808 versus about 0.863, 0.930, 0.871 in phase 2), and no interval on that
ratio was computed. Norm-matched random k = 4 stays
at 0.029-0.037. The phase 2 hypothesis (part of the conflict edit may lie off the neutral axis)
is unchanged and remains untested: the off-axis residual was never written separately.

## Deviations from the design

- The splice acceptance is uninformative at both text sites, which the design allowed for; no text
  SAE can be accepted or rejected by it. The design gives no fallback bar.
- The pilot c24 splice was already uninformative, so only a12 contributed to the replay-reference
  r_min for the width rule, as the rule specifies for one usable site. The steps decision also
  considered whether task-validation FVU fell by more than 5% at either site: it fell 1.3% at a12 and
  was unchanged to reported precision at c24.
- Collection, pilots and training ran as one-GPU jobs on `c12m85-a100-1` instead of the two-GPU
  partition (boot failures and suspected idle-GPU reaping); several pilot and training tasks were
  resubmitted after node loss and resumed from checkpoints.
- c21 used the Q1 layer 21 C4 activations at an absolute path on Burst (the same file the design
  specifies; the repository default path was absent on the Burst copy).
- The readout was run with `--data` (saved glyph masks), as in the phase 2 revised readout; the
  sbatch script was changed for this before the run.
- As in phase 2, conflict results are all-trial only (no correct-only numbers), main-run budget
  writes use neutral pairs only, and the conflict follow-up covers c24, k in {1, 4}, test_iid only.

## Limitations

- The visual splice criterion is near ceiling for seed 0 of the phase 2 SAEs too (only that seed
  was tested), so it does not show that the retrained visual SAEs are better; the evidence for
  improvement is the (unpaired) FVU and the decoded-edit geometry. Training dead fractions rose at
  both visual sites; validation dead fractions rose at a12 but fell at a6 (10.8-11.5% to 8.8-9.4%).
- Width was chosen among three values with k = 32 fixed; the rule picked the narrowest width because
  every width saturated the a12 splice test. Wider dictionaries had lower FVU; both wider a12 pilots exceeded the training-dead threshold, and
  the wider c24 pilots had 77.7-84.7% task-validation dead and 0.0-0.1% training dead.
- Phase 2 and phase 2b validation splits differ (16 of phase 2's 32 validation groups remain held
  out), so FVU comparisons are not paired.
- Dev neutral groups both rank latents and serve the splice test; readout eligibility is conditional
  on a positive test neutral contrast.
- Several budget verdicts rest on point estimates near the 0.80 threshold (a12 k = 16 test_font,
  c21 k = 4 test_iid); c24 test_font k = 4 is below 0.80 on all three seeds.
- The row-level identity, drift, zero-norm and bf16-rounding checks are author-computed from the
  Burst `rows.json` files, which are not in the local copies.
- The same stimulus, cohort-size and size-confound limits as phase 2 apply.
