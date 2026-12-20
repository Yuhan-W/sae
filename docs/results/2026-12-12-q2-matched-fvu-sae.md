# Q2 phase 2d: is the c24 Matryoshka compactness a reconstruction cost?

2026-12-12. The [phase 2d design](../experiments/2026-12-11-q2-matched-fvu-sae.md) fixed the arms, pilot grids, selection rules, guard rails and decision rules before any phase 2d run. The [phase 2c results](2026-12-11-q2-matryoshka-sae.md) motivate it, and the [phase 2b TopK runs](2026-12-08-q2-sae-retrain.md) are the control. Collection, model, evaluation groups and job scripts are shared with phase 2c. Phase 2d ran from branch `q2-stroop`, base `5133f4b`, with then-uncommitted prefix-weight support in `experiments/sae_analysis/train.py` and `MATRYOSHKA_WEIGHT` in `experiments/stroop/sae_train.sbatch`. Code state and job chronology are author-reported.

## Question

Phase 2c concentrated the c24 ink edit in four SAE latents, but its SAEs reconstructed about 76% worse than the phase 2b reference. Does the k = 4 compactness persist when a Matryoshka SAE reconstructs nearly as well as the TopK control (arm W)? Does a plain TopK SAE whose reconstruction is degraded to the phase 2c level become compact without any nested objective (arm T)?

## Outcome

1. **Arm W passes: "compactness survives at matched reconstruction".** With prefix weight λ = 0.1, task-validation FVU is 0.0128–0.0130 (ceiling 0.0144; phase 2b 0.0114–0.0115). The unscaled SAE k = 4 write recovers 0.908–0.991 of the raw neutral ink effect across the six seed-split estimates, all at least 0.80. Each estimate exceeds its phase 2b counterpart by 0.122–0.206.
2. **Arm T does not pass: "degraded reconstruction alone does not give k = 4 compactness".** Plain TopK trained for 500 steps reaches FVU 0.0184–0.0186, inside the [0.0183, 0.0223] matching band around the phase 2c level. Its k = 4 estimates are 0.705–0.758, none at least 0.80. Five of six are below phase 2b (deltas −0.103 to +0.056).
3. **All guard rails pass in both arms, and coverage is complete.** Training dead fraction is 0% for all six checkpoints. All 18 c24 neutral fidelity values lie in [0.90, 1.10] in each arm (arm W 0.989–1.017, arm T 0.994–1.029). Transfer covered 108/108 groups and the conflict follow-up 54/54 in each arm, with 0 rows excluded.
4. **Joint reading (pass / not pass), limited to the two tested recipes.** Compactness survives prefix weighting down to the 0.0144 FVU ceiling, and this short-training TopK recipe at the phase 2c FVU does not produce it. The phase 2c compactness is therefore not explained by reconstruction loss of the kind arm T induces.

**Interpretation.** Lowering the prefix weight from 0.8 to 0.1 recovered most of the reconstruction that phase 2c gave up (FVU 0.0203 → 0.0129, against 0.0114 for TopK), while the k = 4 fractions fell only slightly (minimum 0.959 → 0.908). Degrading a TopK SAE to the phase 2c FVU by stopping training early did not concentrate the edit; its top four latents captured less dev edit energy than the phase 2b control in five of six template-seed cells, and less on all three seeds after averaging templates (0.606–0.693 against 0.719–0.783). Within these two recipes, the nested objective rather than the lost reconstruction is the better account of the c24 compactness. The concentration no longer sits in the first prefix: at λ = 0.1 only 8% of top-four ranking entries lie in the first 128 latents (phase 2c 63%), but 64% lie within the first 384. This does not exclude other routes by which reconstruction cost could matter: arm T degrades reconstruction in one specific way (an immature dictionary with few dead latents), and matched aggregate FVU leaves other properties free (see Limitations). A single dev-fit PCA direction still recovers more than the best-ranked SAE latent in both arms.

## Runs

Both arms trained only c24, seeds 0, 1, 2, width 4096, per-token k = 32, source balancing, auxiliary coefficient 0.25, collection `sae_collect_v4`, MAX_EXTRA 352000. In each output root, a6, a12 and c21 link to the phase 2b checkpoints so that the codes job runs unchanged; transfer used `LAYERS_A=none LAYERS_C=24`. The splice test was skipped as designed. Evaluation used 132 dev groups and 54 groups per test split, dataset seed 20261202.

**Pilots (seed 0, c24, final task-validation FVU only).** All six pilot `metrics.json` files record `completed: true` with the FVUs below, and the selector's `selection.json` records both arms as `selected` with λ = 0.1 and 500 steps (local copies in [`runs/q2_stroop_p2d_dl/pilot/`](../../runs/q2_stroop_p2d_dl/pilot/)). The selector's configuration-field checks are author-reported.

| Arm | Setting | FVU | Rule | Selected |
|---|---|---:|---|---|
| W | λ = 0.5 | 0.01723 | largest λ with FVU ≤ 0.0144 | |
| W | λ = 0.25 | 0.01459 | | |
| W | λ = 0.1 | 0.01275 | | yes |
| T | 500 steps (warmup 25) | 0.01839 | FVU in [0.0183, 0.0223], closest to 0.0203 | yes |
| T | 750 steps (warmup 38) | 0.01563 | | |
| T | 1000 steps (warmup 50) | 0.01420 | | |

Arm W kept the phase 2c schedule (6000 steps, warmup 300, decay over the final 30%). Arm T decayed over the final 30% of its 500 steps.

| Step | Arm W (`*_v6_mw`) | Arm T (`*_v6_ts`) |
|---|---|---|
| Pilot | 73364 / 73368 / 73372 (λ 0.5 / 0.25 / 0.1) | 73376 / 73380 / 73384 (500 / 750 / 1000) |
| Train c24 seeds 0 / 1 / 2 | 73637 / 73641 / 73645 | 73651 / 73655 / 73659 |
| Training summary | 73649 | 73663 |
| Codes (capture, prepare, readout) | gate 73650, jobs 74115–74117 | gate 73664, jobs 73778–73780 |
| Transfer, 108 test groups | gate 74118, jobs 74513–74515 | gate 73781, jobs 74053–74055 |
| c24 test_iid conflict follow-up | 74516–74518 | 74056–74058 |

Each evaluation step was submitted with retry copies chained by dependency, so a step lists several job identifiers. All outputs are under `runs/q2_stroop/` on Burst. Training ran December 11; by the author's record the evaluation chain waited several hours in a cloud-node requeue state and finished early on December 12 without intervention. Local, untracked evidence: the [phase 2d summaries](../../runs/q2_stroop_p2d_dl/), the reviewed comparison script and its outputs for [arm W](../../.agent_work/junqi/q2v6_note/compare_mw.txt) and [arm T](../../.agent_work/junqi/q2v6_note/compare_ts.txt), both run against the phase 2b control with phase 2c as reference.

## Results

### Primary test at c24

Unscaled SAE k = 4 fraction of the raw neutral ink effect, templates pooled. Brackets give cellwise 95% intervals from 1000 group-bootstrap draws (seed 20261202). The rule uses the point estimates.

| Split | Seed | Arm W | Arm T | Phase 2b control | Phase 2c |
|---|---:|---|---|---|---:|
| test_iid | 0 | 0.9449 [0.8641, 0.9694] | 0.7203 [0.6535, 0.7454] | 0.8232 [0.7630, 0.8491] | 1.0060 |
| test_iid | 1 | 0.9907 [0.9493, 1.0221] | 0.7048 [0.6399, 0.7270] | 0.7899 [0.7162, 0.8235] | 1.0201 |
| test_iid | 2 | 0.9254 [0.8590, 0.9607] | 0.7440 [0.6827, 0.7588] | 0.7479 [0.6671, 0.7872] | 0.9961 |
| test_font | 0 | 0.9527 [0.8569, 1.0004] | 0.7401 [0.6690, 0.7806] | 0.7640 [0.7147, 0.8229] | 0.9600 |
| test_font | 1 | 0.9667 [0.9390, 1.0026] | 0.7496 [0.6551, 0.7801] | 0.7794 [0.7355, 0.8203] | 0.9593 |
| test_font | 2 | 0.9082 [0.8889, 0.9334] | 0.7580 [0.7202, 0.7983] | 0.7018 [0.6353, 0.8265] | 0.9914 |

The arm W, arm T and control estimates use the same groups and the same seeds; the seeds index separately trained SAEs, so seed pairing does not pair dictionaries.

### Guard rails and reconstruction

Ranges span seeds 0–2. Task-validation dead fraction is descriptive.

| Run | Task-validation FVU | Training dead | Task-validation dead | Neutral fidelity, 18 values |
|---|---|---|---|---|
| Arm W | 0.0128–0.0130 (≤ 0.0144: pass) | 0% | 39.3–42.9% | 0.9886–1.0174 |
| Arm T | 0.0184–0.0186 (in [0.0183, 0.0223]: pass) | 0% | 6.3–6.4% | 0.9944–1.0287 |
| Phase 2b control | 0.0114–0.0115 | 0% | 31.2–32.7% | 0.9918–1.0125 |
| Phase 2c | 0.0202–0.0204 | 0% | 60.4–60.9% | 0.9838–1.0437 |

Arm T's FVU sits near the lower edge of its band, so it reconstructs slightly better than phase 2c (0.0185 against 0.0203). Its validation dead fraction is about a fifth of the control's.

### Budget and compactness

Fractions of the raw neutral effect, templates pooled, seeds 0 / 1 / 2.

| Run | Split | SAE k = 1 | SAE k = 16 | PCA k = 1 |
|---|---|---|---|---:|
| Arm W | test_iid | 0.559 / 0.549 / 0.511 | 1.009 / 1.009 / 0.983 | 0.970 |
| Arm W | test_font | 0.628 / 0.560 / 0.429 | 1.001 / 1.012 / 1.007 | 0.988 |
| Arm T | test_iid | 0.275 / 0.216 / 0.306 | 1.003 / 0.990 / 1.007 | 0.970 |
| Arm T | test_font | 0.320 / 0.199 / 0.377 | 1.002 / 0.998 / 0.998 | 0.988 |
| Control | test_iid | 0.215 / 0.204 / 0.207 | 0.987 / 0.993 / 0.994 | 0.970 |
| Control | test_font | 0.234 / 0.216 / 0.239 | 0.982 / 0.995 / 0.996 | 0.988 |
| Phase 2c | test_iid | 0.591 / 0.552 / 0.516 | 1.010 / 1.004 / 1.003 | 0.970 |
| Phase 2c | test_font | 0.566 / 0.517 / 0.459 | 1.022 / 1.011 / 1.018 | 0.988 |

The secondary verdict "PCA more compact" holds in every run. All runs carry at k = 16.

### Dev edit energy

Share of squared SAE activation change on dev edits captured by the four highest-ranked latents, aggregation A (range over templates and seeds after averaging over ordered ink pairs). PCA k = 1 energy is 0.961–0.966 throughout.

| Run | Top-four energy |
|---|---|
| Arm W | 0.856–0.910 |
| Arm T | 0.527–0.744 |
| Phase 2b control | 0.705–0.786 |
| Phase 2c | 0.798–0.883 |

### Prefix membership of the top four latents

The pre-registered measure is the share of top-four ranking entries with latent index below 128 (the first prefix). Each template-seed cell contributes 30 ordered pairs × 4 entries; pooling counts all 720 entries at c24, and a latent can recur across pairs. Arm T has no prefixes, so its index shares serve only as a reference for an unordered dictionary.

| Run | Index < 128, per template-seed cell | Pooled |
|---|---|---:|
| Arm W | 0.000–0.267 (nonzero only for seed 2) | 0.081 |
| Arm T | 0.000–0.083 | 0.033 |
| Phase 2c | 0.583–0.717 | 0.631 |

At λ = 0.1, the share of top-four ranking entries in the first prefix fell from 63.1% to 8.1% (58/720 entries). Rankings come from separately trained dictionaries, so this compares shares, not the positions of the same latents. As a descriptive check added after seeing this result (not in the design), we counted the pooled share below each prefix boundary, from the same 720 entries; the dictionary shares 128, 384, 896 and 1920 out of 4096 (0.031, 0.094, 0.219, 0.469) are size references only.

| Run | < 128 | < 384 | < 896 | < 1920 |
|---|---:|---:|---:|---:|
| Arm W | 0.081 | 0.639 | 0.822 | 0.883 |
| Arm T | 0.033 | 0.100 | 0.244 | 0.611 |
| Phase 2c | 0.631 | 0.992 | 0.992 | 1.000 |

In arm W most top-four entries fall within the first two prefixes (index < 384), not the first. Arm T shares are close to the size references at the first three boundaries and above it at 1920. No null model for the ranking was specified. The npz files under `runs/q2_stroop_p2d_dl/` are extracts holding only the six `rank_c24_*` arrays per arm, made on Burst from the full `prepared.npz` because the 144 MB files could not be downloaded.

### Stroop readout, absorption and conflict follow-up

Readout flags count c24 cells (2 templates × 3 seeds × 2 splits × 2 cohorts = 24) whose 95% interval for the SAE-minus-raw change in within-group ink contrast excludes zero. Arm W flagged 7/24 (3 with SAE above raw), arm T 12/24 (2 above), against 15/24 (12 above) for the control and 6/24 (0 above) for phase 2c. The dev absorption screen flagged 61–78% of eligible c24 latents per template-seed cell in arm W and 73–89% in arm T (control 63–85%, phase 2c 62–81%). Eligibility depends on the dictionary.

On the c24 test_iid conflict follow-up, the unscaled SAE k = 4 fraction (seeds 0 / 1 / 2) was:

| Pair type | Groups | Raw effect (nats) | PCA k = 1 | Arm W | Arm T | Control |
|---|---:|---:|---:|---|---|---|
| Neutral | 12 | 9.14 | 0.970 | 0.94 / 0.99 / 0.93 | 0.72 / 0.70 / 0.74 | 0.82 / 0.79 / 0.75 |
| Letters | 6 | 9.58 | 0.957 | 0.91 / 0.95 / 0.90 | 0.71 / 0.67 / 0.72 | 0.79 / 0.74 / 0.68 |
| Conflict (pooled) | 36 | 7.26 | 0.887 | 0.85 / 0.97 / 0.84 | 0.63 / 0.61 / 0.71 | 0.69 / 0.67 / 0.60 |
| Congruent → incongruent | 36 | 8.06 | 0.877 | 0.91 / 0.95 / 0.86 | 0.62 / 0.60 / 0.64 | 0.68 / 0.65 / 0.62 |
| Incongruent → congruent | 36 | 5.77 | 0.754 | 0.85 / 0.85 / 0.74 | 0.56 / 0.57 / 0.58 | 0.64 / 0.57 / 0.51 |
| Incongruent → incongruent | 36 | 8.28 | 0.932 | 0.93 / 1.00 / 0.86 | 0.69 / 0.67 / 0.73 | 0.73 / 0.70 / 0.64 |

Full decoded fidelity on these pair types was 0.974–1.024 in arm W and 0.966–1.020 in arm T.

## Deviations from the design

- The design listed a `--sites c24` option for the existing comparison script. Instead, a separate c24-only script (`compare_v6.py`, committee-reviewed with Codex) applies the arm-specific FVU conditions and prints the verdict after the guard rails. Before use, run on the phase 2c downloads, it reproduced the phase 2c note's c24 values for the measures reported at the same scope there (primary fractions and intervals, k = 16, energy, first-prefix shares, FVU and dead fractions, fidelity and the conflict follow-up); the [self-check output](../../.agent_work/junqi/q2v6_note/self_check_mw.txt) is kept locally. The phase 2c note pools readout and absorption over c21 and c24, so the c24-only phase 2c values quoted here (6/24 flags, 62–81%) are recomputed from the phase 2c downloads, not reproduced. The script does not compute the splice gap or decoded squared-norm error.
- The training summary's generic `accepted` field was not used, as designed.
- The shares below 384, 896 and 1920 were added after the pre-registered first-prefix share was seen. They are descriptive.
- The prefix check read rank-only extracts of `prepared.npz` (see above); the comparison's other inputs are the full downloaded summaries.

## Limitations

- One knob per arm and one recipe per explanation. Arm T degrades reconstruction by stopping early; a smaller k or width could act differently. The 500-step dictionaries are immature, have a very low validation dead fraction (6.3–6.4%) and had no dead-latent resampling opportunity. The arm T null speaks to this recipe only.
- Arm W's FVU condition is a ceiling. Its SAEs still have about 12–13% higher FVU than phase 2b, and their validation dead fraction is higher (39–43% against 31–33%). The design does not test whether compactness survives at exactly the control FVU.
- Matched aggregate FVU leaves other properties free. Realized c24 L0 was measured and is essentially the TopK budget everywhere (arm W 31.998–31.999, arm T 32.0, phase 2b 31.999, phase 2c 32.0). Error on edit-relevant tokens and the effective auxiliary-to-reconstruction ratio were not measured.
- The pilot selected on seed 0 only; all three main seeds then passed their guard rails.
- c24 only. Arm W's lowest estimate was 0.908 [0.889, 0.933] (test_font seed 2); the lowest lower endpoint across its six intervals was 0.857 (test_font seed 0). Intervals describe individual cells; no interval was computed for between-arm differences.
- Same stimulus set, small cohorts and glyph-size-by-ink confound as phases 2–2c.
