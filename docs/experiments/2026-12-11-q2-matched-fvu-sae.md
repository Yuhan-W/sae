# Q2 phase 2d: is the c24 Matryoshka compactness a reconstruction cost?

Date: 2026-12-11. Status: design, fixed before any phase 2d run. Builds on
`docs/experiments/2026-12-08-q2-matryoshka-sae.md` (phase 2c design) and
`docs/results/2026-12-11-q2-matryoshka-sae.md` (phase 2c results).

## Motivation

Phase 2c passed its primary rule at c24: the unscaled SAE k = 4 write recovered 0.959-1.020 of
the raw neutral ink effect on all three seeds and both test splits, against 0.702-0.823 for the
phase 2b TopK SAEs. The same SAEs failed the reconstruction guard rail. Their c24 task-validation
FVU was 0.0202-0.0204, against the 0.0115 reference, which is 76-77% above it, and their
task-validation dead fraction doubled (about 0.61 against 0.31). The phase 2c note therefore
leaves open whether the compactness comes from the nested objective or from the reconstruction
it gave up.

The training curves on Burst show that more steps would not close the gap. The phase 2c c24 seed 0
validation FVU was 0.0216 at step 2500 and 0.0202 at step 6000, while the phase 2b TopK run
reached 0.0123 and 0.0114 at the same steps. A c24 training run takes 5-7 minutes on one A100, so
short pilots are cheap.

## Question

At c24, does the k = 4 compactness persist when a Matryoshka SAE reconstructs as well as the
phase 2b TopK SAE? And does a plain TopK SAE whose reconstruction is degraded to the phase 2c
level become compact without any nested objective?

## Design: two arms

Both arms change only c24 and use seeds 0, 1, 2. Everything not named here keeps the phase 2c
recipe: collection `sae_collect_v4`, PER_WORD_FONT = 10, width 4096, per-token k = 32, batch,
learning rate, BALANCE = 1, auxiliary coefficient, the same C4 activations and limits
(MAX_EXTRA = 352000), and the same evaluation groups.

### Arm W: weighted Matryoshka at matched reconstruction

For a normalized token x in R^d (column vector), the SAE is unchanged: z = TopK_k(ReLU(W_e (x -
b_d) + b_e)) in R^m with m = 4096, and x_hat_p = W_d[:, 1:p] z[1:p] + b_d for a prefix size p.
With the strict prefixes P' = {128, 384, 896, 1920} and a prefix weight lambda in (0, 1), the
reconstruction term is

    L_rec = w(x) [ (1 - lambda) ||x - x_hat_m||^2 + (lambda / |P'|) sum_{p in P'} ||x - x_hat_p||^2 ],

averaged over the batch, where w(x) is the existing source-balancing weight. The weights sum to
one, so the loss scale stays comparable to phase 2b and 2c. lambda = 4/5 reproduces the phase 2c
loss exactly (equal average over five terms), and lambda -> 0 recovers plain TopK. Training
otherwise follows phase 2c: 6000 steps, warmup 300, decay over the final 30%.

**Pilot and selection rule.** One c24 seed 0 run for each lambda in {0.5, 0.25, 0.1}. A selection
is made only if all three pilot runs completed with the expected configuration; a missing,
incomplete or mismatched run stops the arm. The selected lambda is the largest one whose final task-validation FVU (`metrics.json` `val.fvu`) is at most
0.0144, which is the phase 2c guard rail (1.25 x 0.0115). Selection uses only that FVU. No codes,
readout or transfer job runs on pilot checkpoints. If no lambda in the grid qualifies, the arm
stops and the result is reported to the user without a further pilot.

### Arm T: TopK with reconstruction degraded to the phase 2c level

Plain TopK (no prefixes) trained for fewer steps, with the schedule scaled from phase 2b:
warmup 5% of the steps and decay over the final 30%.

**Pilot and selection rule.** One c24 seed 0 run for each steps value in {500, 750, 1000} (warmup
25, 38 and 50). The selected value is the one whose final task-validation FVU is closest to
0.0203, the phase 2c c24 mean, and it must lie within [0.0183, 0.0223] (plus or minus 10%). Ties
go to the larger steps value. As for arm W, all three pilot runs must be complete and valid. If
none qualifies, the arm stops and is reported without a further pilot.

### Main runs and evaluation

For each arm, the selected setting is trained on c24 seeds 0, 1, 2 from scratch (seed 0 is
retrained, not reused from the pilot). Output roots are `runs/q2_stroop/sae_v6_mw/` (arm W) and
`runs/q2_stroop/sae_v6_ts/` (arm T). In each root, a6, a12 and c21 are symlinks to the phase 2b
checkpoints in `../sae_v4/` so that the codes job, which expects all four SAEs, runs unchanged.

Evaluation per arm, as in phase 2c except that only c24 is written:

1. Training summary (`SUMMARY=1`, tasks c24:0-2).
2. Codes: capture, prepare and readout with `--data`.
3. Transfer on the 108 test groups with `LAYERS_A=none LAYERS_C=24`.
4. The c24 test_iid conflict follow-up (k in {1, 4}).

The splice test is skipped: it was uninformative at c24 in phases 2b and 2c (gap 0.0665 nats
against the 0.1-nat bar) and no rule uses it.

## Measures and decision rules (fixed in advance)

The phase 2b TopK SAEs are the control for both arms; phase 2c is the reference for arm T's
reconstruction target. PCA and random-subspace baselines are unchanged.

**Primary outcome per arm** (same rule as phase 2c): the unscaled SAE k = 4 write carries the edit
(all three seeds >= 0.80 of the raw neutral ink effect) on both test_iid and test_font.

- Arm W pass: "compactness survives at matched reconstruction". Partial (every seed and split
  rises by at least 0.05 over phase 2b but some stays below 0.80): "partial compactness at matched
  reconstruction". Otherwise: "no compactness at matched reconstruction".
- Arm T pass: "degraded reconstruction alone gives k = 4 compactness". Otherwise: "degraded
  reconstruction alone does not give k = 4 compactness".

**Joint interpretation** (applied only if both arms run and both pass their guard rails on all
three seeds). Each reading is limited to the two recipes actually tested:

| Arm W | Arm T | Reading |
|---|---|---|
| pass | not pass | Compactness survives prefix weighting down to the 0.0144 FVU ceiling, and this short-training TopK recipe at the phase 2c FVU does not produce it. The phase 2c compactness is not explained by reconstruction loss of the kind arm T induces. |
| pass | pass | Prefix weighting gives compactness at the FVU ceiling, and the short-training TopK recipe also gives it at the phase 2c FVU; these recipes do not separate the two explanations. |
| not pass | pass | Compactness does not survive prefix weighting to the FVU ceiling, while the short-training TopK recipe produces it; the phase 2c compactness is consistent with its reconstruction cost. |
| not pass | not pass | Neither tested recipe reproduces the phase 2c compactness. This does not show that nesting and reconstruction cost are jointly necessary; other recipes were not tested. |

A "partial" arm W result is read as "not pass" in the table and reported with its fractions.

**Guard rails** (an arm that fails one is reported with a caveat and does not enter the joint
table):

- Arm W: task-validation FVU at most 0.0144 on every seed; training dead fraction below 10%; full
  decoded write fidelity in [0.90, 1.10] on every neutral cell.
- Arm T: task-validation FVU within [0.0183, 0.0223] on every seed (the matching condition);
  training dead fraction below 10%; full decoded fidelity in [0.90, 1.10] on every neutral cell.

If any main seed misses its arm's FVU condition, the arm is reported with a caveat and excluded
from the joint table; the pilot is not rerun and no other setting is selected. The literal
bounds 0.0144, 0.0183 and 0.0223 are used as written (not recomputed from the reference). The
training summary's generic `accepted` field uses different thresholds and is not used.

The guard rails are checked from all three c24 FVU and dead-fraction rows and all 18 c24
neutral-ink fidelity values (test_iid and test_font, templates 0, 1 and pooled, three seeds).
Codes and transfer run for an arm even if its summary shows a guard-rail failure, so that the
arm can be reported descriptively.

No verdict is applied unless the transfer run covers 108 of 108 test groups (54 of 54 for the
conflict follow-up) with no excluded rows.

**Secondary outcomes** (reported, not gating), per arm against phase 2b and phase 2c: SAE k = 1 and
k = 16 fractions, the "PCA more compact" check, top-4 dev edit energy (aggregation A), the
fraction of top-4 ranking entries with index < 128 (arm W only, since arm T has no prefixes; it
is reported for arm T only as a reference), task-validation dead fraction, readout flag counts and
the absorption-flag fraction at c24.

## Implementation scope

1. `experiments/sae_analysis/train.py`: optional `matryoshka_prefix_weight` (CLI
   `--matryoshka-prefix-weight`), allowed only with `--matryoshka-prefixes`, in the open interval
   (0, 1). With no weight given, the phase 2c loss and outputs must stay bit-identical. Record it in
   `train_config` only when used, with a resume default of `None`, and refuse to resume with a
   mismatched value.
2. `experiments/stroop/sae_train.sbatch`: environment variable `MATRYOSHKA_WEIGHT` (empty by
   default) passed to `--matryoshka-prefix-weight` and included in the completed-run check.
3. Tests: weight 0.8 equals the unweighted phase 2c loss on a fixed batch; the weighted loss equals
   a hand computation on a toy model; invalid weights (0, 1, negative, without prefixes) are
   rejected; resume refuses a mismatched weight.
4. Burst scripts (kept in `.agent_work`, not committed): a pilot script for both arms, and per-arm
   main scripts that check script hashes, create the symlinks, and chain training -> summary ->
   codes -> transfer and conflict with `afterok` dependencies, as in phase 2c.
5. The comparison script gains a site restriction (`--sites c24`) so that the c21 sections are
   skipped instead of reported missing, and an option for the arm T FVU matching band.

## Limitations known in advance

- One knob per arm. Arm W changes the prefix weight, not width or BatchTopK. Arm T degrades
  reconstruction by shortening training; other ways of degrading it (smaller k, smaller width)
  could act differently. A short run also changes dictionary maturity and data exposure, and it
  gets no dead-latent resampling opportunity (the 6000-step runs have three).
- Matching aggregate task-validation FVU leaves other properties free: task-validation dead
  fraction, realized L0, error on edit-relevant tokens, and the effective ratio of auxiliary to
  reconstruction loss. These are reported where the pipeline measures them.
- Arm W's FVU condition is a ceiling. A selected lambda may still reconstruct up to 25% worse
  than phase 2b.
- The pilot selects on seed 0 only. The guard rails then check all three seeds.
- c24 only. Phase 2c showed no compactness change at c21, so c21 is not retrained.
- Same stimulus, cohort-size and glyph-size confound limits as phases 2, 2b and 2c.
