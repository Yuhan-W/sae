# Q2 phase 2b: retraining the Stroop SAEs

Date: 2026-12-06. Parent design: `docs/experiments/2026-12-02-q2-stroop.md` (phase 2). Results that
motivate this: `docs/results/2026-12-06-q2-stroop-sae.md` ("Diagnosis of the acceptance failure").

## Question

Phase 2 found that the SAE-decoded edit reproduces the raw ink edit behaviorally, that the SAE basis
is much less compact than PCA (k = 64 latents versus 4 PCA directions at the image tokens), and that
an aggregate of ink-selective latents does not track the raw readout reliably. All four SAEs failed
the pre-registered FVU acceptance. The diagnosis attributes the failure to an uncalibrated bar and
to the training recipe: visual SAEs overfit a small training set (train FVU 0.041-0.046, held-out
0.066-0.077), text SAEs spend about 98% of their loss on generic C4 text, and the dictionaries are
narrow (4096 latents for a 3584-dimensional residual).

This phase asks whether the phase 2 conclusions survive better-trained SAEs:

1. Do retrained SAEs pass a downstream acceptance bar fixed in advance?
2. With those SAEs, how many latents carry the ink edit (budget), and does the latent readout agree
   with the raw readout?

If the budget and readout results do not change, they cannot be attributed to poorly trained SAEs.
If they change, the change is a finding about dictionary quality or width.

## What changes

| Item | Phase 2 | Phase 2b |
|---|---|---|
| `sae_train` groups collected | 312 (4 of 10 layouts per word and font) | 780 (all 10 layouts) |
| Learning rate | constant 5e-4 | 5e-4, linear warmup over 300 steps, linear decay to 0 over the last 30% of steps |
| Text loss | MSE over the mixed rows (task share about 34%) | Batches drawn 50% task rows, 50% C4 rows; each source's squared error divided by that source's training variance per token (an FVU-weighted loss) |
| Width | 4096 | 4096, 16384 or 28672 (about 8x d_model), chosen by the pilot rule below |
| Acceptance | task-val FVU <= 0.05 (visual) or <= 0.01 (text), training dead < 10% | downstream splice recovery (below) and training dead < 10%; FVU reported, not gating |

Unchanged: TopK with k = 32, AuxK (k_aux 256, coefficient 0.25), dead-latent resampling every 1000
steps until 60% of training, batch 4096, three seeds (0, 1, 2), the sites and layers (a6, a12, c21,
c24), the a6 shape-scene mix, the C4 sources, and the group-held-out validation split (every tenth
group). The evaluation dataset (dev, test_iid, test_font; seed 20261202) is unchanged.

## Acceptance (fixed before any phase 2b run)

**Splice recovery.** On the 48 dev neutral groups, for every ink and every ink-question template,
the image's states at the site are replaced by (i) the SAE reconstruction R(h) of the same states
(all image tokens at site a; the final prompt token at site c), and (ii) a mean baseline: at site a,
the per-position mean of the dev neutral states (one vector per image-token position, which keeps
the average spatial layout); at site c, the mean final-token state of the dev neutral prompts for
that template. With the candidate-normalized ink loss L = -log p(true ink | 6 ink names) (surface
forms merged as in phase 0), recovery is

recovery = (mean L_mean - mean L_splice) / (mean L_mean - mean L_clean),

averaged over all dev neutral prompts, with a 95% interval from a bootstrap over groups. A replay
control writes the captured clean states h back through the same write path as R(h); its loss
L_replay differs from L_clean only by the capture-to-intervention path (bf16 batching). The
acceptance statistic uses the replay as the reference,

recovery_replay = (mean L_mean - mean L_splice) / (mean L_mean - mean L_replay),

and the replay must stay within 10% of the gap of the clean loss (a larger shift indicates a broken
write path). An SAE is accepted if recovery_replay >= 0.90 for each of its three seeds and its
training dead fraction is below 10%. If mean L_mean - mean L_replay < 0.1 nats for a site and layer,
the splice test is uninformative there and that site is reported as such. Only a run over all 48 dev
neutral groups can certify. The three mean losses are always reported, recovery is also
broken down by ink and by template, and at site a recovery against a single pooled mean vector is
reported as a secondary, more lenient baseline. Dev is not used to train the SAEs; it is used (as in
phase 2) to rank latents and fit PCA bases.

A pass shows that the reconstruction preserves what the model uses to name the ink of a neutral
word. It does not by itself show that conflict edits or the latent readout are faithful; those are
measured separately in the main run.

**Reported, not gating:** task-val FVU (with glyph/background or final/non-final subsets),
task-only training FVU (so that the train-validation gap compares task rows with task rows), held-out
C4 or shape FVU, L0, dead fractions on the mixed training rows and on task rows alone.

The phase 2 SAEs are also measured with the splice test in the pilot, so the new bar can be compared
with the old SAEs.

## Pilot (decides width and steps)

After the new collection, train seed 0 of a12 and c24 at widths 4096, 16384 and 28672 with the new
recipe (6000 steps), logging validation FVU every 500 steps, each width in its own output root. Run
the splice test on these six SAEs and on seed 0 of the four phase 2 SAEs.

Width rule. A site is usable for the pilot decisions if its mean-minus-replay gap is at least 0.1
nats and its replay check passes. The replay does not involve the SAE, so a failed replay check marks
the write path at that site as unreliable for every width; the site is then reported but excluded from
the decisions. For each width, let r_min be the smaller of its a12 and c24 replay-reference recoveries
over the usable sites (if only one site is usable, use its recovery alone). Among widths with
r_min >= 0.90, choose the smallest width whose r_min is within 0.01 of the highest r_min among those
widths. If no width reaches 0.90, apply the same rule to all three widths. FVU does not enter the rule. If neither site is usable, use an FVU score instead:
for each site, divide a width's task-val FVU by the lowest task-val FVU among the three widths at that
site, and let the score be the larger of the two ratios; choose the width with the lowest score, and a
larger width wins only if its score is lower by more than 0.05. There is no GPU-hour cap on this phase,
so cost does not enter the rule.

Steps rule. At the chosen width, also train seed 0 of a12 and c24 for 12000 steps (same schedule
fractions). If r_min is defined, use 12000 steps in the main run if r_min improves by more than 0.01 or
task-val FVU drops by more than 5% at either site without r_min falling by more than 0.01. If neither
site is usable, use 12000 steps if task-val FVU drops by more than 5% at either site and rises by no
more than 1% at the other. Otherwise use 6000. Firing and dead fractions over the last 1000 steps are
inspected and reported.

Before any width or steps decision, check that each pooled splice cell covers all 48 dev neutral groups
and 576 prompts. Runs with `MAX_GROUPS` set are smoke tests only.

The pilot SAEs are seed 0 only and are not used in the main results; the main run retrains every
seed, so the pilot is a selection step, not an independent confirmation.

## Main run

1. Collection: 780 `sae_train` groups (all layouts; 702 train and 78 validation groups), same
   layers, inks, prompts and token selection as phase 2. The a6 shape-scene export is matched to
   the Stroop training-row count but capped at the rows available (about 226k Stroop training rows
   versus at most 184k shape rows, of which 5% are held out), so the a6 mix is no longer 1:1; the
   requested and actual counts are recorded.
2. Training: 4 site-layers x 3 seeds with the pilot's width and steps.
3. Acceptance summary (splice, dead, FVU table).
4. Evaluation, unchanged code and settings, with the new SAEs: codes capture and prepare, readout
   (the revised symmetric readout), edit writes on test pairs, and the c24 conflict follow-up.

Each pilot width and the main run use their own output roots and an explicit collection path;
text SAEs train one seed at a time (`CONCURRENT=1`) because three concurrent C4-loading processes
exhausted host memory in phase 2.

Every claim is reported for the new SAEs next to the phase 2 values. Accepted or not, all results are
reported; a failed acceptance qualifies them as in phase 2.

## Compute

No GPU-hour cap (user decision, 2026-12-06). Estimate on one A100: collection 1.5-3 hours,
pilot about 4-6, main training 2.5-15 depending on width and steps, evaluation about 2. Each GPU step is preceded by a strong-model audit of its design and code.

## Revisions before the first run

A strong-model audit of this design and the training code (2026-12-06, before any phase 2b job)
led to these changes (a second audit added the replay control, per-template cells at site a, data
provenance checks before reusing a trained seed, and task-only metrics for the a6 mix; a third
audit led to the usable-site definition, the FVU score for the case with no usable site, and the
48-group coverage check before pilot decisions; a fourth audit led to the unambiguous width tie
rule): the site a mean baseline is per position rather than one pooled vector (the
pooled vector removes spatial structure and makes recovery easier); the width rule ranks widths by
the worse of the two sites' recoveries instead of requiring FVU to fall (FVU falls with width almost
by construction); the steps rule tests a longer run instead of only allowing a shorter one; the
shape-scene export is capped at the rows available; resampling respects source balancing; task-only
training metrics are reported.

## Limitations known in advance

- The new acceptance bar is set after the phase 2 SAEs failed the old one; it is fixed before any
  phase 2b result, and this note records why the bar changed.
- Dev neutral groups both rank latents and serve the splice test.
- Width is chosen among three values only; k = 32 is not varied.
- Only 16 of phase 2's 32 validation groups remain held out (the validation split is every tenth
  group of the larger collection), so FVU comparisons with phase 2 are not paired.
- Dead-latent resampling draws replacement directions from the pooled training rows; with source
  balancing the pool is balanced and errors are weighted by source (see the code), but a latent that
  fires only on C4 still counts as alive in the training dead fraction, so the task-only dead
  fraction is reported as well.
