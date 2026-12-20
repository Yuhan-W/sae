# Q2 phase 2c: do Matryoshka SAEs carry the text-site ink edit in fewer latents?

Date: 2026-12-08. Status: design, fixed before any phase 2c run. Builds on
`docs/experiments/2026-12-06-q2-sae-retrain.md` (phase 2b design) and
`docs/results/2026-12-08-q2-sae-retrain.md` (phase 2b results).

## Motivation

Phase 2b retrained the TopK SAEs with better reconstruction, but at the text sites the ink edit
became less compact in the SAE basis: at c24 the smallest unscaled budget that carries the edit
rose from k = 4 to k = 16 (k = 4 fractions 0.70-0.82), while dev-fit PCA carries it with one
direction (0.97-0.99). The top-4 c24 latents hold 0.70-0.79 of the dev edit energy, PCA k = 1
holds 0.96-0.97, and the absorption screen flags 63-86% of eligible site c latents.

Published evaluations report the same direction: SAE probes trail logistic regression on sparse
probing (Kantamneni et al., 2025, arXiv:2502.16681), SAEs trail difference-in-means for concept
detection (AxBench, Wu et al., ICML 2025), and feature absorption appears in every LLM SAE tested
and is not removed by changing width or sparsity (Chanin et al., NeurIPS 2025, arXiv:2409.14507).
Matryoshka SAEs (Bussmann et al., ICML 2025, arXiv:2503.17547) train nested prefixes of the
dictionary to reconstruct the input on their own. On Gemma-2-2B they report a first-letter
absorption rate of 0.05 versus 0.49 for BatchTopK at L0 = 40, with variance explained 0.70 versus
0.72. If absorption is what spreads the ink edit over many text latents, a Matryoshka SAE should
concentrate it in fewer latents.

## Question

With everything else held at the phase 2b recipe, does a Matryoshka training objective make the
text-site SAEs carry the ink edit in fewer latents, without losing reconstruction or behavioral
fidelity?

This is a test of one published remedy, not a general claim about SAEs.

## Method

### Model change (training loss only)

For a normalized token x in R^d (column vector), the SAE is unchanged: z = TopK_k(ReLU(W_e (x -
b_d) + b_e)) in R^m with m = 4096 and k = 32, and W_d in R^{d x m} has unit-norm columns. For a
prefix size p <= m let x_hat_p = W_d[:, 1:p] z[1:p] + b_d, the reconstruction from the first p
latents only (the decoder bias is included in every prefix). The training reconstruction term is

    L_rec = (1 / |P|) sum_{p in P} w(x) ||x - x_hat_p||^2,

averaged over the batch, where w(x) is the existing source-balancing weight (1 for visual SAEs)
and P = {128, 384, 896, 1920, 4096}. These are the fractions 1/32, 3/32, 7/32, 15/32 and 1 of the
dictionary, the same fractions as the paper's Gemma-2-2B setup (2048 ... 65536). The auxiliary
dead-latent loss, dead-latent bookkeeping and logged `train_mse` use the full reconstruction
(p = m) as before.

Deviations from the paper, chosen so the trained checkpoint stays a plain `TopKSAE` and every
downstream tool (splice, codes, readout, transfer) runs unchanged:

- Per-token TopK (k = 32) instead of BatchTopK with an inference threshold.
- Prefix terms are averaged instead of summed, so the loss scale and the gradient-clipping
  threshold (1.0) stay comparable to phase 2b. With Adam this mainly changes the effect of
  clipping. With the auxiliary coefficient unchanged (0.25), averaging also gives the auxiliary
  loss about five times the weight relative to reconstruction that it would have under the summed
  objective. Early latents still receive reconstruction gradients from more prefix terms than late
  ones, which is the mechanism under test.
- Width 4096 instead of 65536.

### Runs

- SAEs: c21 and c24 (the sites where phase 2b lost compactness), seeds 0, 1, 2. Six training tasks.
- Recipe otherwise identical to phase 2b: same collection (`sae_collect_v4`), PER_WORD_FONT = 10,
  width 4096, k = 32, 6000 steps, LR warmup 300, decay over the last 30%, BALANCE = 1, same C4
  activations and limits, same seeds.
- Output root `runs/q2_stroop/sae_v5_mat/`. The a6 and a12 entries of that root are symlinks to the
  phase 2b checkpoints (`../sae_v4/a6_s<seed>`, `../sae_v4/a12_s<seed>`) so that the codes and
  transfer jobs, which expect all four SAEs, run unchanged. Site a results from this root
  reproduce phase 2b and are used only as a consistency check.
- Evaluation pipeline identical to phase 2b: training summary, splice (`NAMES=c21,c24`), codes
  (capture, prepare, readout with `--data`), transfer on the 108 test groups restricted to the text
  sites (`LAYERS_A=none`; the site a writes would repeat phase 2b exactly), and the c24 test_iid
  conflict follow-up (k in {1, 4}).
- No width or steps pilot: the only change is the loss.

## Measures and decision rules (fixed in advance)

Phase 2b TopK SAEs (same seeds, data and steps) are the control. PCA and random-subspace
baselines are unchanged.

Primary outcome:

- **Compactness at c24.** The unscaled SAE k = 4 write carries the edit (all three seeds >= 0.80
  of the raw ink effect on neutral pairs) on both test_iid and test_font.
  - Pass on both splits: "Matryoshka training restores k = 4 compactness at c24".
  - Fraction rises by at least 0.05 on every seed and split but some seed stays below 0.80:
    "partial improvement".
  - Otherwise: "no improvement from Matryoshka training at c24".

Secondary outcomes (reported, not gating):

- c21 unscaled k = 4 carries on both splits.
- Top-4 dev edit energy at c24 and c21 (`prepared.json`), against phase 2b (0.70-0.79 and
  0.74-0.83) and PCA k = 1 (0.96-0.97 at c24).
- SAE k = 1 fractions against PCA k = 1. If PCA k = 1 carries (>= 0.80) and the SAE k = 1 write does
  not, the result is reported as "PCA more compact" even when SAE k = 4 passes.
- Rank of the selected latents: fraction of the top-4 ranked latents with index < 128 (the first
  prefix). This checks whether the edit moved into the coarse prefix.

Guard rails (a pass or a null on the primary outcome is reported with a caveat if any fails,
because degraded reconstruction could explain either):

- Task-validation FVU no more than 25% above phase 2b (c21 0.0091, c24 0.0115).
- Training dead fraction below 10%.
- Full decoded write fidelity in [0.90, 1.10] on every neutral cell.

No verdict is applied unless the transfer run covers 108 of 108 test groups (54 of 54 for the
conflict follow-up) with no excluded rows.

Also reported as in phase 2b: readout flag counts at site c (phase 2b: 31 of 48) and the
absorption-flag fraction (phase 2b: 63-86%). The splice test is expected to stay uninformative at
c21 and c24 and is run only for the record.

## Implementation scope

1. `experiments/sae_analysis/train.py`: optional `matryoshka_prefixes` (CLI
   `--matryoshka-prefixes 128,384,896,1920`, full width implied). It must be strictly increasing
   and below width. Record it in `train_config`, with a resume default of `None`. With no prefixes
   the loss and every output must be bit-identical to the current code.
2. `experiments/stroop/sae_train.sbatch`: environment variable `MATRYOSHKA` (comma list, empty
   by default) passed through to `--matryoshka-prefixes`.
3. A submission script that creates the symlinks, checks script hashes, and chains training ->
   summary/splice -> codes -> transfer and conflict with `afterok` dependencies, as in phase 2b.
4. Tests: no-prefix equivalence with the current loss on a fixed batch; the prefix loss equals a
   hand computation on a toy model; invalid prefix lists are rejected; resume refuses a mismatched
   prefix list.

## Limitations known in advance

- One published variant with three deviations (per-token TopK, averaged loss, small width). A
  null result does not rule out BatchTopK or wider Matryoshka SAEs.
- Ranking by dev edit energy ignores latent order, so the nested structure helps only through the
  dictionary it produces.
- Same stimulus, cohort-size and size-confound limits as phases 2 and 2b.
