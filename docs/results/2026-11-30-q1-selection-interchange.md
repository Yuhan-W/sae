# Q1 results: where does "select the right-hand object" live?

> Code, data and design docs for this note are archived on branch `q1-selection-interchange`; Q1 has been handed over to Yuhan.

Date: 2026-11-30. Design: `docs/experiments/2026-11-30-q1-selection-interchange.md`.
Model: Qwen2-VL-7B-Instruct, revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, bf16, one A100 40GB
on NYU Burst (account csci_ga_2271-2026fa).

## Runs
| Run | Slurm job | Scope | Wall time |
|---|---|---|---|
| Smoke | 47907 | 4 groups, 2 layers | 4.6 min |
| Phase A dev | 47918 | 16 dev groups, 10 layers, 2 sites, 5 conditions | 11.4 min |
| Phase A test | 47927 | 60 test groups x 2 templates, 16 layers (0,3,...,12,15-24,27) | 53 min |
| Phase B | 47928 | text SAEs (L12, L21; 3 seeds) + decompositions on test | see `q1-phaseB-47928.out` |

Data: `runs/q1_selection/data_g60x60` (60 dev + 60 test groups, disjoint shape quadruples).
SAE training pairs: `runs/q1_selection/data_train400` (400 groups, seed 20261201, disjoint from
dev/test). Total GPU use for Q1: about 3 GPU-hours (cap 8).

All numbers below are test split, 60 groups x 2 templates = 120 (group, template) pairs, no
exclusions (the unpatched model answered every donor and receiver correctly). CIs are 95%
group-bootstrap (1000 resamples). dM_sel is the change in M_sel = log p(D) - log p(C) from the
unpatched receiver; dM_cont is the change in M_cont = log p(B) - log p(D). Outcome counts are the
argmax among the six shapes: original (C), transfer (D), content (B), donor_left (A), other.

## Phase A: layer profile (cross-query condition)

### Position-word token
| Layer | dM_sel [95% CI] | original / transfer / content |
|---|---|---|
| 0 | 25.56 [24.23, 27.12] | 0 / 120 / 0 |
| 6 | 25.59 [24.17, 27.00] | 0 / 120 / 0 |
| 12 | 24.64 [22.99, 26.16] | 0 / 120 / 0 |
| 15 | 14.98 [13.95, 15.91] | 21 / 99 / 0 |
| 16 | 14.34 [13.63, 15.44] | 20 / 100 / 0 |
| 17 | 10.35 [9.81, 11.47] | 109 / 11 / 0 |
| 18 | 0.89 [0.75, 1.13] | 120 / 0 / 0 |
| 20 | 0.09 [0.09, 0.13] | 120 / 0 / 0 |
| 21-27 | 0.00 | 120 / 0 / 0 |

### Final prompt token
| Layer | dM_sel [95% CI] | dM_cont [95% CI] | original / transfer / content |
|---|---|---|---|
| 0-16 | within +-0.13 | within +-0.3 | 120 / 0 / 0 |
| 17 | 0.85 | -0.66 | 120 / 0 / 0 |
| 18 | 17.14 [15.81, 18.15] | -9.59 [-10.71, -8.66] | 19 / 101 / 0 |
| 19 | 15.11 | -7.62 | 32 / 88 / 0 |
| 20 | 19.89 | -9.03 | 1 / 119 / 0 |
| 21 | 21.37 [19.63, 22.21] | -5.38 [-6.81, -4.08] | 0 / 113 / 7 |
| 22 | 19.19 | -1.15 | 0 / 60 / 60 |
| 23 | 17.12 | 3.59 | 0 / 12 / 108 |
| 24 | 15.38 [14.26, 16.77] | 6.35 [5.81, 6.89] | 0 / 0 / 120 |
| 27 | 12.41 [11.17, 13.72] | 12.34 [10.89, 13.52] | 0 / 0 / 120 |

The profile matches the design's prediction with a sharp handoff. The side being asked about is
read from the position-word token through layer 16; by layer 18 the position-word effect has
dropped below 1 nat with no outcome flips, and it is 0.00 from layer 21. It appears at
the final token at layer 18. From layer 18 to 21 the final-token state carries "which side" but not
yet "which shape" (selection transfers, content does not). From layer 22 the state carries the
retrieved shape itself (content copy), complete by layer 24. The selection band at the final
token is layers 18-21, peaking at 20-21.

### Controls
| Condition @ site, layer | dM_sel [95% CI] | outcomes original |
|---|---|---|
| identity @ every site and layer | 0.000 [0.000, 0.000] | 120 |
| same-query @ position 12 | -0.004 [-0.031, 0.000] | 120 |
| random-matched @ position 12 | 0.007 [-0.004, 0.072] | 120 |
| same-query @ final 18 | 0.09 [-0.03, 0.25] | 120 |
| random-matched @ final 18 | 0.14 [0.06, 0.22] | 120 |
| same-query @ final 20 | 0.94 [0.64, 1.45] | 120 |
| random-matched @ final 20 | 0.17 [-0.01, 0.38] | 120 |
| same-query @ final 21 | 1.85 [1.25, 3.00] | 119 |
| random-matched @ final 21 | 0.23 [-0.09, 0.33] | 120 |
| same-query @ final 22 | 4.03 [3.58, 4.96] | - |

Same-query at final layers 24 and 27 moves all 120 receivers to the donor's own answer (A, the
donor's left shape), the expected content copy when both prompts ask "left".

### Swapped site (donor position-word state written into the receiver final token)
| Layer | dM_sel [95% CI] | original / transfer / content / donor_left / other |
|---|---|---|
| 12 | 11.70 [9.94, 13.26] | 55 / 43 / 8 / 9 / 5 |
| 21 | 14.00 [13.38, 15.49] | 25 / 89 / 2 / 1 / 3 |

The reverse direction (final-token state into the position word) has a much smaller effect
(3.94 at layer 12, 0.09 at layer 21) and no outcome flips.

### Verdict under the pre-registered rule
- Position word, layers 0-12: **selection transfer passes** (CI excludes zero; same-query and
  random CIs include zero; identity exact; the control rows above are tabulated at layer 12).
  Layers 15-16 transfer but their controls are slightly non-zero (random-matched 0.19-0.22, CI
  excluding zero; these values come from the run outputs and are not in the Controls table), so
  they pass on effect size but not under the strict control criterion.
- Final token, layers 18-21: **large transfer, strict rule not met.** The cross-query effect is
  17-21 nats with 101-120 of 120 flips, but at layers 19-21 the same-query control shifts M_sel by
  0.7-1.9 nats (CI excluding zero; no outcome flips except 1 of 120 at layer 21), and at layer 18
  random-matched shifts it by 0.14. The controls are 10-100x smaller than the effect, but the rule
  as written requires CIs that include zero. We report this as a failure of the strict rule and do
  not relax it after the fact. The same-query shift grows with layer (0.09 at 18, 4.0 at 22),
  consistent with partial content leakage starting before layer 22.

The swapped-site result was predicted to be weak and is not: at layer 21 the donor's position-word
state, written into the receiver's final token, flips 89 of 120 answers to the other side. So the
"which side" code at the final token at layer 21 is at least partly readable from the
position-word representation, not a final-token-specific format. This weakens the design's claim
that the swapped site separates "which token" from "which content", and it should be read as
evidence of a shared side code across the two positions.

## Phase B: sparse and low-rank decompositions

### SAEs
TopK SAEs (width 4096, k 32, 2000 steps) trained on text-token residuals from the 400 training
groups (16 shards x 3500 tokens). Reconstruction is excellent but most latents never fire:
| Layer | FVU | dead latents |
|---|---|---|
| 21 | 0.0046 | about 74% |
| 12 | 0.0023 | about 77% |
These SAEs effectively have about 1000 live latents. Results below should be read as "a small
undertrained text SAE", not as a test of SAEs in general.

### Final token, layer 21 (test, 60 groups; ranking and PCA fit on dev)
Fraction of the raw edit's median dM_sel (raw = 21.37 [19.60, 22.18]); `nm` = norm-matched to the
raw edit. The raw CI differs slightly from the Phase A value for the same cell ([19.63, 22.21])
because the decomposition summary uses a different bootstrap seed (20261130 instead of 0); the
median is identical.

| Method | k=1 | k=4 | k=16 | k=64 |
|---|---|---|---|---|
| SAE decoded edit (all latents) | 1.00 (all seeds) | | | |
| SAE top-k, seed 0 | 0.15 | 0.53 | 0.72 | 0.95 |
| SAE top-k, seed 1 | 0.01 | 0.19 | 0.64 | 0.99 |
| SAE top-k, seed 2 | 0.04 | 0.16 | 0.66 | 0.97 |
| SAE top-k nm, s0 / s1 / s2 | 0.69 / 0.24 / 0.28 | 0.94 / 0.74 / 0.72 | 0.91 / 0.90 / 0.91 | 0.99 / 1.01 / 0.99 |
| PCA top-k | 0.74 | 0.90 | 0.99 | 1.00 |
| PCA top-k nm | 0.85 | 1.00 | 1.01 | 1.00 |
| random k-dim (5 draws, range) | 0.00 | 0.00 | 0.00 | 0.00-0.01 |
| random k-dim nm (5 draws, range) | 0.02-0.03 | 0.01-0.03 | 0.01-0.05 | 0.04-0.10 |

Reading:
- The selection edit at final L21 is **low-rank**: one PCA direction carries 74% of the effect
  (85% at matched norm) and four directions carry 90-100%. Random subspaces of the same size carry
  almost nothing (at most 10% even at k=64, norm-matched), so the effect is specific.
- **SAE latents do not carry it compactly.** Under the 80% criterion, SAE top-k first passes at
  k=64 unnormalized (all three seeds) and at k=16 norm-matched (all three seeds, 0.90-0.91). PCA
  passes at k=4 unnormalized and k=1 norm-matched.
- **Seed consistency is poor at small k.** The best single latent recovers 15% (seed 0) vs 1% and
  4% (seeds 1, 2); at k=4, 53% vs 19% and 16%. At k>=16 the seeds agree. (We did not compare
  latent directions to the PCA direction directly; that is listed under next steps.)

### Position word, layer 12 (test, 60 groups)
Raw edit median dM_sel = 24.64 [22.94, 26.14] (bootstrap seed 20261130; Phase A reports
[22.99, 26.16] for the same cell with seed 0).

| Method | k=1 | k=4 | k=16 | k=64 |
|---|---|---|---|---|
| SAE decoded edit (all latents) | 1.00 (all seeds) | | | |
| SAE top-k, s0 / s1 / s2 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.96 / 0.93 / 0.89 | 1.00 / 1.00 / 1.00 |
| SAE top-k nm, s0 / s1 / s2 | 0.85 / 0.88 / 0.02 | 1.00 / 0.96 / 0.84 | 1.02 / 1.00 / 0.99 | 1.00 / 1.00 / 1.00 |
| PCA top-k | 1.01 | 1.00 | 1.00 | 1.00 |
| PCA top-k nm | 1.00 | 1.00 | 1.00 | 1.00 |
| random k-dim nm (5 draws, range) | -0.01 to 0.01 | -0.01 to 0.01 | 0.00-0.01 | -0.00 to 0.00 |

Reading:
- At the position word the edit is essentially one-dimensional: PCA-1 recovers 100% of the effect.
  This is expected, because the receiver and donor differ here in the token itself ("left" vs
  "right"), so the edit is mostly the token-identity difference rather than a computed variable.
- SAE top-1 and top-4 latents at their natural scale recover nothing (0.00), but norm-matched they
  recover 85-100% for seeds 0 and 1. The selected latents point in the right direction but their
  activation difference is tiny in norm; the large difference is spread across the other latents.
  Seed 2's top-1 latent fails even norm-matched (0.02). Under the 80% rule, SAE top-k passes at
  k=16 unnormalized (all seeds, 0.89-0.96) and at k=4 norm-matched (all seeds, 0.84-1.00).

## Interpretation
1. Q1's three outcomes are all observed, at different layers of the final token: no effect (star)
   up to layer 16, selection transfer (triangle) at layers 18-21, content copy (square) from layer
   22-24. Selection is first carried by the position word (layers 0-12 under the strict rule; the
   transfer continues at layers 15-16 with slightly non-zero controls), then handed to the final
   token around layers 17-18, then converted into the retrieved shape at layers 22-24.
2. At the final token in the selection band, the "which side" information is close to
   one-dimensional in the residual stream (one PCA direction recovers most of the effect). At the
   position word it is exactly one-dimensional, but there it is largely the input token identity.
3. A small text-token TopK SAE spreads that direction over many latents and different seeds split
   it differently. So "SAE latents isolate the selection component" is not supported here; "a
   low-rank linear direction isolates it" is.

## Caveats
- The strict decision rule fails at the final token because the same-query control is not zero at
  layers 19-21; the effect size is far larger, but the rule was not met.
- The swapped-site control transfers selection strongly at layer 21, against the design's
  prediction.
- The SAEs have 74-77% dead latents and were trained for only 2000 steps on 56k tokens, with the
  default AuxK loss of `experiments/sae_analysis/train.py` (coefficient 1/32). Better SAEs (more
  data, longer training, a stronger AuxK coefficient or dead-latent resampling) might recover the
  direction in fewer latents.
- PCA is fit on dev edits for exactly this contrast, while SAE latents are generic; PCA has an
  advantage by construction. A fairer comparison would add a supervised linear probe direction
  trained on separate data.
- One model, synthetic two-object scenes, six shapes.

## Next step
1. Train better text SAEs at layer 21 (10x tokens, a stronger AuxK coefficient, check dead
   fraction under 10%) and
   rerun the final-L21 decomposition; about 1.5 GPU-hours.
2. Check whether the top PCA direction at L21 is the same direction used at the position word at
   L12 (cosine, and cross-site patching along that direction only); this tests the shared side code
   suggested by the swapped-site result.
3. Add a same-query control on the PCA-1 edit, to see whether the low-rank direction is cleaner
   than the full residual swap (which leaks some content at layers 19-21).
