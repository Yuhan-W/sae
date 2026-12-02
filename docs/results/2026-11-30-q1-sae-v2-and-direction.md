# Q1 follow-up: better text SAEs and the final-token side direction

> Code, data and design docs for this note are archived on branch `q1-selection-interchange`; Q1 has been handed over to Yuhan.

Date: 2026-11-30. Design: `docs/experiments/2026-11-30-q1-sae-v2-and-direction.md` (project copy:
`design/2026-11-30-q1-sae-v2-and-direction.md`). Follows
`docs/results/2026-11-30-q1-selection-interchange.md`. Model and data as there (Qwen2-VL-7B-Instruct,
revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, bf16, one A100 40GB on NYU Burst; evaluation on
`runs/q1_selection/data_g60x60`, dev for fitting/ranking, test for reporting, 60 groups x 2 templates).

## Runs
| Run | Slurm job | Scope | Wall time |
|---|---|---|---|
| Smoke | 48762 | 8 training groups, 20k generic tokens, 200-step SAE, 4-group direction comparison | 5.1 min |
| Collection | 48853 | 1200 new training groups (seed 20261202; 168k question tokens at L12, L21) + 400k generic tokens | 24.3 min |
| Train + evaluate | 48996 | arms A/B/C seed 0, arm C seeds 1-2, final@L21 decomposition, direction comparison | about 73 min |

Total GPU use for this follow-up: about 1.7 GPU-hours (budget 1.5, cap 2.0). Job 48780 (first
collection submit) was held by Slurm with "user env retrieval failed" and never started.
Generic text: first 6M characters of C4 `en` validation shard 0 (Project Gutenberg returns HTTP 503
from the Burst cloud nodes). Orchestration script: `runs/q1_v2/q1v2_run_all.sbatch` on Burst.

## SAE arms (layer 21, width 4096, k 32, 6000 steps, batch 4096)
Task tokens: 151,200 train / 16,800 validation (group-held-out). Arm C adds 352,000 generic tokens
(task share about 30%) and holds out 20,000 generic tokens.

| Arm | Data | Anti-dead | Task-val FVU | Dead (train set) | Dead (task val) | Generic-val FVU |
|---|---|---|---|---|---|---|
| A s0 | task, 3x | AuxK 1/32 (default) | 0.0038 | 76.1% | 76.5% | - |
| B s0 | task, 3x | AuxK 1/4, aux_k 256, resample every 1000 to step 3600 | 0.0038 | 74.7% | 75.1% | - |
| C s0 | task 3x + generic | as B | 0.0083 | 0.0% | 53.8% | 0.346 |
| C s1 | as C s0 | as B | 0.0085 | 0.0% | 53.3% | 0.346 |
| C s2 | as C s0 | as B | 0.0084 | 0.0% | 55.3% | 0.347 |

- More task data alone (A) leaves the dead fraction where it was (74-77% before, 76% now).
- Resampling (B) revives latents but they die again: 406, 1547 and 2628 latents were resampled at
  steps 1000, 2000 and 3000. On this low-diversity text the extra latents have nothing to encode.
- Mixing in generic text (C) gives no dead latents on the training mix. About half of the latents
  never fire on the question tokens, which is expected: they encode generic text.
- Cost: task-val FVU doubles (0.0038 -> 0.0083), and generic text is reconstructed poorly
  (FVU 0.35), so arm C is a better-used but still small, undertrained dictionary.
- Pre-registered choice (task-val FVU <= 0.01, lowest training-set dead fraction): arm C. It meets the
  pre-registered success criterion (dead fraction < 10%, measured over its own training mix).

## Final token, layer 21: decomposition with the arm C SAEs (test, 60 groups)
Fraction of the raw edit's median dM_sel (raw = 21.37 [19.60, 22.18]); `nm` = norm-matched. The raw,
PCA and random rows reproduce the earlier run exactly (same data and fits).

| Method | k=1 | k=4 | k=16 | k=64 |
|---|---|---|---|---|
| SAE decoded edit (all latents), s0 / s1 / s2 | 1.00 / 0.99 / 0.99 | | | |
| SAE top-k, s0 / s1 / s2 | 0.03 / 0.08 / 0.06 | 0.29 / 0.58 / 0.54 | 0.73 / 0.84 / 0.83 | 1.00 / 0.99 / 0.99 |
| SAE top-k nm, s0 / s1 / s2 | 0.18 / 0.85 / 0.58 | 0.65 / 0.92 / 0.93 | 0.93 / 0.95 / 0.97 | 1.01 / 1.01 / 1.00 |
| Previous SAEs, top-k, s0 / s1 / s2 | 0.15 / 0.01 / 0.04 | 0.53 / 0.19 / 0.16 | 0.72 / 0.64 / 0.66 | 0.95 / 0.99 / 0.97 |
| Previous SAEs, top-k nm, s0 / s1 / s2 | 0.69 / 0.24 / 0.28 | 0.94 / 0.74 / 0.72 | 0.91 / 0.90 / 0.91 | 0.99 / 1.01 / 0.99 |
| PCA top-k | 0.74 | 0.90 | 0.99 | 1.00 |
| PCA top-k nm | 0.85 | 1.00 | 1.01 | 1.00 |
| random k-dim (5 draws) | 0.00 | 0.00 | 0.00 | 0.00-0.01 |
| random k-dim nm (5 draws) | 0.02-0.03 | 0.01-0.03 | 0.01-0.05 | 0.04-0.10 |

Reading:
- The live SAEs carry the edit more compactly at k=4-16 for two of three seeds (k=16: 0.83-0.84 vs
  0.64-0.66 before), but under the pre-registered rule (>= 80% in all three seeds) the verdict is
  unchanged. Smallest k that passes in every seed: SAE top-k k=64 unnormalized and k=16 norm-matched;
  PCA k=4 unnormalized (0.90) and k=1 norm-matched (0.85).
- Single latents still do not carry the effect at natural scale (3-8%). Norm-matched, one seed's top
  latent reaches 85%, the others 18% and 58%.

## Direction comparison (fit on dev, patch on test)
Directions are the first right-singular vectors of the stacked edits dh = h_d - h_r: u_F21 (final
token, L21), u_P21 (position word, L21), u_P12 (position word, L12), u_F21same (final token, L21,
same-query donor).

Geometry:
| Pair | Cosine |
|---|---|
| u_F21 / u_P21 | 0.234 |
| u_F21 / u_P12 | 0.078 |
| u_P21 / u_P12 | 0.623 |
| u_F21 / u_F21same | 0.064 |
| u_F21 vs 100 random unit vectors (mean abs) | 0.014 |

Top-4 principal-angle cosines: F21/P21 0.48, 0.24, 0.08, 0.00; F21/P12 0.11, 0.09, 0.04, 0.03.

SAE alignment with u_F21 (arm C): the best-aligned decoder column has |cos| 0.66 (s0, ranked 2nd
by the decomposition score), 0.52 (s1, ranked 1st) and 0.62 (s2, ranked 1st). The top-ranked
latent of s1 and s2 is therefore the latent closest to the PCA direction, but it captures only about
a quarter to a half of its variance (cos^2 0.27-0.44).

Projection patches (test; fraction of raw; outcomes original / transfer / content / other of 120):
| Edit at final L21 | dM_sel [95% CI] | Fraction | Outcomes |
|---|---|---|---|
| raw | 21.37 [19.60, 22.18] | 1.00 | 0 / 113 / 7 / 0 |
| proj on u_F21 (PCA-1) | 15.81 [15.02, 16.44] | 0.74 | 13 / 107 / 0 / 0 |
| proj on u_P21 | 0.22 [0.16, 0.31] | 0.01 | 120 / 0 / 0 / 0 |
| proj on u_P12 | 0.02 [0.00, 0.03] | 0.00 | 120 / 0 / 0 / 0 |
| constant c * u_F21 (same vector for every group) | 15.54 [14.95, 16.54] | 0.73 | 15 / 105 / 0 / 0 |
| constant along u_P21 | 0.25 [0.17, 0.28] | 0.01 | 120 / 0 / 0 / 0 |
| random unit direction, norm of PCA-1 edit (5 draws) | -0.16 to 0.70 | -0.01 to 0.03 | 120 / 0 / 0 / 0 |
| same-query edit, full | 1.85 [1.25, 3.00] | 0.09 | 119 / 0 / 0 / 1 |
| same-query edit projected on u_F21 | 0.06 [-0.03, 0.09] | 0.00 | 120 / 0 / 0 / 0 |

| Edit at position word L12 | dM_sel [95% CI] | Fraction |
|---|---|---|
| raw | 24.64 [22.94, 26.14] | 1.00 |
| proj on u_P12 | 24.78 [23.43, 26.21] | 1.01 |
| proj on u_F21 | -0.00 [-0.03, -0.00] | -0.00 |
| proj on u_P21 | -0.06 [-0.09, -0.03] | -0.00 |

Reading:
- The final-token selection direction is not the position-word direction. The cosine with the L21
  position word (0.23) is below the pre-registered shared-code threshold (0.5), though well above random
  (0.014); with L12 it is 0.08. The part of the final-token edit along either position-word direction
  moves the answer by about 1%, far below the 50% threshold. The reverse is also nil. The result falls
  in neither pre-registered branch exactly: the shared-code reading is rejected, but the directions are
  not orthogonal.
- So the swapped-site result (89/120 flips when the whole donor position-word state is written into
  the receiver final token) is not explained by a shared linear side direction. A likely reading is
  that the final-token computation at L21 re-reads "which side" from the overwritten state through
  later attention, rather than through the u_F21 direction; this was not tested here.
- A single fixed vector along u_F21, the same for every image, flips 105/120 test answers (73% of the
  raw effect). On this test set, most of the selection signal acts as a donor-independent steering
  direction.
- The PCA-1 edit passes the same-query control that the full swap failed: projected on u_F21, the
  same-query edit shifts M_sel by 0.06 [-0.03, 0.09] (CI includes zero), against 1.85 [1.25, 3.00]
  for the full swap. At L21, the content leakage lies outside the selection direction (L19-20 were not
  retested).

## Interpretation
1. The results are consistent with low text diversity being the main cause of the dead latents in the
   first SAEs: 3x task data and a stronger AuxK with resampling did not lower the dead fraction, while
   mixing in generic text removed dead latents on the training mix (about half still never fire on
   question tokens).
2. With live latents, the best SAE latent aligns with the selection direction (|cos| 0.52-0.66, and it
   is the top-ranked latent in two seeds), but SAE top-k still needs 16-64 latents for 80% of the
   effect. "A low-rank linear direction isolates the selection component" remains the supported
   claim; "single SAE latents isolate it" is still not supported.
3. The final-token selection code at L21 is its own direction, mostly distinct from the position-word
   side code (cos 0.23, below the shared-code threshold), and on the test set a constant push along it
   steers the answer regardless of the image.
4. Restricting the final-token intervention to u_F21 makes it pass the strict same-query control.

## Caveats
- Arm C reconstructs task tokens worse than arm A (FVU 0.0083 vs 0.0038) and generic text poorly
  (0.35); a larger, longer-trained mixed SAE might do better.
- The direction comparison uses PCA directions fit on the same contrast; the SAE comparison remains
  unfair to SAEs by construction (see the earlier note).
- The position@L12 decomposition with new SAEs was skipped (budget); the L12 edit is mostly token
  identity.
- One model, synthetic two-object scenes, six shapes.

## Next steps
1. Test the "re-read through attention" explanation of the swapped-site flip: write the donor
   position-word state into the receiver final token at L21 while freezing attention from later
   layers to the position word, or patch only the components orthogonal to u_F21.
2. Train a wider mixed-text SAE (e.g. 16k latents, more steps) to see whether a single latent can
   reach |cos| > 0.9 with u_F21.
3. Check whether the constant u_F21 steering vector transfers to new templates and scenes.
