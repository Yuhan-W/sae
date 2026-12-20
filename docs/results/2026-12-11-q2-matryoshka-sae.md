# Q2 phase 2c: do Matryoshka SAEs carry the text-site ink edit in fewer latents?

2026-12-11. The [phase 2c design](../experiments/2026-12-08-q2-matryoshka-sae.md) fixed the decision rules before training. The [phase 2b TopK runs](2026-12-08-q2-sae-retrain.md) supply the control. Phase 2b recorded Qwen2-VL-7B-Instruct, revision `eed13092ef92e448dd6875b2a00151bd3f7db0ac`, bf16, one A100 per job on NYU Burst. Phase 2c reused the same collection and job scripts. Its summaries do not record the model revision or hardware, so these, the code state and the job chronology below are author-reported. Phase 2c ran from branch `q2-stroop`, base `170194c`, with then-uncommitted prefix-loss changes in `experiments/sae_analysis/train.py` and `MATRYOSHKA` support in `experiments/stroop/sae_train.sbatch`.

## Question

Can a nested reconstruction objective concentrate the ink edit in fewer text-site SAE latents while preserving reconstruction and behavioral fidelity? The primary test is at c24. Four dev-ranked latents must recover at least 0.80 of the raw neutral ink-margin shift, without rescaling, for every seed on both test splits.

## Outcome

1. **Matryoshka training restores k = 4 compactness at c24**. The six medians range from 0.9593 to 1.0201. Phase 2b needed k = 16 on both splits. The transfer covered 108/108 groups and the conflict follow-up covered 54/54, with 0 rows excluded in either run.
2. **The pass comes with the design's caveat: “compact, but at a reconstruction cost”.** Task-validation fraction of variance unexplained (FVU) fails the +25% guard rail for all six checkpoints. At c21 it is 0.0163–0.0169 against the 0.0091 reference, and at c24 it is 0.0202–0.0204 against 0.0115. The excess is 76–86%, computed as 100 times (seed FVU / fixed site reference − 1) before rounding. Degraded reconstruction could contribute to the compactness result. Both other guard rails pass. Training dead fraction is 0% throughout (bar <10%), and full decoded write fidelity is 0.906–1.044 across all 36 neutral cells (required [0.90, 1.10]), or 0.951–1.024 with templates pooled. Validation dead fraction roughly doubled, from 30–33% to 60–63%. It was a descriptive measure.
3. **At c21, k = 4 carries on only one split in each phase.** Phase 2c passes on test_font (0.804–0.904) and misses on test_iid (seed 1, 0.780). Phase 2b passed on test_iid alone. The threshold-adjacent estimates have wide intervals. The secondary verdict **“PCA more compact”** holds at both sites on both splits. At k = 1 the SAE recovers 0.46–0.59 at c24 and 0.38–0.45 at c21, against 0.97–0.99 and 0.98–1.01 for PCA.
4. **The top four latents capture more dev edit energy, with the clearest concentration in the first prefix at c24.** Across templates and seeds, the top-four energy range rose to 0.798–0.883 at c24 (phase 2b 0.705–0.786) and 0.818–0.861 at c21 (0.740–0.827). The first prefix accounts for 0.63 of c24 top-four ranking entries and 0.04 at c21.
5. **The c24 unscaled k = 4 write carries on every conflict follow-up pair type.** Phase 2b passed on none. Site c readout flags fell from 31/48 to 19/48. The absorption screen still flagged a majority of eligible latents in every site c template-seed cell. The flagged-share range shifted from 63–86% to 54–81%, but some matched cells rose.

**Interpretation.** Under the nested objective, most c24 edit-relevant ranking entries fell in the first prefix. Writing the four latents ranked highest for each ordered ink pair and template recovered 0.9593–1.0201 of the raw neutral ink effect across the six seed-split estimates. This does not identify one fixed set of four latents shared across edits. Worse reconstruction and the larger validation dead fraction leave open how much of that concentration came from reduced reconstruction pressure on later latents. A single dev-fit PCA direction still outperforms the best-ranked SAE latent. At c21, k = 16 remained the smallest tested unscaled budget carrying on both splits. At k = 4 the passing split switched from test_iid to test_font, with seedwise changes in both directions, and these split verdicts hinge on estimates near the threshold. The absorption screen is calibrated for interactions within a dictionary. The shifted flagged-share range does not establish that Matryoshka training reduced absorption.

## Runs

Only c21 and c24 were retrained. Both used prefixes {128, 384, 896, 1920, 4096} with the phase 2b recipe: width 4096, per-token k = 32, 6000 steps, 300 warmup steps, decay over the final 30%, source balancing and auxiliary coefficient 0.25. Collection (`sae_collect_v4`), C4 inputs, seeds and evaluation groups were shared with phase 2b. Evaluation used 132 dev groups and 54 groups per test split, dataset seed 20261202.

| Step | Slurm jobs (training in seed order 0 / 1 / 2) | Burst output under `runs/q2_stroop/` |
|---|---|---|
| Train c21 | 67078 / 67082 / 67086 | `sae_v5_mat/c21_s<seed>/` |
| Train c24 | 67090 / 67095 / 67098 | `sae_v5_mat/c24_s<seed>/` |
| Training summary | 72449 | `sae_v5_mat/` |
| Text-site splice | 72450 | `sae_v5_mat/splice/` |
| Capture, prepare and readout | gate 72451, job 72497 | `sae_codes_v5_mat/` |
| Text-site transfer | gate 72500, job 72568 | `sae_transfer_v5_mat/` |
| c24 test_iid conflict follow-up | 72571 | `sae_transfer_conflict_v5_mat/` |

By the author's record of the Slurm queue, training was submitted December 8. Three jobs finished December 9 and three on December 10 after about a day pending on priority. The resubmitted evaluation chain finished December 11. The job identifiers above are from the same record. The transfer and follow-up included 2448 and 324 rows, respectively. Local, untracked evidence includes the [phase 2c summaries](../../runs/q2_stroop_p2c_dl/), [phase 2b summaries](../../runs/q2_stroop_p2b_dl/main/), [reviewed comparison output](../../.agent_work/junqi/q2v5_note/compare_out.txt) and [source-key trace](../../.agent_work/junqi/q2v5_note/compare_out_trace.txt).

## Results

### Primary test at c24

Each entry is the unscaled SAE k = 4 fraction of the raw neutral ink effect, pooling templates. Brackets give cellwise 95% intervals from 1000 group-bootstrap draws (seed 20261202). The rule uses the point estimates.

| Split | Seed | Phase 2c median [95% interval] | Phase 2b median [95% interval] |
|---|---:|---|---|
| test_iid | 0 | 1.0060 [0.9569, 1.0418] | 0.8232 [0.7630, 0.8491] |
| test_iid | 1 | 1.0201 [0.9630, 1.0483] | 0.7899 [0.7162, 0.8235] |
| test_iid | 2 | 0.9961 [0.9700, 1.0248] | 0.7479 [0.6671, 0.7872] |
| test_font | 0 | 0.9600 [0.9128, 1.0018] | 0.7640 [0.7147, 0.8229] |
| test_font | 1 | 0.9593 [0.8709, 1.0205] | 0.7794 [0.7355, 0.8203] |
| test_font | 2 | 0.9914 [0.9328, 1.0397] | 0.7018 [0.6353, 0.8265] |

### Reconstruction and splice

Ranges span seeds. Parentheses give phase 2b measurements. Training dead fraction uses all training sources.

| Site | Task-validation FVU | Training dead | Task-validation dead | C4-validation FVU |
|---|---|---|---|---|
| c21 | 0.0163–0.0169 (0.0090–0.0091) | 0% (0%) | 61.5–62.7% (30.0–30.7%) | 0.3754–0.3773 (0.3558–0.3568) |
| c24 | 0.0202–0.0204 (0.0114–0.0115) | 0% (0%) | 60.4–60.9% (31.2–32.7%) | 0.3904–0.3922 (0.3724–0.3734) |

For the record, the text-site splice is again uninformative. The mean-minus-replay loss gap was 0.0025 nats at c21 and 0.0665 at c24, both below the 0.1-nat bar. The summary's acceptance fields reflect this small gap at the text sites and missing splice measurements at a6/a12. They supply no phase 2c compactness verdict.

### Behavioral fidelity and geometry of the decoded edit

Fidelity divides the group-median ink-margin shift under the full decoded write by the corresponding raw shift. Entries below are seed ranges with templates pooled, phase 2b in parentheses. The guard rail also includes each template separately.

| Split | Site | Raw neutral (nats) | Neutral | Conflict (pooled) | Letters |
|---|---|---:|---|---|---|
| test_iid | c21 | 2.482 | 0.970–0.999 (0.974–0.991) | 0.989–1.019 (0.978–1.007) | 0.967–0.986 (0.956–0.986) |
| test_iid | c24 | 9.144 | 1.006–1.014 (1.008–1.012) | 0.998–1.000 (1.002–1.008) | 1.000–1.003 (1.001–1.007) |
| test_font | c21 | 2.362 | 0.951–0.969 (0.962–0.964) | 0.996–1.045 (0.992–1.015) | 0.967–1.013 (0.961–0.982) |
| test_font | c24 | 8.615 | 1.017–1.024 (1.004–1.011) | 0.979–0.991 (0.999–1.002) | 0.995–1.010 (1.000–1.003) |

Decoded edits had larger squared-norm error relative to the raw edit at both sites. Across splits and seeds, group medians were 0.252–0.273 at c21 (phase 2b 0.172–0.181) and 0.101–0.105 at c24 (0.066–0.069). Word-question effects can differ even where the raw effect is small. On c21 test_font incongruent-to-congruent pairs the raw shift was −0.005 nats [−0.056, 0.080], and decoded shifts ranged from +0.043 to +0.101 nats.

### Budget on neutral ink pairs

Entries are fractions of the raw effect with templates pooled, phase 2b in parentheses. SAE ranges span seeds. NM rescales the restricted write to the raw edit norm. The PCA and random baselines use the same bases and pairs in both phases.

| Split | Site | SAE k = 1 | SAE k = 4 | SAE k = 16 | SAE k = 64 | SAE k = 4 NM | PCA k = 1 / 4 (both phases) | Random k = 64 NM (both phases) |
|---|---|---|---|---|---|---|---|---|
| test_iid | c21 | 0.378–0.421 (0.354–0.396) | 0.780–0.924 (0.804–0.855) | 0.975–1.025 (0.956–0.986) | 0.974–0.991 (0.976–0.987) | 1.080–1.227 (1.057–1.175) | 1.015 / 1.008 | 0.108 |
| test_iid | c24 | 0.516–0.591 (0.204–0.215) | 0.996–1.020 (0.748–0.823) | 1.003–1.010 (0.987–0.994) | 1.006–1.015 (1.008–1.014) | 1.085–1.107 (0.960–0.993) | 0.970 / 0.975 | 0.122 |
| test_font | c21 | 0.398–0.452 (0.363–0.407) | 0.804–0.904 (0.764–0.900) | 0.911–0.973 (0.943–0.958) | 0.953–0.960 (0.960–0.968) | 1.046–1.155 (1.017–1.145) | 0.979 / 0.966 | 0.113 |
| test_font | c24 | 0.459–0.566 (0.216–0.239) | 0.959–0.991 (0.702–0.779) | 1.011–1.022 (0.982–0.996) | 1.017–1.025 (1.006–1.010) | 1.044–1.111 (0.938–0.981) | 0.988 / 0.984 | 0.119 |

At c21, seed 1 sets the k = 4 verdict on both phase 2c splits: 0.780 [0.727, 0.972] on test_iid and 0.804 [0.666, 1.006] on test_font. In phase 2b the lowest seed on each split was seed 0, with 0.804 [0.756, 0.870] and 0.764 [0.750, 0.942], respectively. Both phases carry on both splits at k = 16 and at norm-matched k = 4.

### Dev edit energy and first-prefix membership

Top-four energy is the share of squared SAE activation change on dev edits in the four highest-ranked latents. For each template and seed we average over ordered ink pairs, then range over templates and seeds (aggregation A). PCA energy is the share of squared **raw residual** edit energy in its first direction.

| Site | SAE top-four energy | Phase 2b top-four energy | PCA k = 1 energy (both phases) | Top-four entries with index <128 | Pooled share |
|---|---|---|---|---|---:|
| c21 | 0.818–0.861 | 0.740–0.827 | 0.860–0.898 | 0.00–0.08 | 0.04 |
| c24 | 0.798–0.883 | 0.705–0.786 | 0.961–0.966 | 0.58–0.72 | 0.63 |

Prefix shares count ranking entries, allowing a latent to recur across pairs. Each template-seed cell contributes 30 ordered pairs × 4 entries. Pooling counts all entries at the site. The dictionary share 128/4096 ≈ 0.031 is a size reference only. No null model for the ranking was specified.

### Stroop readout and absorption

A readout flag means the cellwise 95% interval for SAE-minus-raw change in within-group ink contrast excludes zero. Of 48 site c cells, 19 were flagged (6 with SAE above raw), against 31 (24 above raw) in phase 2b. Cells share groups across templates and seeds. On the dev absorption screen, the flagged share ranges from 54–81% of eligible site c latents across templates, sites and seeds (phase 2b 63–86%). Eligibility depends on the dictionary. Site a readout entries come from the phase 2b checkpoints.

### Conflict follow-up at c24 on test_iid

Fractions use the raw effect for each pair type. Triples are in seed order 0 / 1 / 2. The three conflict subtypes share the same groups.

| Pair type | Groups | Raw effect (nats) | PCA k = 1 [95% interval] | PCA k = 4 | SAE k = 4 | SAE k = 4 NM | Phase 2b SAE k = 4 | Full decoded |
|---|---:|---:|---|---:|---|---|---|---|
| Neutral | 12 | 9.14 | 0.970 [0.945, 1.002] | 0.975 | 1.01 / 1.02 / 1.00 | 1.10 / 1.08 / 1.11 | 0.82 / 0.79 / 0.75 | 1.006–1.014 |
| Letters | 6 | 9.58 | 0.957 [0.924, 0.984] | 0.966 | 0.98 / 0.97 / 0.99 | 1.05 / 1.03 / 1.07 | 0.79 / 0.74 / 0.68 | 1.000–1.003 |
| Conflict (pooled) | 36 | 7.26 | 0.887 [0.836, 0.922] | 0.902 | 0.92 / 0.94 / 0.95 | 1.06 / 1.05 / 1.08 | 0.69 / 0.67 / 0.60 | 0.998–1.000 |
| Congruent → incongruent | 36 | 8.06 | 0.877 [0.817, 0.909] | 0.876 | 0.94 / 0.97 / 0.93 | 1.07 / 1.09 / 1.05 | 0.68 / 0.65 / 0.62 | 0.982–0.989 |
| Incongruent → congruent | 36 | 5.77 | 0.754 [0.718, 0.849] | 0.788 | 0.85 / 0.84 / 0.88 | 0.98 / 0.97 / 1.01 | 0.64 / 0.57 / 0.51 | 0.979–0.995 |
| Incongruent → incongruent | 36 | 8.28 | 0.932 [0.890, 0.973] | 0.934 | 0.98 / 1.02 / 1.01 | 1.09 / 1.11 / 1.13 | 0.73 / 0.70 / 0.64 | 1.000–1.021 |

Dividing the unscaled SAE k = 4 pooled-conflict fraction by the neutral fraction before rounding gives 0.919 / 0.923 / 0.959 by seed (phase 2b 0.835 / 0.852 / 0.808). No interval was computed for these ratios.

## Deviations from the design

- The design specified three departures from the published Matryoshka recipe. Training used per-token TopK in place of BatchTopK, averaged the five prefix reconstruction losses, and used width 4096 in place of 65536. With the auxiliary coefficient fixed, averaging gives the auxiliary loss about five times its weight relative to reconstruction under a summed loss.
- The comparison emits two energy aggregations. We use aggregation A in both phases to match the design's quoted ranges. Aggregation B averages the templates within each seed before taking the seed range.
- By the author's record, summary job 67102 never started during a roughly ten-hour cloud-node requeue loop. With user approval it and dependents 67103/67104 were cancelled. The replacement chain used the same evaluation commands, omitting the finished training submissions and the summary's dependency on them.
- As designed, a6/a12 linked to the unchanged phase 2b checkpoints. The readout includes them. Transfer ran with `LAYERS_A=none`, so there are no phase 2c site a transfer rows. Only c21/c24 were spliced.

## Limitations

- The c21 split reversals are point-estimate decisions near 0.80. Intervals describe individual cells. There is no interval on a between-phase difference in budget fractions, readout counts or absorption rates.
- The phase 2-to-2b FVU comparison used different validation splits. Here the FVU values pair by layer and training seed, and both training summaries record `sae_collect_v4` and `text_val_every = 10`. That is the same split recipe; held-out row identity was not checked against a manifest. The higher FVU under that recipe limits attribution of the c24 pass to prefix learning alone. The guard-rail failure follows from the fixed site references regardless.
- This tests one variant. A null at another site does not rule out BatchTopK or wider Matryoshka SAEs, and the c24 pass does not establish a need for either. Dev-fit PCA learns directions from edits, whereas SAE selection ranks existing latents without using their index.
- The stimulus set, small cohorts and glyph-size-by-ink confound are shared with phases 2 and 2b. Dev neutral groups serve both ranking and splice evaluation. The ink-question conflict follow-up completed all 54 planned groups (12 neutral, 6 letters, 36 conflict) with zero excluded rows, at c24 on test_iid only.
