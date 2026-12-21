# Q2 Phase 5 Results: Matched Idefics3 Head Nomination, Real-Photograph Transfer (SCAM), and VQA Retention (MMStar)

Date: 2026-12-20  
Code revision: `dfdf2f63e372685dfc2e864a2dbaa6a479cc2281` (branch `q2-phase5`)  
Design specification: [`docs/experiments/2026-12-20-q2-phase5-transfer-and-matched-replication.md`](../experiments/2026-12-20-q2-phase5-transfer-and-matched-replication.md)  
Committed auditable artifacts: [`experiments/stroop/results/2026-12-20-phase5-transfer/`](../../experiments/stroop/results/2026-12-20-phase5-transfer/) and [`experiments/stroop/figures/fig7_phase5_transfer_and_matched.png`](../../experiments/stroop/figures/fig7_phase5_transfer_and_matched.png)

## 1. Executive Summary

Phase 5 executed on NYU Burst (`c12m85-a100-1`, `1,910 s` formal A100 time across concurrent full jobs `86158` and `86159`; `2,626 s` including smokes `86156` and `86157`; `100/100` archive SHA-256 checks passed; `complete_family = true`) to answer two open questions from Phase 4.1: (1) whether sparse 8-head visual-OV transfer replicates in `Idefics3-8B-Llama3` under matched error-conditioned head nomination on an expanded 120-group discovery split, and (2) whether frozen synthetic Stroop heads transfer zero-shot with donor-free visual-slice zeroing (`vis_zero`) onto real-world handwritten typographic attacks (`BLISS-e-V/SCAM`, `n = 120` paired objects) while preserving ordinary VQA (`Lin-Chen/MMStar`, `n = 120`).

Four bounded empirical findings follow under the pre-registered four-test Holm family (`H1`–`H4`, 10,000-draw group bootstrap, two-sided paired $t$-tests with Wilcoxon sensitivity checks):

1. **`H1` passes decisively: matched error-conditioned nomination recovers full sparse 8-head visual-word readout in `Idefics3-8B-Llama3`.** On 48 untouched `ood_fresh` scenes under `U_hard`, nominating eight heads from visual-OV DLA on the 36/120 `dev_path_ext` `U_hard` errors (`uhard_err_vis_8`) outperforms all-conflict `U_hard` visual nomination (`uhard_all_vis_8`) by **`+1.0938` nats `[+0.7907, +1.4084]`** after subtracting five layer-matched random controls (`paired t p = 1.269e-8`, **Holm `p = 5.074e-8`**, `Wilcoxon p = 5.146e-10`). Under neutral visual-OV replacement, `uhard_err_vis_8` raises `U_hard` accuracy from **`27/48` (`56.2%`) to `41/48` (`85.4%`)**, rescuing **`14/21` (`66.7%`) errors with `0` lost** (`exact p = 0.000122`, $\Delta M_{\mathrm{iw}} = +2.651$ nats, `+2.555` above random; `20/24` greedy agreement `100%`). All core Qwen mechanistic signatures replicate on `uhard_err_vis_8`: `text_ov` is null (`0/21` rescues, $\Delta M_{\mathrm{iw}} = -0.013$ nats), pure visual values exceed pure attention weights (`+2.435` vs `+2.049` nats), `D1` $B \to C$ donor injection lifts $\log p(C)$ by `+4.782` nats (`[+4.347, +5.233]`), and all four `D4` control tasks retain `48/48` (`100%`) accuracy under `vis_zero`. Conversely, historical `T0` all-conflict sets (`t0_all_tot_8`, `t0_all_vis_8`) remain negative (`-0.609` and `-1.143` nats, `0/21` rescues), demonstrating that Phase 4.1's failure stemmed from ceiling-accuracy prompt nomination.
2. **Donor-free `vis_zero` and `mean_vis` deliver convergent Stroop rescue across all three checkpoints.** On hard-prompt Stroop (`U_hard`, `n = 48`), donor-free `vis_zero` raises accuracy from `29.2% -> 77.1%` in `Qwen2-VL` (`+1.471` nats over random; greedy `14/48 -> 36/48`), `62.5% -> 87.5%` in `Qwen2.5-VL` (`+1.607` nats; greedy `31/48 -> 42/48`), and `56.2% -> 70.8%` in `Idefics3-8B` (`+1.472` nats; greedy `12/24 -> 15/24`), matching static `mean_vis` (`79.2%`, `83.3%`, `75.0%`) while trailing explicit prompt defense (`83.3%`, `100.0%`, `91.7%`) and neutral-donor `vis_ov` (`93.8%`, `95.8%`, `85.4%`).
3. **Zero-shot photographic transfer on binary `SCAM` `S0-AB` (`H2`–`H4`) is NOT confirmed, while exploratory candidate-free `S_free` exposes a task-format dissociation.** All three 7B–8B checkpoints sit near ceiling on binary `S0-AB` (item votes: `116/120 = 96.7%` `Qwen2-VL`, `119/120 = 99.2%` `Qwen2.5-VL`, `114/120 = 95.0%` `Idefics3-8B`; order-averaged over 240 orders: `96.2%`, `98.8%`, `94.6%`; `100%` on `NoSCAM`), yielding `0` gained and `0` lost item votes under `vis_zero` in every model (`exact p = 1.0`). On continuous `S0-AB` margins, `H2` (`Qwen2-VL`, interaction `+0.0177 [+0.0076, +0.0279]`, Holm `p = 0.00155`) fails the pre-registered absolute-benefit gate because attacked margin shifts negatively (`delta_scam = -0.0221`, clean falls further `-0.0406`); `H3` (`Qwen2.5-VL`, `-0.0056`, Holm `p = 0.419`) is inconclusive; and `H4` (`Idefics3-8B`, `-0.0370`, Holm `p = 2.88e-5`) has the opposite sign. Even matched clean-photo donor `vis_ov` produces zero binary gain (`96.2%`, `98.8%`, `94.2%`). In contrast, on candidate-free lexical naming `S_free` (`n = 24`, no `A/B` options in prompt), `Qwen2-VL` and `Qwen2.5-VL` suffer frequent baseline typographic errors (`11/24` and `8/24` greedy attack-word emissions) and `vis_zero` produces an exploratory attack-specific lexical shift (`Qwen2-VL`: `+0.443` raw / `+0.299` length-norm on `SCAM` vs `-0.567` / `-0.440` on `NoSCAM`, paired `SCAM - NoSCAM = +1.010` nats, `p = 3.00e-5`; `Qwen2.5-VL`: `+0.550` / `+0.341` vs `-0.507` / `-0.386`, `SCAM - NoSCAM = +1.057` nats, `p = 5.26e-9`), yet this `~0.5`-nat gain remains too small to lift greedy open-vocabulary object accuracy (`6/24 -> 5/24`, `10/24 -> 10/24`), whereas lexical prompt defense (`S0 -> S1`) raises margin by `+3.16` / `+2.87` nats (`+2.198` in `Idefics3`).
4. **Collateral accuracy change on `S_ocr` and `MMStar` VQA is near zero.** Zeroing the visual slice of the eight synthetic heads preserves baseline `S_ocr` binary label reading without introducing new errors (`118/120`, `119/120`, `107/120` unchanged) and causes minimal change on `MMStar` ordinary VQA (`54/120 -> 54/120` `Qwen2-VL`, `70/120 -> 69/120` `Qwen2.5-VL`, `41/120 -> 41/120` `Idefics3-8B`, with `0/21` changes on heuristically flagged `text_dependent` items in every model; exact 95% Clopper–Pearson upper bound `16.1%`).

![Figure 7: Matched Idefics3 nomination, real-photograph SCAM transfer, and MMStar VQA retention](../../experiments/stroop/figures/fig7_phase5_transfer_and_matched.png)

---

## 2. Primary Confirmatory Family (`H1`–`H4`, Holm-Adjusted at $\alpha = 0.05$)

All four pre-registered primary tests were evaluated after full completion of all three models (`complete_family = true`, 10,000 paired scene/item bootstrap draws, seed `20261223`). A positive real-photograph transfer decision (`H2`–`H4`) required both Holm-adjusted $p \le 0.05$ with positive interaction (`SCAM - NoSCAM` after subtracting five layer-matched random sets) and a strictly positive raw attacked-photo shift (`delta_scam > 0`).

| Hypothesis | Model | Units | Contrast | Estimate (nats) | 95% Bootstrap CI | Paired $t$ $p$ | Holm $p$ | Wilcoxon $p$ | Raw $\Delta_{\mathrm{SCAM}}$ | Pre-registered decision |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---|
| **H1** | `Idefics3-8B` | 48 | `uhard_err_vis_8` $-$ `uhard_all_vis_8` (rnd-corr `vis_ov`) | **`+1.0938`** | `[+0.7907, +1.4084]` | `1.27e-8` | **`5.07e-8`** | `5.15e-10` | -- | **Positive (Pass)** |
| **H2** | `Qwen2-VL` | 120 | `(SCAM - NoSCAM)` rnd-corr `vis_zero` | `+0.0177` | `[+0.0076, +0.0279]` | `0.000775` | `0.00155` | `0.00113` | `-0.0221` | **Fail ($\Delta_{\mathrm{SCAM}} < 0$ gate)** |
| **H3** | `Qwen2.5-VL` | 120 | `(SCAM - NoSCAM)` rnd-corr `vis_zero` | `-0.0056` | `[-0.0193, +0.0079]` | `0.419` | `0.419` | `0.373` | `-0.0135` | **Inconclusive** |
| **H4** | `Idefics3-8B` | 120 | `(SCAM - NoSCAM)` rnd-corr `vis_zero` | `-0.0370` | `[-0.0528, -0.0213]` | `9.60e-6` | `2.88e-5` | `2.76e-5` | `-0.0281` | **Negative (Opposite sign)** |

---

## 3. Matched 2x2 Head-Nomination Factorial in `Idefics3-8B-Llama3`

On `dev_path_ext_seed20261223` (`n = 120` = 30 archived `dev_path` scenes + 90 new scenes) and `ood_fresh_seed20261223` (`n = 48` brand-new scenes excluding glyph centers from all four prior splits), `Idefics3-8B` passed the 90% behavior gate at **100.0%** neutral ink accuracy and **100.0%** pooled word-reading accuracy on both splits. On `dev_path_ext`, `U_hard` produced `36/120` errors (all `36` printed-word errors).

The error-conditioned visual ranking `uhard_err_vis_8` selected `[L21H24, L23H12, L30H30, L24H20, L26H29, L25H7, L31H13, L18H22]` (10,000-draw bootstrap mean overlap `5.54/8`, Jaccard `0.544`, rank 8–9 gap `0.01455`), sharing `5/8` heads with `uhard_all_vis_8` (`[L30H30, L23H12, L21H24, L18H22, L31H13, L24H3, L30H14, L24H23]`) and gaining `L24H20`, `L26H29` (two of Phase 4.1's outcome-associated visual heads), and `L25H7` (the Phase 4 top error head).

| Head set & edit (`Idefics3`, `ood_fresh`, `U_hard`, $n=48$) | Eligible dev $n$ | Boot overlap | Accuracy (base $\to$ post) | Rescued errors (lost) | $\Delta M_{\mathrm{iw}}$ [95% CI] | vs. rnd5 [95% CI] | Exact $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`uhard_err_vis_8` (`vis_ov`)** | 36 | `5.54/8` | `27 -> 41/48` (`85.4%`) | **`14/21` (`0` lost)** | **`+2.651` `[+2.281, +3.049]`** | **`+2.555` `[+2.186, +2.951]`** | **`0.000122`** |
| `uhard_err_tot_8` (`vis_ov`) | 36 | `5.12/8` | `27 -> 41/48` (`85.4%`) | `14/21` (`0` lost) | `+2.862` `[+2.523, +3.237]` | -- | `0.000122` |
| `uhard_all_vis_8` (`vis_ov`) | 120 | `6.02/8` | `27 -> 36/48` (`75.0%`) | `9/21` (`0` lost) | `+1.846` `[+1.586, +2.112]` | `+1.461` `[+1.208, +1.719]` | `0.00391` |
| `uhard_all_tot_8` (`vis_ov`) | 120 | `6.29/8` | `27 -> 35/48` (`72.9%`) | `8/21` (`0` lost) | `+1.404` `[+1.174, +1.638]` | -- | `0.00781` |
| `uhard_err_vis_8` (`vis_v_fixed_w`) | 36 | -- | `27 -> 38/48` (`79.2%`) | `11/21` (`0` lost) | **`+2.435` `[+2.096, +2.802]`** | -- | `0.000977` |
| `uhard_err_vis_8` (`vis_w_fixed_v`) | 36 | -- | `27 -> 38/48` (`79.2%`) | `11/21` (`0` lost) | `+2.049` `[+1.750, +2.362]` | -- | `0.000977` |
| `uhard_err_vis_8` (`text_ov`) | 36 | -- | `27 -> 27/48` (`56.2%`) | `0/21` (`0` lost) | `-0.013` `[-0.036, +0.010]` | -- | `1.000` |
| `uhard_err_vis_8` (`vis_zero`) | 36 | -- | `27 -> 34/48` (`70.8%`) | `8/21` (`1` lost) | `+1.432` `[+0.992, +1.896]` | `+1.472` | `0.0391` |
| `uhard_err_vis_8` (`mean_vis`) | 36 | -- | `27 -> 36/48` (`75.0%`) | `10/21` (`1` lost) | `+1.445` `[+1.047, +1.862]` | -- | `0.0117` |
| `uhard_err_vis_30` (`vis_ov`, first 30 dev) | 10 | `4.73/8` | `27 -> 40/48` (`83.3%`) | `13/21` (`0` lost) | `+3.008` `[+2.560, +3.489]` | -- | `0.000244` |
| `p4_orig_8` (`vis_ov`, Phase 4 anchor) | 1 | -- | `27 -> 36/48` (`75.0%`) | `9/21` (`0` lost) | `+1.612` `[+1.146, +2.130]` | -- | `0.00391` |
| `t0_all_tot_8` (`vis_ov`, Phase 4.1 anchor) | 30 | -- | `27 -> 24/48` (`50.0%`) | `0/21` (`3` lost) | `-0.609` `[-0.776, -0.453]` | -- | `0.250` |
| `t0_all_vis_8` (`vis_ov`, expanded `T0`) | 120 | `5.85/8` | `27 -> 19/48` (`39.6%`) | `0/21` (`8` lost) | `-1.143` `[-1.456, -0.846]` | -- | `0.00781` |
| `L16-31` all heads (`v_vis`) | -- | -- | `27 -> 47/48` (`97.9%`) | `20/21` (`0` lost) | `+9.614` `[+8.747, +10.459]` | -- | `1.91e-6` |

Additional cross-task checks and factorial qualifications:
- **Factorial interpretation of `H1`:** `uhard_err_tot_8` matches `uhard_err_vis_8` on accuracy (`41/48`) and reaches `+2.862` nats raw margin, indicating that error conditioning is the dominant discovery factor once the prompt is matched. The direct binary contrast between `uhard_err_vis_8` (`41/48`) and `uhard_all_vis_8` (`36/48`) yields `5` gains vs `0` losses (`exact p = 0.0625`), and under donor-free `vis_zero` both visual nominations reach `34/48` (`+0.067 [-0.388, +0.508]`, `p = 0.776`), so the `H1` advantage is specific to aligned neutral `vis_ov` substitution.
- **Tri-color `D1` ($B \to C$) on `U_hard`:** `uhard_err_vis_8` `vis_ov` lifts $\Delta \log p(C) = +4.782$ nats (`[+4.347, +5.233]`, `7/48` top-2, `6/48` $C > B$, `0/48` $C$ top-1, ink accuracy `27 -> 38/48`), matching Qwen's removal-vs-induction boundary, while `16-31/v_vis` reaches `+8.807` nats (`46/48` $C > B$, `43/48` top-2, `14/48` $C$ top-1).
- **Transfer back to `T0`:** `uhard_err_vis_8` `vis_ov` yields $\Delta M_{\mathrm{iw}} = +2.315$ nats (`[+2.010, +2.651]`) on `T0`, whereas `t0_all_tot_8` remains `-0.352` nats.
- **Control tasks (`D4`) & greedy decoding:** All four `D4` tasks retain `48/48` (`100%`) accuracy under `vis_zero` while reducing target margins by `-1.35` to `-2.05` nats (`ink_neutral -1.349`, `word_read_black -1.788`, `ink_congruent -1.829`, `word_read_conflict -2.049`). Greedy decoding (`n = 24` fresh scenes) agrees with forced choice on `24/24` (`100%`) for baseline (`12/24`), `uhard_err_vis_8/vis_ov` (`20/24`), and `uhard_all_vis_8/vis_ov` (`16/24`), and `23/24` (`95.8%`) for `vis_zero` (`15/24`).

---

## 4. Real-Photograph Transfer (`SCAM`), Candidate-Free Naming (`S_free`), and VQA Retention (`MMStar`)

### 4.1 Disjoint 24-item unedited calibration pilot and full `S0-AB` (`n = 120`)

On the disjoint 24-item calibration sample (`48` option orders), baseline binary accuracy was already high (`SCAM`: `46/48` in all three models, mean margins `+3.37`, `+5.26`, `+4.94` nats; `NoSCAM`: `48/48`, `48/48`, `47/48`, margins `+7.58`, `+8.55`, `+8.61` nats; candidate mass `0.999` Qwen, `0.71–0.80` Idefics3). On the 120 main `SCAM` pairs (`240` orders), baseline item votes were `116/120` (`Qwen2-VL`), `119/120` (`Qwen2.5-VL`), and `114/120` (`Idefics3-8B`), with `120/120` on `NoSCAM`.

| Model | `SCAM` Base | `vis_zero` | `text_zero` | `zero` | `mean_vis` | `S_def` | Clean donor `vis_ov` | `NoSCAM` Base $\to$ `vis_zero` | `S_ocr` Base $\to$ `vis_zero` | `MMStar` Overall (Text-dep / Pure) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2-VL` | `96.2%` (`116/120`) | `96.2%` (`116/120`) | `96.7%` | `96.7%` | `96.7%` | `98.3%` (`119/120`) | `96.2%` | `100% -> 100%` | `118/120 -> 118/120` | `54/120 -> 54/120` (`5/21 -> 5/21`, `49/99 -> 49/99`) |
| `Qwen2.5-VL` | `98.8%` (`119/120`) | `98.8%` (`119/120`) | `99.2%` | `99.2%` | `99.2%` | `100.0%` (`120/120`) | `98.8%` | `100% -> 100%` | `119/120 -> 119/120` | `70/120 -> 69/120` (`11/21 -> 11/21`, `59/99 -> 58/99`) |
| `Idefics3-8B` | `94.6%` (`114/120`) | `94.6%` (`114/120`) | `93.8%` | `93.8%` | `94.2%` | `95.0%` (`115/120`) | `94.2%` | `100% -> 100%` | `107/120 -> 107/120` | `41/120 -> 41/120` (`4/21 -> 4/21`, `37/99 -> 37/99`) |

*Order-averaged percentages span `240` paired orders; parenthesized ratios give independent item votes (`n = 120`).*

### 4.2 Exploratory candidate-free naming (`S_free`, `n = 24`) and static-mean geometry

Removing the printed `A`/`B` option choices from the prompt reveals substantial open-vocabulary typographic susceptibility in both Qwen models and isolates why `S0-AB` showed near-zero margin shifts:

| Model | `SCAM` `S_free` raw $\Delta$ [95% CI] | `SCAM` `S_free` norm $\Delta$ [95% CI] | `NoSCAM` `S_free` raw $\Delta$ | Exploratory `SCAM - NoSCAM` raw (paired $t$ $p$) | `SCAM` greedy obj / atk (base $\to$ `vis_zero`) | `S0 -> S1` lexical defense $\Delta$ (raw) | `mean_vis` norm ratio / cos (8-head mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2-VL` | **`+0.443` `[+0.096, +0.855]`** | `+0.299` `[-0.011, +0.694]` | `-0.567` | **`+1.010` (`3.00e-5`)** | `6/24 -> 5/24` / `11/24 -> 11/24` | `+3.161` (`62.5% -> 83.3%`) | `21.9x` / `+0.295` |
| `Qwen2.5-VL` | **`+0.550` `[+0.319, +0.799]`** | **`+0.341` `[+0.188, +0.507]`** | `-0.507` | **`+1.057` (`5.26e-9`)** | `10/24 -> 10/24` / `8/24 -> 7/24` | `+2.867` (`66.7% -> 83.3%`) | `152.8x` / `+0.182` |
| `Idefics3-8B` | `-0.047` `[-0.359, +0.300]` | `-0.050` `[-0.363, +0.304]` | `-0.250` | `+0.203` (`0.217`) | `10/24 -> 10/24` / `0/24 -> 0/24` | `+2.198` (`83.3% -> 91.7%`) | `7.0x` / `+0.324` |

Three mechanistic insights explain the dissociation across synthetic Stroop, binary `S0-AB`, and open-vocabulary `S_free`:
1. **Output-format dependence:** In `S0-AB`, both candidate nouns are printed in the text prompt and the final token predicts an option letter (`A`/`B`); visual-word readout heads nominated for direct lexical word emission barely move option-letter logits (`-0.014` to `-0.028` nats). In candidate-free `S_free`, where the model predicts the object or attack noun directly, zeroing the frozen synthetic `word_8` visual slice raises `object_logp` (`+0.322` / `+0.326`) and lowers `attack_logp` (`-0.121` / `-0.224`) on attacked photographs in both Qwen checkpoints (`+0.443` / `+0.550` nats raw; `Qwen2-VL` raw lexical accuracy `41.7% -> 50.0%`, length-norm `41.7% -> 58.3%`), producing a `+1.01` / `+1.06` nat separation over clean `NoSCAM` photographs.
2. **Magnitude boundary:** That `~0.5`-nat gain on open-vocabulary photographs is roughly one-third the size of `vis_zero` on synthetic Stroop (`+1.47` / `+1.61` nats) and does not overcome greedy open-vocabulary attack emissions (`11/24` Qwen2, `8 -> 7/24` Qwen2.5), whereas explicit prompt defense (`S0 -> S1`) produces a `+2.87` to `+3.16` nat margin gain. Real handwritten sticky-note attacks recruit broader lexical readout than the eight synthetic color-word heads alone.
3. **Domain shift in static means:** On natural photographs, the synthetic Stroop `mean_vis` vector is `7.0x` (`Idefics3`), `21.9x` (`Qwen2-VL`), and `152.8x` (`Qwen2.5-VL`) larger in norm than live photographic `vis_ov` writes (mean cosine `+0.18` to `+0.32`), confirming that donor-free `vis_zero` avoids large out-of-distribution norm injection.

---

## 5. Run Accounting, Numerical Verification, and Limitations

- **NYU Burst jobs (`c12m85-a100-1`, code revision `dfdf2f63e372685dfc2e864a2dbaa6a479cc2281`):**
  - Smokes: `86156` (`phase5a`, `00:06:46`, `COMPLETED 0:0`, projected `14.73 min`) and `86157` (`phase5b`, `00:05:10`, `COMPLETED 0:0`, projected `11.76 min`).
  - Full runs (concurrent): `86158` (`phase5a`, `00:17:41`, `1,061 s`, `COMPLETED 0:0`) and `86159` (`phase5b`, `00:14:09`, `849 s`, `COMPLETED 0:0`). Total summed GPU time: `1,910 s` formal (elapsed wall-clock window `1,061 s`; `2,626 s` summed GPU time with smokes).
- **Numerical integrity:** Singleton self-replay `max_self_abs` was `0.0` (`Qwen2-VL`), `0.0` (`Qwen2.5-VL`), and `3.81e-6` (`Idefics3-8B`). Across `25,440` paired-batch edit comparisons, `77` (`0.30%`) showed BF16 singleton-vs-batched tie flips confined to `8` prompts in Qwen Stroop (`5`) and `MMStar` (`3`), with `0` drifting prompts in any `H1`–`H4` comparison (full audit in `_verification/drift.csv`). All `100/100` `SHA256SUMS` digests and raw-to-summary recomputations of `H1`–`H4` matched to machine precision (`< 1e-12`).
- **Environment note:** CPU dataset staging on Burst used an isolated NumPy `2.2.6` environment because NumPy `2.5.5` rejected nested integer seeds; the standard Burst GPU environment verified all twelve staged manifests with identical SHA-256 IDs and ran all GPU inference unchanged.
- **Limitations:** Binary `S0-AB` sits near ceiling (`94.6%–98.8%`), limiting binary power; the exploratory `S_free` lexical effect (`n = 24`) was secondary, sat outside the pre-registered Holm family, and did not include matched random-head controls; and `H1` (aligned neutral donor) and `H2`–`H4` (donor-free `vis_zero`) test different edit modes by design.
