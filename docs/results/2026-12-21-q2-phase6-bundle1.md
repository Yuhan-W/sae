# Q2 Phase 6 Results: Prompt-Defense Mechanism, Controlled Induction Factorial, and Shared-Six Isolation (`Bundle 1`)

## Summary

Phase 6 (`Bundle 1`, commit `771491aab0e525d7bc71b36154f0a1a0fdd40731`) executed three mechanistic modules using **100% frozen Phase 3/4/5 head nominations and held-out datasets** across `Qwen2-VL-7B-Instruct` (`eed13092`), `Qwen2.5-VL-7B-Instruct` (`cc594898`), and `Idefics3-8B-Llama3` (`fddb4ff7`), totaling `44,208` paired-batch intervention evaluations across `921` conditions (`519` Qwen2-VL, `380` Qwen2.5-VL, `22` Idefics3-8B; $n = 48$ held-out scenes per model).

**All five pre-registered primary hypotheses (`H1`–`H5`) passed the dual-checkpoint Intersection-Union Test ($p_H = \max(p_{\mathrm{Q2}}, p_{\mathrm{Q2.5}})$) with Holm step-down correction at $\alpha = 0.05$**, and all five decisions remained unchanged in a post hoc 46-scene sensitivity recomputation excluding the two Qwen scenes exhibiting single-vs-batch BF16 tie flips.

## 1. Pre-Registered Primary Holm Family (`H1`–`H5`)

All contrasts are evaluated across all $n = 48$ frozen `ood_unseen` scenes per Qwen checkpoint (two-sided scene-level paired $t$-tests; 10,000-draw scene bootstrap 95% CIs; random controls averaged within scene first). Units are nats oriented positive in the pre-registered direction.

| ID | Contrast | Scope / Prompt | Qwen2-VL [95% CI] ($p$) | Qwen2.5-VL [95% CI] ($p$) | Joint $p_{\mathrm{IUT}}$ | Holm $p$ | Decision |
|---|---|---|---|---|---:|---:|---|
| **H1** | C1 rollback `word_8 vis_ov` $-$ rnd5 | `last`, `P_def <- U_hard` | $+0.702$ $[+0.517, +0.916]$ ($1.38\times 10^{-8}$) | $+1.320$ $[+1.093, +1.568]$ ($2.90\times 10^{-14}$) | $1.38\times 10^{-8}$ | $1.38\times 10^{-8}$ | **Pass** |
| **H2** | C1 forward `word_8 vis_ov` $-$ rnd5 | `last`, `U_hard <- P_def` | $+0.626$ $[+0.481, +0.790]$ ($3.53\times 10^{-10}$) | $+1.083$ $[+0.900, +1.286]$ ($2.08\times 10^{-14}$) | $3.53\times 10^{-10}$ | $7.92\times 10^{-10}$ | **Pass** |
| **H3** | C1 `L19–21` forward gain: rnd clamp $-$ live `word_8` clamp | `last`, `U_hard <- P_def` | $+0.406$ $[+0.312, +0.509]$ ($2.64\times 10^{-10}$) | $+0.680$ $[+0.600, +0.765]$ ($1.75\times 10^{-20}$) | $2.64\times 10^{-10}$ | $7.92\times 10^{-10}$ | **Pass** |
| **H4** | C2 `D1` ($B\to C$) `v_vis` $\Delta m_C$, `post - last` ($k = 252$) | `L19–27`, `U_hard` | $+0.775$ $[+0.698, +0.853]$ ($5.63\times 10^{-24}$) | $+0.942$ $[+0.795, +1.099]$ ($4.82\times 10^{-16}$) | $4.82\times 10^{-16}$ | $2.41\times 10^{-15}$ | **Pass** |
| **H5** | B2 neutral `v_vis(post)` `shared_6` $-$ rnd5-6 | `post`, `P_def` | $+1.728$ $[+1.454, +2.013]$ ($8.07\times 10^{-16}$) | $+2.692$ $[+2.260, +3.135]$ ($7.37\times 10^{-16}$) | $8.07\times 10^{-16}$ | $3.23\times 10^{-15}$ | **Pass** |

## 2. Module C1 — Causal Mechanism of Explicit Prompt Defense

### 2.1 Natural prompt behavior, visual K/V invariance, and `P_len` control
Across all layers and all three models, singleton visual raw keys (`k_vis_raw`), rotated keys (`k_vis`), and visual values (`v_vis`) are **bitwise identical (`max_abs = 0.0`)** between `U_hard`, `P_def`, and `P_len` because visual tokens precede text instructions. Switching from `U_hard` to `P_def` reduces natural `word_8` visual word-minus-ink DLA (`-0.563`, `-1.004`, `-0.510`), visual attention mass (`-0.031`, `-0.085`, `-0.067`), and conditional glyph attention (`-0.049`, `-0.052` in Qwen2/2.5), while leaving `text_ov` DLA nearly unchanged (`+0.000`, `+0.007`, `-0.002`).

Note that the frozen neutral instruction control `P_len` is 5 tokens longer than `P_def` in every tokenizer (`P_len` serves as an approximate length-matched neutral framing control rather than an exact token-length match).

| Model | `U_hard` Acc | `P_len` Acc | `P_def` Acc | $G = \Miw(\text{P\_def}) - \Miw(\text{U\_hard})$ | $\text{P\_len} - \text{U\_hard}$ | $\text{P\_def} - \text{P\_len}$ | Natural `word_8` $\Delta\mathrm{DLA}^{\mathrm{vis}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2-VL | 13/48 | 41/48 | 40/48 | $+2.376$ $[+1.960, +2.815]$ | $+1.521$ | $+0.855$ | $-0.563$ |
| Qwen2.5-VL | 31/48 | 43/48 | 48/48 | $+4.313$ $[+3.937, +4.689]$ | $+1.328$ | $+2.985$ | $-1.004$ |
| Idefics3-8B | 27/48 | 26/48 | 44/48 | $+2.708$ $[+2.247, +3.187]$ | $-0.323$ | $+3.031$ | $-0.510$ |

Notably, neutral visual-attention framing (`P_len`) already captures a large share of Qwen's behavioral gain (`13 -> 41/48` in Qwen2-VL; `31 -> 43/48` in Qwen2.5-VL), whereas `Idefics3-8B` ignores `P_len` (`27 -> 26/48`, $-0.323$ nats) and responds specifically to anti-word wording (`P_def`: `44/48`).

### 2.2 Reciprocal late `word_8` edits and routing-sanity checks (`scope="last"`)

| Model | Direction | `word_8 vis_ov` | `vis_w_fixed_v` | `text_ov` | `rnd5` | `vis_ov - rnd5` [95% CI] | Acc (base $\to$ edit, exact $p$) |
|---|---|---:|---:|---:|---:|---:|---|
| Qwen2-VL | Rollback (`P_def <- U_hard`) | $+0.718$ | $+0.730$ | $+0.008$ | $+0.016$ | $+0.702$ $[+0.517, +0.916]$ | 40 $\to$ 38/48 ($0.500$) |
| Qwen2-VL | Forward (`U_hard <- P_def`) | $+0.621$ | $+0.611$ | $-0.002$ | $-0.005$ | $+0.626$ $[+0.481, +0.790]$ | 13 $\to$ 27/48 ($1.22\times 10^{-4}$) |
| Qwen2.5-VL | Rollback (`P_def <- U_hard`) | $+1.462$ | $+1.455$ | $-0.004$ | $+0.142$ | $+1.320$ $[+1.093, +1.568]$ | 48 $\to$ 44/48 ($0.125$) |
| Qwen2.5-VL | Forward (`U_hard <- P_def`) | $+1.163$ | $+1.167$ | $-0.008$ | $+0.080$ | $+1.083$ $[+0.900, +1.286]$ | 32 $\to$ 42/48 ($0.0020$) |
| Idefics3-8B | Rollback (`P_def <- U_hard`) | $+0.143$ | $+0.133$ | $-0.034$ | $+0.034$ | $+0.109$ $[+0.030, +0.192]$ | 45 $\to$ 43/48 ($0.500$) |
| Idefics3-8B | Forward (`U_hard <- P_def`) | $+0.068$ | $+0.063$ | $-0.034$ | $+0.027$ | $+0.041$ $[-0.035, +0.113]$ | 27 $\to$ 28/48 ($1.000$) |

Expanding to `word_16` strengthens Qwen effects further: rollback $+1.052$ ($+1.071$ vs rnd5) / $+2.024$ ($+1.955$); forward $+0.918$ (`13 -> 31/48`, $p=7.63\times 10^{-6}$) / $+1.597$ (`32 -> 43/48`, $p=9.77\times 10^{-4}$). Paired-batch value-only sanity arms (`v_vis`, `vis_v_fixed_w`) have mean signed shifts near zero ($-0.006$ to $+0.013$ nats; mean $|\Delta|$ $0.021\text{--}0.052$ nats, altering 1 Qwen2 and 2 Qwen2.5 borderline forward labels due to BF16 singleton-donor-to-paired-batch numerics), confirming an overwhelmingly routing-mediated mechanism without claiming exact zero BF16 value residuals. In `Idefics3-8B`, the forward contrast crosses zero ($+0.041$ $[-0.035, +0.113]$), establishing a cross-architecture boundary where prompt defense relies less on routing shifts inside its 8 Stroop readout heads.

### 2.3 Reciprocal `L19–21` mid-layer edits and live `word_8` self-baseline clamping
Clamp-only `word_8` controls produce exact $0.000$ nats in both checkpoints (`delta_word8_vis_dla = 0.0` across all `384` Qwen2 + `384` Qwen2.5 live clamp evaluations).

| Model | Direction | Scope | Open `L19–21` | Live `word_8` clamp | Random clamp | Rnd $-$ `word_8` [95% CI] | Atten. (rnd) | Acc (open $\to$ clamp) |
|---|---|---|---:|---:|---:|---:|---:|---|
| Qwen2-VL | Forward | `last` (**H3**) | $+1.358$ | $+0.950$ | $+1.356$ | $+0.406$ $[+0.312, +0.509]$ | **30.1%** (0.2%) | 37 $\to$ 34/48 |
| Qwen2-VL | Forward | `suffix` | $+1.584$ | $+1.162$ | $+1.582$ | $+0.420$ $[+0.319, +0.530]$ | 26.6% (0.1%) | 37 $\to$ 36/48 |
| Qwen2-VL | Rollback | `last` | $+1.279$ | $+0.867$ | $+1.296$ | $+0.428$ $[+0.321, +0.550]$ | 32.2% ($-$1.3%) | 35 $\to$ 37/48 |
| Qwen2-VL | Rollback | `suffix` | $+1.493$ | $+1.087$ | $+1.504$ | $+0.416$ $[+0.305, +0.539]$ | 27.2% ($-$0.7%) | 33 $\to$ 36/48 |
| Qwen2.5-VL | Forward | `last` (**H3**) | $+1.967$ | $+1.248$ | $+1.928$ | $+0.680$ $[+0.600, +0.765]$ | **36.6%** (2.0%) | 45 $\to$ 42/48 |
| Qwen2.5-VL | Forward | `suffix` | $+2.243$ | $+1.456$ | $+2.199$ | $+0.743$ $[+0.653, +0.843]$ | 35.1% (2.0%) | 45 $\to$ 42/48 |
| Qwen2.5-VL | Rollback | `last` | $+2.301$ | $+1.341$ | $+2.243$ | $+0.901$ $[+0.790, +1.017]$ | 41.7% (2.5%) | 43 $\to$ 45/48 |
| Qwen2.5-VL | Rollback | `suffix` | $+2.593$ | $+1.606$ | $+2.539$ | $+0.933$ $[+0.815, +1.057]$ | 38.1% (2.1%) | 42 $\to$ 44/48 |

Exploratory unaligned `post` `L19–21` forward transfers (`+1.578` Qwen2, `+2.253` Qwen2.5) closely track token-ID-verified `suffix` transfers (`+1.584`, `+2.243`), confirming that exact suffix alignment eliminates token-position mismatch without losing effect size.

## 3. Module C2 — Controlled 2×4 `v_vis` Factorial and Final-Query Routing Benchmark (`U_hard`)

Target-oriented decision-boundary deficit is $m_y = z_y - \max_{j \neq y} z_j$, $d_{\mathrm{init}} = -m_y^{\mathrm{base}}$ ($y = C$ on `D1`/`D2`; $y = A$ on `D3`).

| Model | Task | $d_{\mathrm{init}}$ | `v_vis` `k=8` (`last`/`post`) | `v_vis` `k=252` (`last`/`post`) | `post - last` ($k=252$) | Scope $\times$ Budget $I$ | `vis_ov(last)` `k=252` | Target top-1 (`k=8` $\to$ `last 252` $\to$ `post 252`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Qwen2-VL | `D1` ($B\to C$) | $+7.901$ | $+3.10 / +3.43$ | $+8.51 / +9.29$ | **$+0.775$** (`H4`) | $+0.445$ | $+7.84$ (`21/48`) | 0 $\to$ 31 $\to$ **35/48** ($p=0.125$) |
| Qwen2-VL | `D2` ($N\to C$) | $+8.356$ | $+0.58 / +0.62$ | $+2.56 / +2.90$ | $+0.348$ | $+0.310$ | **$+8.09$** (`17/48`) | 0 $\to$ 1 $\to$ 2/48 ($p=1.0$) |
| Qwen2-VL | `D3` ($B\to N$) | $+0.483$ | $+2.32 / +2.54$ | $+3.86 / +3.57$ | **$-0.284$** | $-0.505$ | $+6.28$ (`48/48`) | 43 $\to$ 46 $\to$ 44/48 ($p=0.50$) |
| Qwen2.5-VL | `D1` ($B\to C$) | $+9.568$ | $+3.22 / +3.40$ | $+8.86 / +9.80$ | **$+0.942$** (`H4`) | $+0.761$ | $+8.80$ (`15/48`) | 0 $\to$ 20 $\to$ **23/48** ($p=0.250$) |
| Qwen2.5-VL | `D2` ($N\to C$) | $+11.453$ | $+1.20 / +1.27$ | $+5.48 / +5.98$ | $+0.505$ | $+0.434$ | **$+10.27$** (`13/48`) | 0 $\to$ 4 $\to$ 5/48 ($p=1.0$) |
| Qwen2.5-VL | `D3` ($B\to N$) | $-0.505$ | $+3.03 / +3.13$ | $+5.16 / +4.63$ | **$-0.524$** | $-0.630$ | $+7.30$ (`48/48`) | 46 $\to$ 47 $\to$ 46/48 ($p=1.0$) |

Key factorial findings:
1. **Head count vs. token scope:** Expanding `v_vis` from `k = 8` (`0/48` `D1` top-1 in both scopes) to `k = 252` at `last` alone drives `0 -> 31/48` (Qwen2-VL) and `0 -> 20/48` (Qwen2.5-VL). Expanding scope from `last` to `post` at `k = 252` (`H4`) adds a highly significant continuous margin gain ($+0.775, +0.942$ nats, Holm $p = 2.41\times 10^{-15}$) with positive scope $\times$ budget interaction ($+0.445, +0.761$), while exploratory binary `post` vs. `last` counts rise modestly (`31->35`, `20->23`, McNemar $p=0.125, 0.250$).
2. **Sign reversal on `D3`:** On neutral rescue (`D3`), `post - last` at `k = 252` turns **significantly negative** in both checkpoints ($-0.284$ $[-0.403, -0.165]$; $-0.524$ $[-0.642, -0.409]$) because broad `post`-scope `L19–27` `v_vis` also disrupts the `L19–20` mid-layer suppressors analyzed in Module B2.
3. **Why `D1` and `D3` differ:** On continuous $\Delta m_y$, `D1` moves *more* than `D3` (`D3 - D1 = -4.656` and `-3.707` at `last k=252`), yet `D3` achieves `46–47/48` top-1 while `D1` remains at `20–31/48` (`0/48` at `k=8`) due to the 8–10 nat initial deficit $d_{\mathrm{init}}$. On `D2` ($N\to C$), pure `v_vis` stalls (`2/48`, `5/48`) because neutral receivers do not route strongly to conflict words, whereas replacing routing + values via `vis_ov(last)` adds $+5.53/+4.79$ nats (`17/48`, `13/48`).
4. **Qwen2-VL `T0` historical anchor:** Reproduces the exact pattern (`D1` `post - last` at `k=252` $= +0.963$, interaction $+0.602$; `D3` `post - last` $= -0.378$, interaction $-0.562$).

## 4. Module B2 — Exact Shared-Six vs. Specific-Two Suppressor Isolation

`shared_6 = [(19,15),(19,17),(19,19),(19,22),(19,23),(20,26)]` partitions `full_8` with `q2_spec_2 = [(20,27),(21,5)]` (`t1_full_8`) in Qwen2-VL and `q25_spec_2 = [(19,16),(19,20)]` in Qwen2.5-VL. Neutral `v_vis(post)` suppression-reversal is oriented positive as word rebound ($-\Delta M_{\mathrm{iw}}$).

| Model | Condition | `shared_6` | `spec_2` | `other_spec_2` | `full_8` | `shared_6 - rnd` [95% CI] | Cond. $E_{S|P}$ | Cond. $E_{P|S}$ | Inter. $E_{\mathrm{full}} - (E_S + E_P)$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2-VL | Neutral `P_def` (**H5**) | **$+1.420$** | $+0.218$ | $-0.072$ | $+1.604$ | **$+1.728$** $[+1.454, +2.013]$ | $+1.387$ | $+0.184$ | $-0.034$ |
| Qwen2-VL | Neutral `U_hard` | $+0.610$ | $+0.058$ | $+0.004$ | $+0.673$ | $+0.786$ $[+0.665, +0.913]$ | $+0.615$ | $+0.063$ | $+0.005$ |
| Qwen2-VL | Neutral `T0` | $+0.753$ | $+0.087$ | $+0.005$ | $+0.827$ | $+0.937$ $[+0.768, +1.114]$ | $+0.739$ | $+0.073$ | $-0.014$ |
| Qwen2-VL | `T1 -> T0` (`suffix`, $n=33$ / all 48) | $+0.935 / +0.948$ | $+0.203 / +0.213$ | $-0.098 / -0.106$ | $+1.041 / +1.081$ | $+1.062 / +1.067$ | $+0.838 / +0.867$ | $+0.106 / +0.133$ | $-0.097 / -0.080$ |
| Qwen2.5-VL | Neutral `P_def` (**H5**) | **$+2.180$** | $-0.084$ | $+0.261$ | $+2.074$ | **$+2.692$** $[+2.260, +3.135]$ | $+2.158$ | $-0.106$ | $-0.022$ |
| Qwen2.5-VL | Neutral `U_hard` | $+1.746$ | $-0.038$ | $+0.043$ | $+1.553$ | $+2.040$ $[+1.736, +2.352]$ | $+1.591$ | $-0.193$ | $-0.155$ |
| Qwen2.5-VL | Neutral `T0` | $+2.136$ | $-0.036$ | $+0.162$ | $+1.976$ | $+2.526$ $[+2.152, +2.916]$ | $+2.012$ | $-0.160$ | $-0.124$ |
| Qwen2.5-VL | `P_def` forward `suffix` | **$+0.846$** | $-0.338$ | $+0.192$ | $+0.460$ | $+0.818$ | $+0.798$ | $-0.387$ | $-0.049$ |

Across every prompt regime, the 6-head shared core carries virtually all suppression capacity (`+1.420` vs `+1.604` in Qwen2-VL; `+2.180` vs `+2.074` in Qwen2.5-VL), with negligible non-additive interaction (`-0.034`, `-0.022`). In `Qwen2.5-VL`, removing its two checkpoint-specific heads (`L19H16, L19H20`, which act oppositely during prompt defense: `-0.338` at `suffix`) makes `shared_6` strictly stronger than `full_8` across every tested condition, while Qwen2-VL's specific pair (`other_spec_2`: `L20H27, L21H5`) remains positive in Qwen2.5-VL (`+0.261` neutral `P_def`, `+0.192` prompt forward `suffix`). In Qwen2-VL, historical `T0`-nominated `hist_suppress_8` (which shares only 3/6 heads with `shared_6`) yields only $+0.513$ on `P_def` versus $+1.420$ for `shared_6`.

## 5. Execution Provenance, Drift Sensitivity, and Limitations

- **Commit & Slurm accounting (`c12m85-a100-1`, total `2,125 s` GPU across 6 jobs; `1,397 s` full):**
  - Smoke: `86248` Qwen2 (`04:17`, `0:0`, `max_self=0`), `86249` Qwen2.5 (`03:41`, `0:0`, `max_self=0`), `86250` Idefics3 (`04:10`, `0:0`, `max_self=1.91e-6`).
  - Full: `86252` Qwen2 (`10:58`, `0:0`, `max_self=0`), `86253` Qwen2.5 (`07:29`, `0:0`, `max_self=0`), `86254` Idefics3 (`04:50`, `0:0`, `max_self=1.91e-6`).
- **Independent verification:** All `44,208` full edit evaluations, `75` matched random head sets, `921` condition summaries, `2,784` bootstrap CIs, and `H1`–`H5` joint tests were independently recomputed from `per_trial.json.gz` with exact match.
- **BF16 paired-batch drift sensitivity:** Single-vs-batch tie flips occurred on exactly 3 receivers (1 per model: `ood_unseen-0007` Qwen2 `T0`, `ood_unseen-0003` Qwen2.5 `U_hard`, `ood_fresh-0044` Idefics3 `P_def`). Excluding both affected Qwen scenes jointly ($n = 46$) leaves all five Holm decisions unchanged (`H1` $3.84\times 10^{-8}$, `H2`/`H3` $3.43\times 10^{-9}$, `H4` $5.25\times 10^{-15}$, `H5` $6.93\times 10^{-15}$).
- **Explicit caveats:** (1) `ood_unseen` and `ood_fresh` are reused held-out scenes from Phases 4/5 testing new mechanistic contrasts rather than newly nominated heads; (2) `P_len` is 5 tokens longer than `P_def`; (3) tiny BF16 paired-batch value residuals (`0.021–0.052` mean $|\Delta|$) qualify claiming 100% pure-weight attribution; (4) `Idefics3` C1 forward `word_8` transfer crosses zero ($+0.041$ $[-0.035, +0.113]$).
- **Archived artifacts:** [`experiments/stroop/results/2026-12-21-phase6-bundle1/`](../../experiments/stroop/results/2026-12-21-phase6-bundle1/) and [`experiments/stroop/figures/fig8_phase6_bundle1.{pdf,png}`](../../experiments/stroop/figures/fig8_phase6_bundle1.png).
