# Q2 Phase 3: Late visual attention heads drive Stroop interference across Qwen2-VL, Qwen2.5-VL, and stylized scenes

**Eight late attention heads (out of 364) drive Stroop word intrusion directly through their visual-token weighted-value writes ($z^{\mathrm{vis}}_{\ell,h} = \sum_{j \in \mathcal V} p_{\ell,h,j} v_{\ell,h,j}$).** Replacing only the visual sub-slice of those eight dev-nominated heads with a matched neutral word rescues **105/114 (92.1%)** of held-out IID errors and **90/100 (90.0%)** of held-out-font errors in `Qwen2-VL-7B-Instruct`, whereas replacing their text sub-slice rescues **3/114 (2.6%)** and **3/100 (3.0%)** (note that $z^{\mathrm{vis}}_{\ell,h}$ combines attention weights and values; Phase 3.5 isolates pure value vs attention-weight effects on these exact eight heads). Zeroing the same eight heads rescues **68/114 (59.6%)** and **62/100 (62.0%)** (16 heads: **90/114** and **76/100**), and **12/15 (80.0%)** and **17/21 (81.0%)** in `Qwen2.5-VL-7B-Instruct` with zero regressions (16 heads: **15/15** and **21/21**). Frozen clean-dev `c24` ink directions, Matryoshka W SAE4 writes, and the eight-head ablation all transfer zero-refit to paired 3D-tilted, textured scenes.

Three empirical limits qualify this Phase 3 snapshot (limits 1–2 and the $z^{\mathrm{vis}}_{\ell,h}$ value-vs-weight decomposition are subsequently dissected and resolved in [Phase 3.5](2026-12-20-q2-phase3.5-counterfactual-closure.md)): (1) zeroing the eight word heads preserves `72/72` (`100%`) neutral ink accuracy while reducing neutral ink-over-rival margin by `1.03–1.36` nats; (2) fixed-prompt neutral visual K/V swaps have **opposite signs** in `Qwen2-VL` (positive) versus `Qwen2.5-VL` (negative); and (3) while both `site_ink_8` and `site_word_8` pre-`c24` writes project 4×–5× more strongly onto Matryoshka W `c24` ink decoder columns than random heads, causal subtraction of dev-nominated `word_intrusion` SAE latents at `c24` flips sign across SAE seeds because the strongest word-competition heads operate in `L25–L27` after `c24`.

Date: 2026-12-20. Design: [`docs/experiments/2026-12-20-q2-phase3-circuit-replication.md`](../experiments/2026-12-20-q2-phase3-circuit-replication.md). Code: `experiments/stroop/` at `ff9a21a` (Phase 3a and Qwen2.5 replication) and `78157a6` (1-line `lm.norm(hidden)[:, -1:]` parity fix for OOD recovery). Compute: NYU Burst (`c12m85-a100-1`, BF16, SDPA).

---

## 1. Cross-model and OOD behavior

![Cross-model and OOD Stroop accuracy and interference](../../experiments/stroop/figures/fig1_behavior_crossmodel.png)

Switching from `Qwen2-VL-7B-Instruct` to `Qwen2.5-VL-7B-Instruct` largely removes the extreme Template 0 (`"...of the word..."`) versus Template 1 (`"...of the text."`) wording fragility on identical images: T1 minus T0 incongruent accuracy drops from **+60.56 pp** (`[51.11, 70.56]`) to **+2.78 pp** (`[0.00, 6.11]`) on `test_iid`, and from **+53.33 pp** to **+4.44 pp** on `test_font`. Applying 3D projective tilt (±12°–18°), procedural paper/wood/concrete textures, and drop shadows to paired `Qwen2-VL` stimuli likewise raises T0 incongruent accuracy from **55.0%** (`ood_clean`) to **85.0%** (`ood_stylized`; paired difference **+30.0 pp** `[+15.0, +45.0]`) while preserving `100%` neutral ink and `100%` word reading accuracy.

| Model | Arm / Split | T0 incongruent acc | T1 incongruent acc | T1 − T0 [95% CI] | T0 interference [95% CI] |
|---|---|---:|---:|---:|---:|
| `Qwen2-VL-7B` | `test_iid` (180 trials) | 36.7% (66/180) | 97.2% (175/180) | +60.56 pp [51.1, 70.6] | −0.997 [−1.154, −0.834] |
| `Qwen2-VL-7B` | `test_font` (180 trials) | 44.4% (80/180) | 97.8% (176/180) | +53.33 pp [43.9, 62.8] | −0.893 [−1.034, −0.766] |
| `Qwen2.5-VL-7B` | `test_iid` (180 trials) | 91.7% (165/180) | 94.4% (170/180) | +2.78 pp [0.0, 6.1] | −0.183 [−0.247, −0.117] |
| `Qwen2.5-VL-7B` | `test_font` (180 trials) | 88.3% (159/180) | 92.8% (167/180) | +4.44 pp [1.1, 8.3] | −0.200 [−0.260, −0.144] |
| `Qwen2-VL-7B` | `ood_clean` (60 trials) | 55.0% (33/60) | 96.7% (58/60) | +41.67 pp [26.7, 56.7] | −0.756 [−1.034, −0.500] |
| `Qwen2-VL-7B` | `ood_stylized` (60 trials) | 85.0% (51/60) | 100.0% (60/60) | +15.00 pp [6.7, 23.3] | −0.348 [−0.502, −0.189] |

---

## 2. Attention circuit dissection (L15–L27)

![L15-L27 Stroop attention circuit and head ablation](../../experiments/stroop/figures/fig2_attention_circuit.png)

### Head nomination (dev only, zero test leakage)

Direct logit attribution (DLA) pulled through final RMSNorm on `dev` T0 word errors (`76/120` in `Qwen2-VL`, `11/120` in `Qwen2.5-VL`) concentrates sharply in a sparse handful of late heads (Figure 2B):
- **`Qwen2-VL` top-8 `word_heads`:** `L27H22, L26H3, L24H27, L27H24, L23H11, L27H6, L26H17, L25H12` (only `1/4`, `2/8`, `6/16` fall at `L <= 24`; separate `site_word_8` bounded to `L <= 24`: `L24H27, L23H11, L22H4, L21H2, L22H3, L24H25, L24H23, L23H6`).
- **`Qwen2.5-VL` top-8 `word_heads`:** `L26H18, L27H23, L26H17, L25H12, L24H27, L27H19, L23H11, L27H16` (`0/4`, `2/8`, `5/16` at `L <= 24`).
- **Four of the eight unrestricted head indices coincide across models:** `(23, 11)`, `(24, 27)`, `(25, 12)`, `(26, 17)`. In particular, `L23H11` also appears as a top color-readout head in Q1 visual binding.

### Same-image T1 → T0 rescue and visual-vs-text sub-slice decomposition (`Qwen2-VL`)

On the paired subset where T0 named the printed word and T1 named the true ink (`109` IID, `96` Font; identical 256 visual tokens), transplanting `L15–L27` attention states from T1 → T0 rescues nearly every error across all mechanisms (`q_vis`: `107/109` & `94/96`, `vis_ov`: `108/109` & `95/96`, `text_ov` / `all_attn`: `109/109` & `96/96`), with window sufficiency peaking at `L19–21` (`100/109`) and `L22–24` (`104/109`).

**At fixed Template 0**, decomposing the eight nominated `word_heads` into their visual-token ($z^{\text{vis}}_{\ell,h}$) versus text-token ($z^{\text{txt}}_{\ell,h}$) pre-`o_proj` sub-slices isolates the causal source cleanly:

| Intervention (`Qwen2-VL`, fixed T0) | `test_iid` rescue [95% CI] | `test_iid` $\Delta M_{iw}$ [95% CI] | `test_font` rescue [95% CI] | `test_font` $\Delta M_{iw}$ [95% CI] |
|---|---:|---:|---:|---:|
| `replace/word_8/total` (neutral donor) | **107/114 (93.9%)** [88.9, 97.5] | +2.680 [2.277, 3.106] | **90/100 (90.0%)** [83.7, 95.7] | +2.709 [2.318, 3.122] |
| `replace/word_8/vis_only` | **105/114 (92.1%)** [86.5, 96.7] | +2.661 [2.266, 3.081] | **90/100 (90.0%)** [83.7, 95.7] | +2.692 [2.300, 3.105] |
| `replace/word_8/text_only` | 3/114 (2.6%) [0.0, 5.8] | +0.003 [−0.008, 0.013] | 3/100 (3.0%) [0.0, 6.3] | +0.008 [−0.001, 0.018] |
| `zero/word_8/total` | **68/114 (59.6%)** [47.2, 71.6] | +1.303 [0.901, 1.742] | **62/100 (62.0%)** [50.0, 74.4] | +1.363 [0.951, 1.794] |
| `zero/word_8/vis_only` | **68/114 (59.6%)** [47.3, 71.4] | +1.313 [0.894, 1.778] | **60/100 (60.0%)** [47.9, 72.5] | +1.380 [0.951, 1.825] |
| `zero/word_8/text_only` | 4/114 (3.5%) [0.0, 8.4] | +0.015 [0.003, 0.027] | 6/100 (6.0%) [1.9, 10.8] | +0.007 [−0.007, 0.021] |
| 5 layer-matched random 8-head zeroing | 3–15 / 114 | ~0.0 | 3–18 / 100 | ~0.0 |

### Cross-model head necessity (`k = 4, 8, 16`) and neutral specificity

| Model | Split | 4 heads (random) | 8 heads (random) | 16 heads (random) | Neutral acc (`k=8`) | Neutral $\Delta M$ (`k=8`) |
|---|---|---:|---:|---:|---:|---:|
| `Qwen2-VL` | `test_iid` | 43/114 (2–20) | **68/114** (3–15) | **90/114** (7–22) | 72/72 (100%) | −1.334 [−1.372, −1.299] |
| `Qwen2-VL` | `test_font` | 44/100 (3–18) | **62/100** (3–18) | **76/100** (4–23) | 72/72 (100%) | −1.358 [−1.403, −1.313] |
| `Qwen2.5-VL` | `test_iid` | 12/15 (0–2) | **12/15** (0–2; 0 lost) | **15/15** (0–3) | 72/72 (100%) | −1.033 |
| `Qwen2.5-VL` | `test_font` | 17/21 (0–3) | **17/21** (0–2; 0 lost) | **21/21** (0–7) | 72/72 (100%) | −1.074 |

### Divergent fixed-T0 visual K/V swap signs across model generations

Swapping neutral visual `V` or `K` into incongruent images at fixed T0 (`L15–L27`) separates `Qwen2-VL` from `Qwen2.5-VL`:
- **`Qwen2-VL`:** `V post` `+2.917` (IID) / `+3.165` (Font); `V last` `+2.727` / `+3.057`; `K post` `+1.621` / `+1.549`; `K last` `+1.526` / `+1.622`. (`post` vs `last` difference is small, ~0.1–0.2 nats, showing most visual V/K signal enters directly at the final token.)
- **`Qwen2.5-VL`:** `V post` `−1.162` / `−0.472`; `V last` `−0.523` / `+0.237`; `K post` `−4.393` / `−3.820`; `K last` `−3.649` / `−2.984`.
- **`Qwen2.5-VL` `c21`/`c24` ink-direction transfer:** neutral aligned `c24` shifts are large (`+15.404` IID, 95% CI `[+14.09, +15.55]`, and `+13.635` Font; TR `68.3%` IID / `66.4%` Font), while the strict Phase 1 neutral criterion passes only at `c21` IID (`9.63%`, random CI includes 0) because `c24` random-control intervals (`[+0.12, +0.41]`) slightly exclude zero.

---

## 3. Matryoshka W SAE ↔ Head-OV bridge at `c24`

![Phase 2e alignment, c24 head projection, and causal SAE subtraction](../../experiments/stroop/figures/fig3_sae_head_bridge.png)

1. **Both `site_ink_8` and `site_word_8` write heavily into the Matryoshka W `c24` color subspace (Figure 3B).** Across all three Matryoshka W seeds (`s0, s1, s2`) and both test splits:
   - `site_ink_8` aligns with the four dev-ranked ink decoder columns at **cosine `0.452–0.505`** (`21.4–25.9%` energy fraction) versus **`0.107–0.135`** for five layer-matched random head sets (`~2–3%` energy).
   - `site_word_8` aligns **even more strongly** at **cosine `0.467–0.606`** (`23.8–37.3%` energy) versus **`0.123–0.144`** random. This reflects the task geometry: the printed distractor is itself a color word, so late visual color-name heads write competing color directions directly into the same `c24` color subspace.
2. **Causal `word_intrusion` SAE subtraction at `c24` is seed-unstable (Figure 3C).** Subtracting four dev-nominated `word_intrusion` SAE latents on T0 word errors shifts `ink - word` margin by **`−3.38`** (s0), **`+1.09`** (s1), and **`−1.20`** (s2) on IID (`−3.39`, `+1.04`, `−1.14` on Font) versus `−0.10` to `−0.20` for norm-matched random latents. Two factors explain this cleanly: (i) the dominant word-competition heads reside in **`L25–L27`** (after `c24`), and (ii) shared color-subspace writing mixes ink and word latents differently across dictionary seeds.

---

## 4. Zero-refit OOD stylized transfer (`Qwen2-VL`)

![Paired flat vs stylized OOD Stroop contact sheet](../../experiments/stroop/figures/ood_contact_sheet.png)

All three frozen clean-dev artifacts transfer zero-refit to paired 3D-tilted, textured, shadowed stimuli (`ood_stylized`, 24 groups) versus flat controls (`ood_clean`, 24 groups):

| Frozen clean-dev artifact | `ood_clean` (flat) | `ood_stylized` (tilted + textured + shadow) | Paired `stylized − clean` [95% CI] |
|---|---:|---:|---:|
| `c24` neutral ink direction (`dM`, neutral / conflict) | `+9.867` / `+9.088` (rnd `−0.005`) | **`+9.867` / `+9.088`** (rnd `+0.016`) | **`+0.007`** [`−0.112`, `+0.125`] (pooled) |
| Matryoshka W SAE4 write (`dM`, neutral, s0 / s1 / s2) | `+8.92 / +8.67 / +8.20` | **`+9.63 / +9.49 / +9.07`** (88–94% oracle) | **`+0.75 / +0.93 / +0.65`** (pooled, all CIs > 0) |
| Matryoshka W SAE4 write (`dM`, conflict, s0 / s1 / s2) | `+6.45 / +6.78 / +6.06` | **`+7.10 / +7.50 / +6.73`** (80–89% oracle) | (included in pooled row above) |
| 8 `word_heads` zeroing (T0 rescue / `dM`, random flips) | `18/27` (`+1.272`, rnd `0–6`) | **`5/9`** (`+1.496`, rnd `0–3`; acc `85% -> 91.7%`) | Neutral `dM`: `−1.241` vs `−1.235` |

---

## 5. Run accounting, failure recovery, and integrity

- **Jobs (2026-12-20 UTC):** `85648` CPU prep (`00:00:52`, `0:0`), `85649` Phase 3a (`00:22:55`, `0:0`), `85650` Phase 3b (`00:47:34`, `FAILED 1:0` after completing all Qwen2.5 shards; stopped at OOD group `ood_clean-0002` with `ValueError: Self intervention changed logits by 0.0625` = 1 BF16 ULP), `85670` targeted OOD recovery (`SKIP_QWEN25=1`, `00:12:01`, `0:0`). Total Phase 3 full A100 time: `4,950 s` (1h 22m 30s; plus `764 s` smoke).
- **Exact root cause and fix (`78157a6`):** `replay()` previously called `lm.norm(hidden[:, -1:])` instead of `lm.norm(hidden)[:, -1:]` as in `Backend.forward`. Aligning that single line restored **`max_self_abs = 0.0`** across all 192 OOD behavior replays and 288 OOD transfer self-checks with **zero** BF16 ULP warnings. All 1,886 existing `phase3a` and `qwen25` files retained identical SHA-256 digests before and after recovery.
- Full verification receipts and SHA-256 manifests live locally in `runs/q2_stroop_p3_dl/full/` and are summarized in [`experiments/stroop/VERIFICATION.md`](../../experiments/stroop/VERIFICATION.md).
