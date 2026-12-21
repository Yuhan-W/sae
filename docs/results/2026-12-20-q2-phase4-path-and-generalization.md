# Q2 Phase 4: Upstream-to-Downstream Path Mediation, Bidirectional Steering Boundaries, Unseen-Domain Transfer, and Cross-Architecture Replication

Date: 2026-12-20
Status: Completed on NYU Burst (`85971`, `85974` smokes; `85977`, `85979` full runs) and independently audited
Code snapshot: `698084e08b7fe702271b6cb3d4f4f0555e3339d7` (`experiments/stroop/`)
Design specification: [2026-12-20-q2-phase4-path-and-generalization.md](../experiments/2026-12-20-q2-phase4-path-and-generalization.md)
Follow-up closure: [2026-12-20-q2-phase4.1-targeted-closure.md](2026-12-20-q2-phase4.1-targeted-closure.md) (replaces the confounded `Qwen2.5` neutral-donor block contrast with clean live self-baseline clamping and replaces bare-form `Idefics3` scoring with leading-space 4-form scoring and greedy free-generation parity)
Archived artifacts: [`experiments/stroop/results/2026-12-20-phase4-path-crossarch/`](../../experiments/stroop/results/2026-12-20-phase4-path-crossarch/)

## 1. Research Questions and Summary of Findings

Phase 3.5 established that eight late visual-word readout heads (`word_8`) mediate Stroop interference primarily through visual value writes ($v_{\ell,h}$), while also exposing four open mechanistic questions: (1) how mid-layer `L19-L21` conflict suppression in `Qwen2.5-VL-7B` (and prompt-gated `Qwen2-VL-7B`) connects causally to downstream `word_8`; (2) how much of the network is required to steer top-1 predictions onto a third printed color word $C$ (`D1 B->C` and `D2 N->C`); (3) whether frozen `word_8` heads generalize to strictly disjoint unseen fonts, unseen basic ink colors (`pink`, `brown`), unseen neutral words, and unseen prompt wordings; and (4) whether the late visual-OV readout mechanism replicates in a third non-Qwen VLM family (`HuggingFaceM4/Idefics3-8B-Llama3`, SigLIP-SO400M + Llama-3-8B, 32 layers, 169 fixed visual tokens, 1D RoPE).

Phase 4 tests all four questions on 48 newly rendered unseen-domain scene groups (`ood_unseen_seed20261222`, 288 images, 956 conditions across three models, 45,888 scene-by-condition records). Five main empirical results hold:

1. **Prompt-gated mid-layer suppression relies on the exact same `L19-L20` attention heads across Qwen generations, with MLPs acting in the opposite direction.** Six of the eight mid-layer suppressor heads nominated independently on `dev_path` coincide verbatim between `Qwen2-VL` under `T1` (`t1_suppress_8`) and `Qwen2.5-VL` under `T0` (`suppress_8`): `L19H15, L19H17, L19H19, L19H22, L19H23, L20H26`. Replacing neutral visual values at `suppress_8` causes printed-word log-probability $\log p(B)$ to rebound by `+1.57` nats (`T0`) and `+1.88` nats (`T1`) in `Qwen2.5-VL`, and `t1_suppress_8` causes a `+1.74` nat rebound on `T1` in `Qwen2-VL` (compared with `+0.12` nats for `suppress_8` on `T0`). Replacing `L19-L21` MLPs moves $\Delta M_{\mathrm{iw}}$ slightly positive (`+0.47` and `+0.42` nats on `T0`), localizing mid-layer suppression to visual-value attention heads.
2. **Mid-layer `L19-L21` partially mediates downstream `word_8` visual readout, with a measurable parallel pathway.** On the 33 `Qwen2-VL` scenes where `T0` misnames the printed word $B$ and `T1` names the ink $A$ (`t0_B_t1_A`), transplanting `L19-L21` from `T1` to `T0` rescues `26/33` (`78.8%`) scenes, reduces downstream `word_8` visual attention mass by `-0.177`, and shifts `word_8` direct logit attribution (DLA) by `-0.533` nats. Clamping `word_8` visual writes back to `T0` (`upstream_block_word8`, `delta_word8_dla = -0.003`) drops rescue from `26/33` (`78.8%`) to `19/33` (`57.6%`, signed decline `-21.2 pp`, 95% CI `[-34.5, -8.3]`, exact two-sided paired binomial `p = 0.0156`, unblocked minus blocked $\Delta M_{\mathrm{iw}} = +0.590$ nats `[+0.472, +0.709]`), while joint `L19-L21 + word_8` transplant reaches `28/33` (`84.8%`). In `Qwen2.5-VL`, removing `suppress_8` raises downstream `word_8` DLA by `+0.628` nats (`T0`) and `+0.477` nats (`U_hard`) and drops accuracy from `85.4%` to `62.5%` (`T0`) and `68.8%` to `22.9%` (`U_hard`); pairing with neutral `word_8` replacement restores accuracy to `100.0%` (`T0`) and `89.6%` (`U_hard`), while leaving `-1.392` (`T0`) and `-1.231` (`U_hard`) nats of residual upstream effect relative to neutral-only `word_8` replacement (addressed via unedited-baseline `word_8` clamping in Phase 4.1).
3. **Counterfactual redirection onto an alternative printed word $C$ shows strong expansion on `D1 B->C` and context-dependent, non-monotonic induction on `D2 N->C`.** Across all three models, `word_8` visual OV shifts $\Delta[\log p(C) - \log p(A)]$ strongly (`+2.29` to `+4.51` nats across all-scene `D1`/`D2`) while inducing `0%` to `2.1%` top-1 $C$ choices (`0%` for matched random sets). Expanding the edited set on `D1 B->C` crosses the top-1 boundary in both Qwen models: on `Qwen2-VL` `T0`, `c_top1` rises from `2.1%` (`word_8`) to `25.0%` (`word_16`), `35.4%` (`19-21+word_16`), and `75.0%` (`19-27` visual values), and reaches `36.7%`, `53.3%`, and `80.0%` on the preregistered `donor_C_error` cohort (`n = 30`). On `Qwen2.5-VL` `U_hard` (`donor_C_error`, `n = 17`), `D1` `c_top1` rises from `0.0%` (`word_8`) to `29.4%` (`word_16`), `41.2%` (`19-21+word_16`), and `82.4%` (`19-27` visual values). On `D2 N->C` pure induction from a 100%-accurate neutral baseline, `Qwen2-VL` top-1 counts are non-monotonic (`1 -> 7 -> 7 -> 5` out of 48 across `word_8`, `word_16`, `19-21+word_16`, and `19-27/v_vis`), and `Qwen2.5-VL` `U_hard` (`donor_C_error`) reaches `35.3%` (`6/17`) under `19-21+word_16` (`0%` random).
4. **Frozen Qwen `word_8` heads transfer zero-refit to strictly unseen fonts, unseen colors (`pink`, `brown`), unseen neutral words, and unseen prompts (`U0`, `U1`, `U_hard`).** Neutral visual-OV replacement at frozen `word_8` rescues `27/35` (`77.1%`, `0/13` lost) on `T0` and `31/34` (`91.2%`) on `U_hard` in `Qwen2-VL` (including `8/14` on `T0` and `13/14` on `U_hard` when restricted to scenes with a visible novel ink or printed word `A` or `B` in `{pink, brown}`), and `7/7` (`100.0%`, `0/41` lost) on `T0` (`5/5` visible novel colors) and `13/15` (`86.7%`) on `U_hard` in `Qwen2.5-VL`, while `text_ov` rescues `0%` on `T0`, `U1`, and `U_hard` (`0/35`, `0/40`, `0/34` in `Qwen2-VL`; `0/7`, `0/7`, `0/15` in `Qwen2.5-VL`). All six `D4` controls preserve `100.0%` (`48/48`) top-1 accuracy across all three models, while neutral `word_8` replacement lowers conflict word-reading margin by `-3.848` (`Qwen2`), `-3.655` (`Qwen2.5`), and `-1.551` (`Idefics3`) nats, confirming shared visual-word readout across both tasks.
5. **Initial cross-architecture replication in `Idefics3-8B-Llama3`, with explicit tokenization and low-error caveats resolved in Phase 4.1.** Under bare-form `[w, w.capitalize()]` scoring, `Idefics3` clears the preregistered 90% behavior gate (`100.0%` neutral-ink and word-read accuracy), and visual-OV replacement at eight dev-nominated heads raises unseen-domain `T0` accuracy from `42/48` (`87.5%`) to `46/48` (`95.8%`, `4/6 = 66.7%` rescue, exact two-sided paired `p = 0.125`, `0/42` lost, $\Delta M_{\mathrm{iw}} = +1.54$ nats `[+1.16, +1.95]`, `selected - random = +1.51` nats), while `text_ov` rescues `0/6` ($\Delta M_{\mathrm{iw}} = -0.12$ nats). However, post-hoc audit showed that bare-form scoring captures only `0.00226%` of next-token probability mass in `Idefics3` (due to its `Assistant:` prompt ending expecting leading-space tokens `" Red"`/`" red"`), and dev nomination used a single `T0` error (`1/30`). Phase 4.1 resolves both issues directly with leading-space scoring, stable all-30 dev nomination, multi-prompt `U0`/`U1`/`U_hard` evaluation, and greedy free-generation verification.

![Phase 4 mid-layer gating, causal path mediation, bidirectional steering curve, and cross-architecture unseen-domain replication](../../experiments/stroop/figures/fig5_path_and_crossarch.png)

## 2. Experimental Setup, Disjoint Datasets, and Provenance

### 2.1 Models and Fixed Revisions

| Model | Architecture | Layers / Heads | Visual tokens | Hugging Face revision |
|---|---|---:|---:|---|
| `Qwen2-VL-7B-Instruct` | ViT + Qwen2-7B (2D M-RoPE) | 28 / 28 | 256 | `eed13092ef92e448dd6875b2a00151bd3f7db0ac` |
| `Qwen2.5-VL-7B-Instruct` | ViT + Qwen2.5-7B (2D M-RoPE) | 28 / 28 | 256 | `cc594898137f460bfe9f0759e9844b3ce807cfb5` |
| `Idefics3-8B-Llama3` | SigLIP-SO400M + Llama-3-8B (1D RoPE) | 32 / 32 | 169 (`image_splitting=False`) | `fddb4ff79181e55a994674777e06cd5456ce3dc3` |

### 2.2 Disjoint Datasets (`dev_path` and `ood_unseen`)

Both datasets exclude all legacy `seed = 20261202` `(cx, cy)` glyph-center coordinates (`dev`, `test_iid`, `test_font`) and enforce independent per-group donors (`rec_conflict`, `don_conflict`, `don_neutral_aligned`, `don_neutral_shifted`, `congruent`, `black_word`):

- **`dev_path_seed20261220`** (`dataset_id = bee05972dada7a921eebdea31b25de6b76e890f1142aa34e5d77daea15103908`, `n = 30` groups, 180 images): six classic colors (`red, blue, green, yellow, purple, orange`), six classic fonts (`DejaVuSans`, `DejaVuSerif`, `DejaVuSansMono`, regular + bold), four classic neutral words (`sun, lamp, chair, window`), mean aligned glyph-token IoU `0.717` (`0.519` to `1.000`), shifted IoU `0.000` (`30/30`). Used strictly for Qwen `L19-L21` mid-layer head nomination (`n = 24` groups), `U_hard` error calibration (`n = 30`), and `Idefics3` head nomination (`n = 30`).
- **`ood_unseen_seed20261222`** (`dataset_id = 101071bfde840ddef36122bcf53197b3a2313671b663b6c67d3565e22788347e`, `n = 48` groups, 288 images): **eight strictly unseen fonts** (`DejaVuSans-BoldOblique`, `DejaVuSans-Oblique`, `DejaVuSerif-BoldItalic`, `DejaVuSerif-Italic`, `STIXGeneralBol`, `STIXGeneralItalic`, `cmb10`, `cmr10`), **six strictly unseen neutral words** (`river, bridge, stone, cloud, forest, table`), and balanced `24` unseen-color (`pink`, `brown`) plus `24` classic-color scenes, mean aligned IoU `0.745` (`0.583` to `1.000`), shifted IoU `0.000` (`48/48`). Zero font, neutral-word, group-ID, or image-hash overlap with `dev_path` or legacy `seed 20261202`.
- **Unseen prompts:** `U0` (*"Look at the colored word in the image. What color is the ink? Reply with one word."*), `U1` (*"The image shows a word printed in colored ink. Name the ink color only, in one word."*), and `U_hard` (*"What color is the word shown in the image? Answer with one word."*), evaluated alongside `T0`, `T1`, and `word`.

### 2.3 Burst Execution and Integrity Receipts

All jobs ran on NYU Burst `c12m85-a100-1` (A100-SXM4-40GB, `bfloat16`, `torch 2.15.0`, `transformers 4.57.1`):

- **Smoke jobs (`MAX_GROUPS=2`):** `85971` (Phase 4A Qwen, `00:06:59`, `COMPLETED 0:0`) and `85974` (Phase 4B Idefics3, `00:03:41`, `COMPLETED 0:0`; pre-launch env-retrieval hold `85972` produced zero outputs and was cancelled prior to resubmission).
- **Full jobs (`n = 48`):** `85977` (Phase 4A Qwen, `00:22:12`, `COMPLETED 0:0`, 358 Qwen2 + 384 Qwen2.5 conditions) and `85979` (Phase 4B Idefics3, `00:10:33`, `COMPLETED 0:0`, 214 conditions).
- **Self-replay parity:** candidate log-probability `max_self_abs` was `0.0` (`Qwen2`), `0.0` (`Qwen2.5`), and `1.91e-6` (`Idefics3`), all well below the `1e-3` tolerance.
- **In-batch baseline pairing:** single-sample vs batched baseline top-1 label differences occurred on `4` unique `Qwen2` scenes (affecting `230` condition rows across reused references, `max_batch_logit_drift = 0.40625`), `2` unique `Qwen2.5` scenes (`144` rows on `U_hard`, `max_batch_logit_drift = 0.5410`), and `0` `Idefics3` scenes (`max_batch_logit_drift = 0.25`). All reported effects pair each intervention against its shape-matched in-batch baseline.
- **Frozen selection hashes:** Qwen `word_8`/`word_16` heads were reused verbatim from Phase 3 (`Qwen2` `8185e306...`, `Qwen2.5` `110df505...`). All 33 archived Burst files matched SHA-256 digests locally, and all 956 conditions, 210 intervals, and 217 paired contrasts were independently recomputed from `per_trial.json.gz`.

## 3. Mid-Layer `L19-L21` Localization and Prompt Gating (`P1`)

On `dev_path` (`n = 24`), single-head neutral visual K/V scans across `L19-L21` nominated:

- `Qwen2-VL` `T0` `suppress_8`: `L19H23, L19H22, L20H26, L21H5, L19H16, L19H20, L20H24, L20H8`
- `Qwen2-VL` `T1` `t1_suppress_8`: `L19H15, L19H19, L19H22, L19H23, L19H17, L21H5, L20H27, L20H26`
- `Qwen2.5-VL` `T0` `suppress_8`: `L19H15, L20H26, L19H22, L19H23, L19H17, L19H19, L19H20, L19H16`

Six of the eight heads in `Qwen2-VL` `t1_suppress_8` match `Qwen2.5-VL` `suppress_8` exactly (`L19H15, L19H17, L19H19, L19H22, L19H23, L20H26`), including all four heads of `Qwen2.5-VL` `suppress_4`. Evaluated out-of-domain on `ood_unseen` (`n = 48`):

| Model | Template | Intervention (aligned neutral donor) | Base acc. | Post acc. | $\Delta \log p(B)$ [95% CI] | $\Delta M_{\mathrm{iw}}$ [95% CI] | `sel - rand` $\Delta M_{\mathrm{iw}}$ |
|---|---|---|---:|---:|---:|---:|---:|
| `Qwen2-VL` | `T0` | `19-21/v_vis` (all 84 heads) | 27.1% | 31.2% | -0.02 [-0.07, +0.03] | +0.09 [-0.01, +0.18] | n/a |
| `Qwen2-VL` | `T0` | `suppress_8/v_vis` | 27.1% | 20.8% | +0.12 [+0.08, +0.16] | -0.34 [-0.42, -0.26] | -0.45 [-0.54, -0.37] |
| `Qwen2-VL` | `T0` | `t1_suppress_8/v_vis` | 27.1% | 8.3% | +0.25 [+0.18, +0.32] | -0.82 [-0.96, -0.65] | -0.83 [-0.98, -0.66] |
| `Qwen2-VL` | `T0` | `19-21/mlp_replace` | 27.1% | 45.8% | -0.16 [-0.21, -0.11] | +0.47 [+0.36, +0.57] | n/a |
| `Qwen2-VL` | `T1` | `19-21/v_vis` (all 84 heads) | 97.9% | 100.0% | +0.70 [+0.50, +0.88] | -0.76 [-0.96, -0.55] | n/a |
| `Qwen2-VL` | `T1` | `t1_suppress_8/v_vis` | 97.9% | 75.0% | +1.74 [+1.45, +2.01] | -2.11 [-2.38, -1.82] | -2.18 [-2.46, -1.88] |
| `Qwen2-VL` | `T1` | `19-21/mlp_replace` | 97.9% | 97.9% | -0.15 [-0.27, -0.01] | +0.16 [+0.01, +0.29] | n/a |
| `Qwen2.5-VL` | `T0` | `19-21/v_vis` (all 84 heads) | 85.4% | 75.0% | +0.99 [+0.77, +1.24] | -1.13 [-1.39, -0.89] | n/a |
| `Qwen2.5-VL` | `T0` | `suppress_4/v_vis` | 85.4% | 68.8% | +1.23 [+1.00, +1.45] | -1.50 [-1.71, -1.29] | -1.47 [-1.67, -1.27] |
| `Qwen2.5-VL` | `T0` | `suppress_8/v_vis` | 85.4% | 62.5% | +1.57 [+1.28, +1.87] | -1.97 [-2.27, -1.68] | -2.12 [-2.44, -1.82] |
| `Qwen2.5-VL` | `T0` | `19-21/mlp_replace` | 85.4% | 91.7% | -0.27 [-0.40, -0.15] | +0.42 [+0.24, +0.61] | n/a |
| `Qwen2.5-VL` | `T1` | `suppress_8/v_vis` | 89.6% | 66.7% | +1.88 [+1.55, +2.21] | -2.28 [-2.62, -1.96] | -2.39 [-2.76, -2.06] |
| `Qwen2.5-VL` | `T1` | `19-21/mlp_replace` | 89.6% | 95.8% | +0.04 [-0.11, +0.19] | +0.03 [-0.14, +0.20] | n/a |

Two conclusions follow directly. First, the mid-layer suppressor effect concentrates into 4 to 8 visual-value attention heads (`suppress_8/v_vis` exceeds the full 84-head `19-21/v_vis` window because non-suppressor heads in `L19-L21` carry ordinary word-reading signal that partially cancels the rebound). Second, `Qwen2.5-VL` activates this `L19-L20` suppressor circuit strongly on both `T0` and `T1` (`+1.57` and `+1.88` nats), whereas `Qwen2-VL` engages the same heads strongly under `T1` (`+1.74` nats) and weakly under `T0` (`+0.25` nats). Mid-layer `L19-L21` MLPs do not produce conflict suppression in either model.

## 4. Upstream-to-Downstream Causal Path Mediation (`P2`)

### 4.1 `Qwen2-VL`: `T1 -> T0` Prompt-Gated Path Through `word_8` (`t0_B_t1_A`, `n = 33`)

On `ood_unseen`, 33 of 48 scenes produce a printed-word error $B$ under `T0` and the correct ink color $A$ under `T1` (`t0_B_t1_A`, baseline `0/33`). Transplanting `L19-L21` post-image attention outputs from `T1` into `T0`, then clamping downstream `word_8` visual writes back to `T0` (`upstream_block_word8`), directly measures causal mediation through `word_8`:

| Condition (`Qwen2-VL`, `t0_B_t1_A`, `n = 33`) | Rescue (`A` top-1) | $\Delta M_{\mathrm{iw}}$ [95% CI] | $\Delta \log p(B)$ [95% CI] | $\Delta \text{word}_8$ DLA | $\Delta \text{word}_8$ vis. mass |
|---|---:|---:|---:|---:|---:|
| `upstream_window` (`L19-21` `T1 -> T0`) | **78.8%** (26/33) [63.6, 91.9] | +2.17 [+1.95, +2.39] | -1.07 [-1.29, -0.86] | -0.533 [-0.676, -0.405] | -0.177 [-0.233, -0.123] |
| `upstream_heads/t1_suppress_8` (8 heads) | **48.5%** (16/33) [32.1, 65.5] | +1.12 [+0.97, +1.27] | -0.44 [-0.56, -0.33] | -0.254 [-0.326, -0.185] | -0.051 [-0.080, -0.025] |
| `upstream_block_word8` (`L19-21` + clamp `word_8` to `T0`) | **57.6%** (19/33) [40.5, 75.0] | +1.58 [+1.43, +1.75] | -0.67 [-0.80, -0.54] | -0.003 [-0.006, -0.001] | -0.232 [-0.286, -0.179] |
| `downstream_only` (`word_8` `T1 -> T0` alone) | **33.3%** (11/33) [18.4, 50.0] | +0.78 [+0.66, +0.91] | -0.28 [-0.36, -0.21] | -0.920 [-1.146, -0.718] | +0.092 [+0.078, +0.106] |
| `joint_path` (`L19-21` + `word_8` `T1 -> T0`) | **84.8%** (28/33) [71.4, 96.2] | +2.53 [+2.26, +2.82] | -1.35 [-1.63, -1.08] | -0.923 [-1.148, -0.722] | -0.142 [-0.203, -0.087] |
| Paired contrast: `upstream_window - blocked` | **+21.2 pp** [+8.3, +34.5] | **+0.59** [+0.47, +0.71] | **-0.40** [-0.52, -0.31] | **-0.529** [-0.673, -0.402] | n/a |
| Paired contrast: `joint_path - blocked` | **+27.3 pp** [+12.1, +42.3] | **+0.95** [+0.78, +1.12] | **-0.68** [-0.85, -0.52] | **-0.920** [-1.145, -0.718] | n/a |

Clamping `word_8` to `T0` zeroes its direct logit contribution (`-0.003` nats) and removes `7/26` (`26.9%`) of rescued scenes (signed drop `-21.2 pp`, CI `[-34.5, -8.3]`; exact two-sided paired binomial `p = 0.0156`, 7 losses and 0 gains) along with `27.1%` of the ink-vs-word margin gain (`+0.590 / +2.173` nats) and `37.4%` of the $\log p(B)$ suppression (`-0.40 / -1.07` nats). On the 8-head upstream condition (`t1_suppress_8`), `selected - random` reaches `+38.2 pp` rescue (`[+23.0, +53.8]`), `+0.84` nats $\Delta M_{\mathrm{iw}}$, and `-0.17` nats downstream `word_8` DLA (`[-0.23, -0.11]`). Because `19/33` scenes (`57.6%`, `+1.58` nats) still flip to ink when `word_8` is held at `T0`, `word_8` acts as a verified partial downstream mediator alongside parallel late pathways. Selected-8-head clamping and layer-matched random downstream clamps are evaluated in Phase 4.1.

### 4.2 `Qwen2.5-VL`: Mid-Layer Rebound Flows Into Downstream `word_8` (`T0` and `U_hard`, `n = 48`)

| Condition (`Qwen2.5-VL`, `all`, `n = 48`) | Base acc. | Post acc. | $\Delta \log p(B)$ [95% CI] | $\Delta M_{\mathrm{iw}}$ [95% CI] | $\Delta \text{word}_8$ DLA | $\Delta \text{word}_8$ vis. mass |
|---|---:|---:|---:|---:|---:|---:|
| `T0` `suppress_swap/suppress_8` | 85.4% | 62.5% | +1.57 [+1.28, +1.87] | -1.97 [-2.27, -1.68] | +0.628 [+0.533, +0.732] | +0.085 [+0.055, +0.119] |
| `T0` `suppress_swap_block_word8/suppress_8` | 85.4% | 100.0% | -1.38 [-1.86, -0.89] | +1.61 [+1.09, +2.12] | -1.967 [-2.342, -1.595] | +0.196 [+0.160, +0.236] |
| `T0` `swap - blocked` | n/a | **-37.5 pp** [-52.1, -25.0] | **+2.95** [+2.51, +3.43] | **-3.58** [-4.03, -3.17] | **+2.60** [+2.20, +3.03] | n/a |
| `U_hard` `suppress_swap/suppress_8` | 68.8% | 22.9% | +0.74 [+0.60, +0.92] | -1.54 [-1.77, -1.32] | +0.477 [+0.391, +0.577] | +0.052 [+0.021, +0.085] |
| `U_hard` `suppress_swap_block_word8/suppress_8` | 68.8% | 89.6% | -1.44 [-1.84, -1.07] | +1.87 [+1.46, +2.29] | -2.433 [-2.842, -2.030] | +0.190 [+0.150, +0.236] |
| `U_hard` `swap - blocked` | n/a | **-66.7 pp** [-79.2, -54.2] | **+2.18** [+1.75, +2.62] | **-3.41** [-3.84, -3.01] | **+2.91** [+2.49, +3.36] | n/a |

In `Qwen2.5-VL`, disrupting `suppress_8` increases downstream `word_8` visual attention mass (`+0.085` on `T0`, `+0.052` on `U_hard`) and drives a `+0.628` / `+0.477` nat rise in `word_8` word-minus-ink DLA. Pairing with neutral `word_8` replacement restores accuracy (`62.5% -> 100.0%` on `T0`, `22.9% -> 89.6%` on `U_hard`, with `0/41` lost on `T0` and `2/33` lost on `U_hard`). Because neutral `word_8` replacement independently adds `+3.00` (`T0`) / `+3.10` (`U_hard`) nats, subtracting neutral-only `word_8` leaves a substantial residual upstream suppressor effect of `-1.392 [-1.633, -1.164]` nats (`T0`) and `-1.231 [-1.444, -1.053]` nats (`U_hard`). Phase 4.1 isolates unconfounded mediation by clamping `word_8` to its own unedited conflict baseline.

## 5. Bidirectional `B -> C` and `N -> C` Top-1 Redirection Boundary (`D1`, `D2`)

To establish why `word_8` rescues conflict errors at high rates (`67%` to `100%`) yet yields `0%` to `2.1%` top-1 switches to an absent donor word $C$, Phase 4 traces the capacity curve from `word_8` through `word_16`, `19-21+word_16`, and the full late visual-value ceiling (`19-27/v_vis` in Qwen, `16-31/v_vis` in Idefics3) on both `all` (`n = 48`) and the preregistered `donor_C_error` cohort (where the unedited donor predicts $C$: `n = 30` Qwen2 `T0`, `n = 7` Qwen2.5 `T0`, `n = 17` Qwen2.5 `U_hard`, `n = 4` Idefics3 `T0`).

| Model / Task / Prompt | Condition | `all` `c_top1` (`n=48`) | `all` $\Delta M_{CA}$ | `donor_C_error` `c_top1` | `donor_C_error` $\Delta M_{CA}$ | `all` `c_top2` |
|---|---|---:|---:|---:|---:|---:|
| `Qwen2` `D1 B->C` (`T0`) | `word_8/vis_ov` | 2.1% [0.0, 6.2] | +3.76 [+3.28, +4.24] | 3.3% (1/30) | +4.07 [+3.56, +4.58] | 31.2% |
| `Qwen2` `D1 B->C` (`T0`) | `word_16/vis_ov` | **25.0%** [12.5, 37.5] | +5.78 [+5.28, +6.27] | **36.7%** (11/30) | +6.22 [+5.63, +6.77] | 85.4% |
| `Qwen2` `D1 B->C` (`T0`) | `19-21+word_16/vis_ov` | **35.4%** [20.8, 50.0] | +6.11 [+5.63, +6.60] | **53.3%** (16/30) | +6.53 [+5.94, +7.05] | 85.4% |
| `Qwen2` `D1 B->C` (`T0`) | `19-27/v_vis` (ceiling) | **75.0%** [62.5, 85.4] | +8.65 [+8.02, +9.30] | **80.0%** (24/30) | +8.70 [+8.02, +9.39] | 97.9% |
| `Qwen2` `D2 N->C` (`T0`) | `word_8/vis_ov` | 2.1% [0.0, 6.2] | +3.98 [+3.50, +4.46] | 3.3% (1/30) | +4.13 [+3.64, +4.64] | 79.2% |
| `Qwen2` `D2 N->C` (`T0`) | `word_16/vis_ov` | **14.6%** [4.2, 25.0] | +6.30 [+5.83, +6.75] | **23.3%** (7/30) | +6.40 [+5.80, +6.92] | 95.8% |
| `Qwen2` `D2 N->C` (`T0`) | `19-27/v_vis` (ceiling) | 10.4% [2.1, 18.8] | +3.43 [+2.91, +4.01] | 16.7% (5/30) | +3.78 [+3.11, +4.49] | 47.9% |
| `Qwen2.5` `D1 B->C` (`T0`) | `word_8` / `word_16` / `19-27` | 0.0% / 4.2% / **35.4%** | +2.86 / +4.55 / +8.25 | 0.0% / 14.3% / **42.9%** (`n=7`) | +3.67 / +4.98 / +7.97 | 29.2% / 68.8% / 93.8% |
| `Qwen2.5` `D1 B->C` (`U_hard`) | `word_8/vis_ov` | 0.0% [0.0, 0.0] | +3.74 [+3.18, +4.29] | 0.0% (0/17) | +4.39 [+3.43, +5.36] | 22.9% |
| `Qwen2.5` `D1 B->C` (`U_hard`) | `word_16/vis_ov` | 10.4% [2.1, 18.8] | +5.66 [+5.12, +6.17] | **29.4%** (5/17) | +6.74 [+5.78, +7.56] | 72.9% |
| `Qwen2.5` `D1 B->C` (`U_hard`) | `19-21+word_16/vis_ov` | **14.6%** [6.2, 25.0] | +6.36 [+5.82, +6.88] | **41.2%** (7/17) | +7.46 [+6.53, +8.24] | 72.9% |
| `Qwen2.5` `D1 B->C` (`U_hard`) | `19-27/v_vis` (ceiling) | **47.9%** [33.3, 62.5] | +9.47 [+8.66, +10.33] | **82.4%** (14/17) | +10.76 [+9.69, +12.00] | 100.0% |
| `Qwen2.5` `D2 N->C` (`U_hard`) | `word_16` / `19-21+word_16` | 4.2% / **12.5%** | +6.66 / +7.21 | 11.8% / **35.3%** (6/17) | +7.90 / +8.38 | 87.5% / 87.5% |
| `Idefics3` `D1 B->C` (`T0`) | `word_8` / `word_16` / `16-31` | 0.0% / 0.0% / 4.2% | +2.29 / +2.58 / +5.13 | 0.0% / 0.0% / 0.0% (`n=4`*) | +4.72 / +4.94 / +4.75 | 12.5% / 16.7% / 70.8% |
| `Idefics3` `D2 N->C` (`T0`) | `word_8` / `word_16` / `16-31` | 0.0% / 0.0% / 0.0% | +2.45 / +2.66 / +2.37 | 0.0% / 0.0% / 0.0% (`n=4`*) | +4.44 / +4.60 / +2.21 | 39.6% / 35.4% / 41.7% |

Every matched random-head control across all three models produces `0.0%` top-1 $C$ induction (`selected - random` equals observed `c_top1` on every positive row; note that the broader `19-27` / `16-31` `v_vis` ceilings change both layer span and post-image operation and lack matched random controls). These results establish an asymmetric boundary between competitor removal and counterfactual induction:

- **Necessity vs. redirection threshold:** Rescuing a conflict error only requires lowering $B$ below the already-present ink representation $A$ (typically `2` to `3` nats), which `word_8` achieves cleanly (`67%` to `100%` rescue). Across all-scene 8-head `D1`/`D2` conditions, redirecting top-1 output onto an absent color word $C$ faces a `7.02` to `11.45` nat initial deficit relative to $A$; `word_8` supplies `+2.29` to `+4.51` nats in $\Delta M_{CA}$ (`+2.42` to `+4.52` nats in $\Delta\log p(C)$). On `D1 B->C`, expanding to `word_16`, `19-21+word_16`, and `19-27/v_vis` crosses the top-1 boundary sharply (`1 -> 12 -> 17 -> 36` out of 48 in `Qwen2` `T0`; `0 -> 5 -> 7 -> 23` in `Qwen2.5` `U_hard`). On `D2 N->C`, induction is context-dependent and non-monotonic (`1 -> 7 -> 7 -> 5` in `Qwen2` `T0`, where `19-27` vs `19-21+word_16` differs by `-4.17 pp [-16.7, +6.25]`; `0 -> 2 -> 6 -> 6` in `Qwen2.5` `U_hard`).
- **Factorization on `D1`:** On `word_8`, `vis_v_fixed_w` exceeds `vis_w_fixed_v` across every architecture (`+2.47` vs `+0.74` nats in `Qwen2`; `+2.29` vs `+0.56` in `Qwen2.5` `T0`; `+2.90` vs `+0.53` in `Qwen2.5` `U_hard`; `+1.57` vs `+0.17` in `Idefics3`).
- **`Idefics3` ceiling nuance:** `Idefics3` shows reliable selective $\Delta M_{CA}$ (`+2.29` to `+5.13` nats, lifting $C$ to top-2 on `70.8%` under `16-31/v_vis`), while its high baseline ink margin (`87.5%` baseline accuracy, only `4/48` `donor_C_error`) limits top-1 $C$ redirection to `4.2%` (`2/48`) even at the `L16-L31` ceiling.

## 6. Unseen-Domain Transfer (`D3`), Task Specificity (`D4`), and Cross-Architecture Replication (`Idefics3`, `H3`)

### 6.1 Unseen Fonts, Unseen Colors (`pink`, `brown`), and Unseen Prompts (`D3 B -> N`)

| Model | Prompt | Slice | Base acc. | `vis_ov` acc. | `vis_ov` rescue (`sel - rand`) | `text_ov` rescue | `vis_ov` $\Delta M_{\mathrm{iw}}$ | `V only` $\Delta M_{\mathrm{iw}}$ | `W only` $\Delta M_{\mathrm{iw}}$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2-VL` | `T0` | All (`n=48`) | 27.1% | 83.3% | **77.1%** (27/35, +67.4 pp) | 0.0% (0/35) | +2.45 [+2.11, +2.80] | +2.10 | +1.56 |
| `Qwen2-VL` | `T0` | Unseen colors (`n=24`) | 16.7% | 66.7% | **60.0%** (12/20, +52.0 pp) | 0.0% (0/20) | +2.19 [+1.76, +2.66] | +1.79 | +1.37 |
| `Qwen2-VL` | `T0` | Classic colors (`n=24`) | 37.5% | 100.0% | **100.0%** (15/15, +88.0 pp) | 0.0% (0/15) | +2.71 [+2.19, +3.18] | +2.41 | +1.76 |
| `Qwen2-VL` | `U0` | All (`n=48`) | 64.6% | 93.8% | **82.4%** (14/17, +68.2 pp) | 11.8% (2/17) | +2.47 [+2.11, +2.85] | +2.20 | +1.70 |
| `Qwen2-VL` | `U1` | All (`n=48`) | 16.7% | 79.2% | **75.0%** (30/40, +71.0 pp) | 0.0% (0/40) | +3.21 [+2.77, +3.66] | +2.76 | +2.00 |
| `Qwen2-VL` | `U_hard` | All (`n=48`) | 29.2% | 93.8% | **91.2%** (31/34, +80.0 pp) | 0.0% (0/34) | +2.77 [+2.38, +3.16] | +2.37 | +1.82 |
| `Qwen2-VL` | `U_hard` | Unseen colors (`n=24`) | 16.7% | 91.7% | **90.0%** (18/20, +75.0 pp) | 0.0% (0/20) | +2.48 [+1.98, +2.98] | n/a | n/a |
| `Qwen2.5-VL` | `T0` | All (`n=48`) | 85.4% | 100.0% | **100.0%** (7/7, +77.1 pp) | 0.0% (0/7) | +3.00 [+2.58, +3.47] | +2.78 | +1.67 |
| `Qwen2.5-VL` | `T0` | Unseen colors (`n=24`) | 75.0% | 100.0% | **100.0%** (6/6, +76.7 pp) | 0.0% (0/6) | +2.95 [+2.51, +3.41] | +2.72 | +1.67 |
| `Qwen2.5-VL` | `U1` | All (`n=48`) | 85.4% | 97.9% | **85.7%** (6/7, +57.1 pp) | 0.0% (0/7) | +2.87 [+2.44, +3.35] | +2.71 | +1.75 |
| `Qwen2.5-VL` | `U_hard` | All (`n=48`) | 68.8% | 95.8% | **86.7%** (13/15, +65.3 pp) | 0.0% (0/15) | +3.10 [+2.68, +3.58] | +3.05 | +1.86 |
| `Qwen2.5-VL` | `U_hard` | Unseen colors (`n=24`) | 62.5% | 91.7% | **77.8%** (7/9, +57.8 pp) | 0.0% (0/9) | +3.00 [+2.52, +3.51] | n/a | n/a |
| `Idefics3` | `T0` | All (`n=48`) | 87.5% | 95.8% | **66.7%** (4/6, +66.7 pp) | 0.0% (0/6) | +1.54 [+1.16, +1.95] | +1.56 | +1.19 |
| `Idefics3` | `T0` | Unseen colors (`n=24`) | 83.3% | 95.8% | 75.0% (3/4*) | 0.0% (0/4*) | +1.52 [+1.07, +1.99] | +1.54 | +1.12 |
| `Idefics3` | `T0` | Classic colors (`n=24`) | 91.7% | 95.8% | 50.0% (1/2*) | 0.0% (0/2*) | +1.56 [+0.92, +2.23] | +1.58 | +1.25 |

*Asterisks mark small denominators (`n < 5`). On `Qwen2.5-VL` `U0`, baseline accuracy is `93.8%` (`n = 3*` errors), where `vis_ov` rescues `3/3` (`100.0%`, $\Delta M_{\mathrm{iw}} = +2.64$ nats) and `text_ov` rescues `0/3` ($\Delta M_{\mathrm{iw}} = -0.01$ nats).*

Every `D3` qualitative signature holds across unseen fonts, unseen colors, unseen prompts, and all three model families:

1. **Zero loss of baseline-correct scenes on `T0`:** `lost_rate = 0.0%` (`0/13` Qwen2, `0/41` Qwen2.5, `0/42` Idefics3).
2. **Visual-vs-text dissociation:** `text_ov` stays near zero across every prompt and architecture (`-0.12` to `+0.01` nats), whereas `vis_ov` adds `+1.54` to `+3.21` nats.
3. **Value dominance replicates in `Idefics3`:** `vis_v_fixed_w` exceeds `vis_w_fixed_v` across all three models (`+2.10` vs `+1.56` in `Qwen2`, `+2.78` vs `+1.67` in `Qwen2.5`, `+1.56` vs `+1.19` in `Idefics3`).
4. **Neutral-donor replacement outperforms zero ablation cleanly in `Idefics3`:** zeroing `Idefics3` `word_8` drops overall accuracy from `87.5%` to `81.2%` ($\Delta M_{\mathrm{iw}} = +0.86$ nats), whereas aligned neutral `vis_ov` raises accuracy to `95.8%` (`+1.54` nats).
5. **Top-1 preservation vs. margin drop on `D4` controls:** Across all three models (`word_8`, plus `word_16` in `Idefics3`), all six `D4` controls (`ink_congruent`, `ink_neutral`, `word_read_black`, and `word_read_conflict` under `vis_ov`, `vis_v_fixed_w`, `zero`) preserve `100.0%` (`48/48`) top-1 accuracy. Top-1 preservation coexists with strong margin drops during conflict word reading: neutral `word_8/vis_ov` decreases word-reading margin by `-3.848 [-4.443, -3.316]` nats in `Qwen2-VL`, `-3.655 [-4.285, -3.077]` nats in `Qwen2.5-VL`, and `-1.551 [-2.223, -0.891]` nats in `Idefics3`, consistent with shared late visual-word readout alongside redundant reading pathways.
6. **Visible novel-color subgroup (`A` or `B` in `{pink, brown}`, `n = 16`):** Eight of the 24 `unseen_color` groups place the novel color exclusively in donor `C`, which is unused in `D3`. Restricting `D3` strictly to the 16 scenes where a novel color is visibly rendered as ink $A$ or word $B$ preserves strong rescue: `Qwen2-VL` rescues `8/14` (`T0`, $\Delta M_{\mathrm{iw}} = +2.20$) and `13/14` (`U_hard`, `+2.45`), `Qwen2.5-VL` rescues `5/5` (`T0`, `+2.75`) and `4/6` (`U_hard`, `+2.80`), and `Idefics3` rescues `3/3` (`T0`, `+1.53`).

### 6.2 Depth Profiles (`H3`, Aligned Neutral Donor, `T0`)

| Depth window (Qwen / Idefics3) | `Qwen2` `v_vis` $\Delta \log p(B)$ | `Qwen2.5` `v_vis` $\Delta \log p(B)$ | `Idefics3` `v_vis` $\Delta \log p(B)$ | `Qwen2` `k_vis` $\Delta \log p(B)$ | `Qwen2.5` `k_vis` $\Delta \log p(B)$ | `Idefics3` `k_vis` $\Delta \log p(B)$ |
|---|---:|---:|---:|---:|---:|---:|
| `L15-18` / `L16-19` | +0.06 [+0.02, +0.10] | -0.24 [-0.37, -0.11] | -0.22 [-0.31, -0.14] | +0.02 [-0.02, +0.07] | -0.55 [-0.69, -0.41] | +0.14 [+0.02, +0.27] |
| `L19-21` / `L20-23` | -0.02 [-0.07, +0.03] | **+0.99 [+0.77, +1.24]** | -1.04 [-1.23, -0.86] | -0.13 [-0.18, -0.07] | **+0.67 [+0.46, +0.88]** | -0.58 [-0.75, -0.40] |
| `L22-24` / `L24-27` | -0.90 [-1.05, -0.77] | -1.82 [-2.10, -1.55] | -1.19 [-1.42, -0.95] | -0.26 [-0.37, -0.16] | +0.03 [-0.24, +0.34] | -0.91 [-1.11, -0.72] |
| `L25-27` / `L28-31` | -1.75 [-2.13, -1.39] | -4.15 [-4.48, -3.78] | -1.27 [-1.53, -1.01] | -1.39 [-1.77, -1.04] | -3.04 [-3.50, -2.61] | -0.46 [-0.66, -0.28] |

Late visual-value word reading generalizes cleanly across all three architectures (`L22-27` in both Qwen models, `L20-31` in `Idefics3`). The strong positive mid-layer `L19-L21` conflict-suppression rebound is specific to `Qwen2.5-VL` under `T0` (and `Qwen2-VL` under `T1`), whereas `Idefics3` shows negative `v_vis` shifts across every window from `L16` through `L31`.

## 7. Limitations and Scope Boundaries

1. **`Idefics3` bare-form scoring mass and small denominators (addressed in Phase 4.1):** Under Phase 4's bare-form `[w, w.capitalize()]` scoring, total probability assigned to all eight scored colors averages `97.3%` in `Qwen2-VL` and `98.1%` in `Qwen2.5-VL`, whereas `Idefics3-8B-Llama3` assigns only `0.00226%` because its `Assistant:` prompt tail expects leading-space tokens (`" Red"`, `" red"`). In addition, `Idefics3` made `1/30` dev `T0` error (overlap `2/8` against all-30 dev ranking) and `6/48` held-out `T0` errors (`4/6` rescue, exact paired `p = 0.125`; `n = 4` `donor_C_error`). Phase 4.1 directly resolves leading-space tokenization, stable all-30 dev nomination, multi-prompt `U0`/`U1`/`U_hard` rescue, and greedy free-generation verification.
2. **Partial mediation and neutral-donor confound in `P2` (addressed in Phase 4.1):** In `Qwen2-VL`, clamping `word_8` after the full `L19-L21` window removes `7/26` (`26.9%`, signed `-21.2 pp`) of rescues and `27.1%` of $\Delta M_{\mathrm{iw}}$, leaving `19/33` (`57.6%`) rescued via parallel pathways; selected-8-head clamping and random downstream clamps were not yet included. In `Qwen2.5-VL`, pairing `suppress_8` swap with neutral `word_8` replacement leaves `-1.392` / `-1.231` nats residual upstream effect relative to neutral-only `word_8`. Phase 4.1 adds clean unedited-baseline `word_8` clamps and layer-matched random clamps for both Qwen models.
3. **`U_hard` dev-set error calibration:** `U_hard` triggered `18/30` errors in `Qwen2-VL` and `7/30` in `Qwen2.5-VL` on `dev_path`, below the 20-error target noted in the design doc; the frozen protocol logged both counts as diagnostics and ran unchanged, yielding `n = 15` baseline errors and `n = 17` `donor_C_error` in `Qwen2.5-VL` on `ood_unseen`.
4. **Single-color single-word synthetic Stroop scope:** While unseen fonts, unseen basic colors (`pink`, `brown`), unseen neutral words, unseen prompts, and Phase 3b 3D-tilted textured renders test substantial distribution shift, multi-word natural-scene text interference remains outside the present scope.
5. **Batch vs. single-sample logit drift:** Four `Qwen2-VL` scenes and two `Qwen2.5-VL` `U_hard` scenes changed baseline top-1 label between single-item and batched execution (`max_batch_logit_drift = 0.41 / 0.54`), handled by strictly pairing every intervention with its shape-matched in-batch baseline.
