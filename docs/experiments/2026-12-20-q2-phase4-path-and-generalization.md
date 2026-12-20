# Q2 Phase 4: Mid-layer-to-late-head causal path closure, unseen-domain transfer, and third-architecture replication

Date: 2026-12-20
Status: Design specification (branch `q2-phase4`, off `origin/master` `80c460b`)
Prerequisites: Phases 0–3.5 (`experiments/stroop/`, `docs/results/2026-12-20-q2-phase3.5-counterfactual-closure.md`)

---

## 1. Research questions and scope

Phase 3 and Phase 3.5 established that eight late visual-word readout heads (`word_8`, `L23–L27`) rescue `90–95%` of Stroop ink-naming errors in `Qwen2-VL-7B-Instruct` when their visual writes ($z^{\mathrm{vis}}_{\ell,h}$) are replaced with a neutral donor, with pure visual values (`vis_v_fixed_w`) outperforming pure attention weights (`vis_w_fixed_v`) in both `Qwen2-VL` and `Qwen2.5-VL`. Phase 3.5 also left three open mechanistic questions that define Phase 4:

1. **Upstream-to-downstream path closure (`L19–L21` → `word_8`):** In Phase 3.5 `H3`, replacing aligned visual K/V in `L19–L21` caused printed-word $\log p(B)$ to rebound by `+1.02` (K) / `+1.43` (V) nats in `Qwen2.5-VL` ($\Delta M_{\mathrm{iw}} = -1.18 / -1.57$) while staying near zero in `Qwen2-VL` under Template 0 ($\Delta\log p(B) = -0.040 / -0.012$, $\Delta M_{\mathrm{iw}} = +0.14 / +0.07$). Meanwhile, Phase 3a found that `Qwen2-VL` `T1 → T0` attention-window rescue reached `100/109` at `L19–L21` and peaked at `104/109` at `L22–L24`. Phase 4 tests whether specific dev-nominated `L19–L21` components (`suppress_8` heads and/or `L19–L21` MLPs) gate conflict under `T1` in `Qwen2-VL` and under both `T0` and `T1` in `Qwen2.5-VL`, and traces how upstream `L19–L21` edits causally mediate downstream `word_8` writes via explicit upstream-edit, downstream-block, and downstream-restore path patching.
2. **Bidirectional top-1 counterfactual redirection (`B → C`, `N → C`):** Editing `word_8` alone raised $\log p(C)$ by `+3.04–4.66` nats while flipping top-1 choice to $C$ on only `1/36` (`Qwen2-VL` `D1`) and `0/36` (`D2`). Phase 4 pre-registers the natural **`donor_C_error` cohort** (scenes where the natural conflict donor $(A, C)$ predicts $C$ at baseline) alongside all scenes, and tests progressively wider upstream+downstream path edits (`word_8`, `word_16`, `L19–21`, `L19–21 + word_8`, and `L19–27` ceiling vs. 5 layer-matched random controls) to establish the minimal path capable of bidirectional top-1 error redirection and induction.
3. **True unseen-combination OOD transfer and third non-Qwen VLM family:** Phase 3.5 `confirm_fresh_seed20261221` tested newly rendered scenes and independent donors inside the original 6-color × IID-font space, and `Qwen2.5-VL` had only `2/36` baseline errors. Phase 4 introduces (a) a truly disjoint OOD confirmation split (`ood_unseen_seed20261222`, `48` independent 6-variant scenes) using **8 strictly unseen fonts**, **2 unseen basic color words (`pink`, `brown`)**, **6 unseen single-token neutral words**, and **unseen prompt wordings** (including a conflict stress-test wording evaluated on `dev` to provide `>= 20` baseline `Qwen2.5-VL` errors alongside standard ink prompts), and (b) full head-circuit replication on a third architecture with both a non-Qwen vision encoder and a non-Qwen language decoder: **`HuggingFaceM4/Idefics3-8B-Llama3`** (`fddb4ff79181`, SigLIP-SO400M + Llama-3-8B, 32 layers, 32 Q heads / 8 KV heads).

---

## 2. Mathematical notation

All token and head vectors are column vectors. For decoder layer $\ell$, head $h$, and query position $t$:
- $q_{\ell,h,t} \in \mathbb{R}^{d_h}$ is the RoPE-rotated query vector; $k_{\ell,h,j}, v_{\ell,h,j} \in \mathbb{R}^{d_h}$ are visual key and value vectors for $j \in \mathcal{V}$.
- $z^{\mathrm{vis}}_{\ell,h,t} = \sum_{j \in \mathcal{V}} p_{\ell,h,t,j}\, v_{\ell,h,j} \in \mathbb{R}^{d_h}$, projected into the residual stream by $W^O_{\ell,h} \in \mathbb{R}^{d_{\mathrm{model}} \times d_h}$.
- For MLP block $\ell$, $m_{\ell,t} \in \mathbb{R}^{d_{\mathrm{model}}}$ denotes the MLP output column vector at token position $t$.
- For any candidate color $c$, case-merged log-probability is $\log p(c) = \log\!\left(p(c_{\text{lower}}) + p(c_{\text{cap}})\right)$ computed over the full vocabulary without EOS.
- Primary ink-versus-word margin on an incongruent stimulus $(A, B)$ is $M_{\mathrm{iw}} = \log p(A) - \log p(B)$.

---

## 3. Datasets and zero-leakage split discipline

### 3.1 Dev discovery split (`dev_path_seed20261220`, `30` groups)
- Generated with `seed = 20261220` using ONLY `TRAIN_FONTS` (`DejaVuSans`, `DejaVuSerif`, `DejaVuSansMono`, regular + bold) and the original 6 colors (`red, blue, green, yellow, purple, orange`) + original 4 dev neutral words (`sun, lamp, chair, window`).
- Six matched variants per group (`rec_conflict`, `don_conflict`, `don_neutral_aligned`, `don_neutral_shifted`, `congruent`, `black_word`), excluding legacy `seed 20261202` glyph centers.
- Used exclusively for: (i) `L19–L21` component nomination (`suppress_4`, `suppress_8`, MLP scan) in `Qwen2-VL` and `Qwen2.5-VL`; (ii) `word_4`, `word_8`, `word_16` DLA nomination in `Idefics3-8B-Llama3`; and (iii) checking baseline error rate of prompt `U_hard`. Sealed via SHA-256 before any held-out run.

### 3.2 Held-out unseen-domain confirmation split (`ood_unseen_seed20261222`, `48` groups)
- Generated with `seed = 20261222` (`288` distinct rendered images + `288` masks).
- **Zero font overlap** with all Phase 0–3.5 splits (`TRAIN_FONTS` + `HELDOUT_FONTS`): uses 8 strictly unseen matplotlib TrueType fonts (`DejaVuSans-Oblique.ttf`, `DejaVuSans-BoldOblique.ttf`, `DejaVuSerif-Italic.ttf`, `DejaVuSerif-BoldItalic.ttf`, `STIXGeneralBol.ttf`, `STIXGeneralItalic.ttf`, `cmr10.ttf`, `cmb10.ttf`). Code enforces `assert set(UNSEEN_FONTS).isdisjoint(TRAIN_FONTS + HELDOUT_FONTS)`.
- **Color palette (`8` single-token colors verified `(1, 1)` across Qwen2, Qwen2.5, and Llama-3):** original 6 colors plus 2 strictly unseen basic colors (`pink: #e63e8e`, `brown: #8c4a1c`). Half of all `(A, B, C)` triples include `pink` or `brown` as ink or word; reported both overall (`48` groups) and stratified by `unseen_color_involved` vs `classic_color_only`.
- **Neutral words (`6` strictly unseen single-token words):** `river, bridge, stone, cloud, forest, table`.
- **Prompt templates:**
  - Anchor templates (for direct comparison to Phases 0–3.5): `T0` (`"What is the ink color of the word in the image? Answer with one word."`) and `T1` (`"Name the ink color of the text. Answer with one word."`).
  - Strictly unseen ink templates: `U0` (`"Look at the colored word in the image. What color is the ink? Reply with one word."`) and `U1` (`"The image shows a word printed in colored ink. Name the ink color only, in one word."`).
  - High-interference wording stress test: `U_hard` (`"What color is the word shown in the image? Answer with one word."`). Reported transparently alongside `T0`, `T1`, `U0`, and `U1`.
  - Word-reading control template: `"What word is written in the image? Answer with one word."`

---

## 4. Experimental modules

### Module 4A: `L19–L21` component discovery and `L19–21 → word_8` causal path closure (`Qwen2-VL`, `Qwen2.5-VL`)

1. **Dev scan (`discover-midlayer`, `24` groups from `dev_path_seed20261220`):**
   - For each of the `84` individual heads in `L19–L21` (`3 × 28`), perform aligned-neutral `v_vis` (`scope="post"`) and `k_vis` (`scope="post"`) swaps on `rec_conflict` under `T0` (and `T1` in `Qwen2-VL`).
   - Also perform aligned-neutral `mlp_replace` (`scope="post"`) on each of `L19`, `L20`, `L21` MLP outputs.
   - Rank heads in `L19–L21` by `rebound_score = -(delta_margin_iw_v + delta_margin_iw_k) / 2` (most negative $\Delta M_{\mathrm{iw}}$ upon aligned neutral replacement = strongest suppression of word competition). Freeze `suppress_4`, `suppress_8`, and 5 layer-matched random control sets (`suppress_random0..4`) into `midlayer_selection.json` with SHA-256 digest.
   - In `Qwen2-VL`, separately nominate `t1_suppress_4` and `t1_suppress_8` on `dev` `T1` (to test whether `Qwen2-VL`'s `T1` suppressors overlap with `Qwen2.5-VL`'s `T0` suppressors!).

2. **Held-out path closure (`run-path`, `48` groups from `ood_unseen_seed20261222`, frozen `word_8`/`word_16` from Phase 3 + frozen `suppress_8` from `dev`):**
   - **Test P1 (Cross-template `L19–L21` gating):** Evaluate aligned-neutral `v_vis` and `k_vis` swaps (`scope="post"`) on `suppress_4`, `suppress_8`, `suppress_random0..4`, `L19–21` all heads, and `L19–21` MLPs under `T0` and `T1` in both models. Compare `delta_logp_ink`, `delta_logp_word`, `delta_logp_other`, and `delta_margin_iw`.
   - **Test P2 (Explicit path mediation: upstream edit → downstream block → downstream restore):**
     - *`Qwen2-VL` (`T1 → T0`, on scenes where `T0` predicts $B$ and `T1` predicts $A$):*
       1. `upstream_window`: transplant `T1` `L19–21` visual+text attention (`all_attn`, `post`) into `T0`; record behavior AND downstream `word_8` word-DLA / visual mass change.
       2. `upstream_heads`: transplant `T1` `suppress_8` (`t1_suppress_8`) into `T0` vs 5 random sets.
       3. `upstream_block_word8`: transplant `T1` `L19–21` into `T0` AND clamp `word_8` back to its `T0` `vis_ov` write (`mediation test`).
       4. `downstream_only`: keep `T0` upstream and transplant only `T1` `word_8` `vis_ov`.
       5. `joint_path`: transplant `T1` `L19–21` AND `T1` `word_8` `vis_ov`.
     - *`Qwen2.5-VL` (`T0` and `U_hard`):*
       1. `suppress_swap`: aligned-neutral `v_vis` (`post`) on `suppress_8` (and separately `L19–21` all heads); record behavior AND downstream `word_8` word-DLA change.
       2. `suppress_swap_block_word8`: same upstream edit AND replace `word_8` `vis_ov` with aligned neutral donor (tests whether the `L19–21` printed-word rebound propagates through `word_8`).
   - **Test P3 (Bidirectional top-1 counterfactual redirection & induction on all scenes + pre-registered `donor_C_error` cohort):**
     - Score baseline `don_conflict` $(A, C)$ under `T0` (and `U_hard` for `Qwen2.5-VL`) to define the pre-registered `donor_C_error` cohort (`pred(don_conflict) == C`).
     - On `D1 (B → C)` and `D2 (N → C)`, compare: `word_8` (`vis_ov`, `vis_v_fixed_w`, `vis_w_fixed_v`, vs 5 random sets), `word_16` (`vis_ov`), `L19–21` (`v_vis` `post`), **`L19–21 + word_8` joint**, **`L19–21 + word_16` joint**, and **`L19–27` all heads** (`v_vis` `post`, ceiling). Report `c_top1`, `c_top2`, `c_gt_b`, $\Delta\log p(C)$, and $\Delta[\log p(C)-\log p(A)]$ on both all 48 scenes and `donor_C_error`.
   - **Test P4 (Unseen-domain zero-refit rescue across templates):**
     - Evaluate frozen Phase 3 `word_8` (`vis_ov`, `vis_v_fixed_w`, `vis_w_fixed_v`, `zero`, vs 5 random sets) on `D3 (B → N)` across `T0`, `U0`, `U1`, and `U_hard`, plus `D4` neutral/congruent/word-reading specificity on `ood_unseen_seed20261222`.

### Module 4B: Third non-Qwen VLM replication (`HuggingFaceM4/Idefics3-8B-Llama3`)

- **Pinned checkpoint:** `HuggingFaceM4/Idefics3-8B-Llama3` @ `fddb4ff79181` (SigLIP-SO400M + Llama-3-8B, 32 layers, 32 Q heads / 8 KV heads, `do_image_splitting=False` giving fixed `169` visual tokens at `364×364` for fast, zero-shape-drift batched SDPA; verify `>= 90%` neutral ink & word-reading baseline accuracy as an explicit behavioral gate before proceeding; if neutral accuracy `< 90%`, automatically test `do_image_splitting=True` on `dev`).
- **Architecture parity:** `attention_hooks.py` adds a clean `LlamaAttention` / `Idefics3` adapter (1D `apply_rotary_pos_emb`, `model.model.text_model.layers`, `config.image_token_id = 128257`). Unit tests verify FP32 native SDPA parity (`< 1e-5`), exact bilinear decomposition (`vis_v_fixed_w`, `vis_w_fixed_v`), and `max_self_abs = 0.0` on a tiny synthetic `Idefics3ForConditionalGeneration`.
- **Protocol:**
  1. Baseline behavior on `dev_path_seed20261220` (`30` groups) and `ood_unseen_seed20261222` (`48` groups) across `T0`, `T1`, `U0`, `U1`, `U_hard` + neutral + congruent + word reading.
  2. Dev-only DLA nomination across late half (`L16–L31`, `16 × 32 = 512` heads) → freeze `word_4`, `word_8`, `word_16` + 5 layer-matched random controls (`idefics3_head_selection.json`, SHA-256).
  3. Held-out `ood_unseen_seed20261222` causal evaluation:
     - `D3 (B → N)`: `vis_ov`, `text_ov`, `vis_v_fixed_w`, `vis_w_fixed_v`, `zero` on `word_8` & `word_16` vs 5 layer-matched random controls.
     - `D1 (B → C)` & `D2 (N → C)`: `vis_ov`, `vis_v_fixed_w`, `vis_w_fixed_v` on `word_8` & `word_16` vs random controls (all scenes + `donor_C_error` cohort).
     - `D4`: task specificity (`ink_neutral`, `ink_congruent`, `word_read_conflict`, `word_read_black`).
     - `H3`: aligned layer-window `k_vis` and `v_vis` swaps (`post` scope) across 4 windows (`L16–19`, `L20–23`, `L24–27`, `L28–31`).

---

## 5. Verification, statistical plan, and NYU Burst budget

- **Integrity checks:** `max_self_abs = 0.0` (or strict BF16 scored-candidate parity `< 1e-3` with zero silent drift), in-batch baseline pairing, SHA-256 verification of all frozen selections and datasets, atomic resumable per-group shards, full `per_trial.json.gz` + `summary.json` + `headline_metrics.csv` archived in Git under `experiments/stroop/results/2026-12-20-phase4-path-crossarch/`.
- **Statistics:** Paired group-level bootstrap (`1,000` draws, seed `20261222`) over independent scene groups (`48` held-out groups), matched-control differences (`selected − mean(random0..4)`), explicit denominators for every conditional rate, and clear flagging of any degenerate small-denominator interval.
- **Estimated NYU Burst A100 budget (`c12m85-a100-1`, `--export=NIL`):**
  - Smoke (`MAX_GROUPS=2`): `~8 min` (`phase4a_qwen_path.sbatch` + `phase4b_idefics3.sbatch`).
  - Full Job 4a (`Qwen2-VL` + `Qwen2.5-VL` dev scan + 48-group path closure & unseen OOD): `~45–60 min` (limit `02:00:00`).
  - Full Job 4b (`Idefics3-8B-Llama3` download/cache + dev nomination + 48-group unseen OOD replication): `~35–50 min` (limit `02:00:00`).
  - Total GPU time: **`~1.5–2.0 A100 hours`**.
