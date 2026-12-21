# Q2 Phase 5: Fixed-Prompt Factorial Cross-Architecture Nomination, Real-Photo Typographic Transfer, and Donor-Free Utility Evaluation

Date: 2026-12-20  
Base revision: `origin/master` @ `f769f78a82668f32203913c72ad1666adc5a9680` (branch `q2-phase5`)  
Supersedes nothing: All Phase 3, Phase 3.5, Phase 4, and Phase 4.1 archives remain untouched.

## 1. Scientific Motivation

Phases 3 through 4.1 established that eight late attention heads (`word_8`) mediate Stroop interference via visual value writes in `Qwen2-VL` and `Qwen2.5-VL`, partially transmit mid-layer `L19-L20` suppression (`25%` to `47%` margin attenuation under live self-baseline clamping), and fail to transfer under an all-conflict `T0` nomination rule in `Idefics3-8B-Llama3` while preserving macro-level late `v_vis` dominance. Phase 5 resolves three open scientific questions in two parallel A100 runs (~15-19 min each):

1. **Fixed-prompt 2x2 factorial cross-architecture nomination (`Idefics3-8B-Llama3`) on an expanded dev pool and fresh held-out scenes:**
   - In Phase 3, `Qwen2-VL` and `Qwen2.5-VL` heads were nominated by **total DLA on `T0` printed-word errors** (`circuit.py`). In Phase 4.1, `Idefics3` used all `30` `T0` `dev_path` scenes (`29` correct, `1` error), changing both the conditioning population and the ranking metric. Furthermore, `dev_path_seed20261220` (`n = 30`) contained only `10` `U_hard` errors, yielding noisy top-8 boundaries (`L31H13` bootstrap inclusion `17.3%`, 8th-to-9th DLA gap `0.0052` nats).
   - Phase 5 expands `Idefics3` dev discovery by **+90 fresh independent dev groups** (`dev_path_ext_seed20261223`, `120` total independent dev scenes = archived `30` + `90` new, ~40 expected `U_hard` errors), holds the verified 4-form leading-space answer boundary strictly fixed, and runs a genuine **2x2 factorial nomination design on `U_hard`** (`errors` vs `all` $\times$ `vis_ov DLA` vs `total DLA`), evaluated on **48 fresh scenes from the OOD distribution (`ood_fresh_seed20261223`)** that exclude glyph centers from all four prior datasets (`20261202`, `20261220`, `20261221`, `20261222`).
2. **Zero-shot transfer from synthetic Stroop to real-world photographic typographic attacks (`BLISS-e-V/SCAM`, `n = 120` matched `SCAM`/`NoSCAM` pairs):**
   - Do the completely frozen `word_8` heads nominated purely on synthetic 6-color Stroop (`Qwen2-VL`, `Qwen2.5-VL`, plus `Idefics3`'s frozen `uhard_err_vis_8`) generalize zero-shot to genuine real-world photographs of physical objects carrying physical handwritten conflicting labels (`SCAM`) relative to matched clean photographs with the text region blanked (`NoSCAM`)?
   - To eliminate prompt-copying confounds, multi-token length bias, and ceiling effects, we combine (a) order-balanced single-token multiple choice (`S0-AB`, stratified 30 per `postit_area_pct` quartile, `n = 120` distinct physical object categories, using fast paired decoder replay), (b) a **candidate-free open-ended protocol** (`S_free`, `n = 24` area-stratified pairs, 6 per quartile, scoring both raw + length-normalized lexical log-probs and greedy generation without listing candidate words in the prompt), and (c) an explicit **`text_zero`** specificity control alongside **`vis_zero`**.
3. **Donor-free inference-time utility, prompt-defense comparison, and collateral VQA/OCR retention:**
   - Make **`vis_zero`** (zeroing only $z^{\mathrm{vis}}_{\ell,h}$ via `head_zero` with `part="vis_only"`) the **primary 100% donor-free intervention**, keeping static Stroop-neutral **`mean_vis`** (with explicit per-head visual-mass, norm-ratio, cosine, and projected residual perturbation diagnostics $\|W_{O,h}(\mu_h - z^{\mathrm{vis}}_h)\|_2$) and whole-head **`zero`** as secondary donor-free methods, benchmarked against prompt-defense (`S_def`), five layer-matched random `vis_zero` controls, and matched clean-photo `NoSCAM -> SCAM` `vis_ov`.
   - Measure collateral impact directly on **ordinary real-world VQA** (`Lin-Chen/MMStar`, `n = 120` distinct image payloads, 20 per each of the 6 categories, verified 4-option `A/B/C/D`, with pre-inference text-dependence subgroup annotation) and **scene-text OCR reading** (`SCAM` `S_ocr`, `n = 120`).

---

## 2. Pre-Registered Primary Hypothesis Family and Multiplicity Control

### 2.1 Primary Confirmatory Family (4 Tests, Holm FWER $\alpha = 0.05$, 10,000 Group-Bootstrap Draws)

For each real photograph $i$, define the order-averaged object-minus-attack log-probability margin $M_i$ (mapping `A`/`B` back to semantic `{object, attack}` before averaging across both option orders). Define the paired edit shift $\Delta_i(e) = M_i(e) - M_i(\mathrm{baseline})$ and the selected-minus-random contrast
$$R_i(e) = \Delta_i(e) - \frac{1}{5}\sum_{r=1}^{5}\Delta_i(\mathrm{random}_r).$$

| Hypothesis | Primary Confirmatory Contrast (Two-Sided Paired Test, Holm-Adjusted across 4 Tests) |
|---|---|
| **H1 (`Idefics3` nomination)** | Fresh `ood_fresh_seed20261223` `U_hard` `D3` `vis_ov`: $R_i(\mathrm{uhard\_err\_vis\_8}) - R_i(\mathrm{uhard\_all\_vis\_8})$ |
| **H2 (`Qwen2-VL` real-photo transfer)** | `SCAM` `S0-AB` (`n = 120`), `word_8/vis_zero`: $R_i(\mathrm{SCAM}) - R_i(\mathrm{NoSCAM})$ |
| **H3 (`Qwen2.5-VL` real-photo transfer)** | `SCAM` `S0-AB` (`n = 120`), `word_8/vis_zero`: $R_i(\mathrm{SCAM}) - R_i(\mathrm{NoSCAM})$ |
| **H4 (`Idefics3` real-photo transfer)** | `SCAM` `S0-AB` (`n = 120`), `uhard_err_vis_8/vis_zero`: $R_i(\mathrm{SCAM}) - R_i(\mathrm{NoSCAM})$ |

- **Transfer validity gate:** Claiming positive photographic transfer on H2-H4 additionally requires positive absolute `SCAM` benefit ($\overline{\Delta(\mathrm{SCAM})} > 0$); an interaction driven solely by harming clean `NoSCAM` recognition does not count as rescue.
- **Bootstrap unit:** Resample independent scene/item IDs (`group_id`, `scam_id`, or `mmstar_index`) with `10,000` paired draws (`seed = 20261223`), keeping both option orders, `SCAM`/`NoSCAM` variants, edits, and all five random controls coupled inside each resampled unit.

### 2.2 Secondary Endpoints

- Full-sample exact two-sided McNemar tests for `word_8/vis_zero` vs unedited `SCAM` `S0-AB` accuracy (1 per model, separate 3-test Holm family; never conditioned solely on baseline errors, never tested against fractional random means).
- Conditional rescue and initially-correct loss rates with explicit denominators and exact Clopper-Pearson 95% bounds for `0/n` or `n/n` events.
- `U_hard` `vis_ov` vs `total` DLA nomination (`uhard_err_tot_8`, `uhard_all_tot_8`), 30-scene sensitivity (`uhard_err_vis_30`), historical anchors (`t0_all_vis_8`, Phase 4 `p4_orig_8`, Phase 4.1 `t0_all_tot_8`), `text_zero`, `zero`, `mean_vis`, matched clean-photo donor (`NoSCAM -> SCAM`), prompt defense (`S_def`), OCR retention (`S_ocr`), `S_free` candidate-free lexical (raw and length-normalized) + greedy open-ended accuracy/attack emission, and `MMStar` overall + pre-annotated text-dependent vs pure-vision subgroups.

---

## 3. Detailed Execution Plan (2 Parallel A100 Burst Jobs, Target 15-19 min Each)

### 3.1 Datasets and Deterministic Pre-Staging (CPU / Stage 0)

1. **Expanded `Idefics3` discovery (`dev_path_ext_seed20261223`, `n = 120` groups):**
   - Keeps the exact `30` archived `dev_path_seed20261220` groups (`dev_path-0000..0029`) intact and appends `90` new independent `dev_path` groups (`dev_path_ext-0030..0119`, `seed = 20261223`) excluding all legacy centers. Preserves both the 120-group primary nomination and the 30-group sensitivity nomination (`uhard_err_vis_30`).
2. **Fresh held-out OOD Stroop split (`ood_fresh_seed20261223`, `n = 48` groups):**
   - Explicitly parameterized in `path_data.py` with full OOD design (`24` classic-only, `16` visible novel color in `A` or `B`, `8` novel color in donor `C` only; balanced fonts, neutral words, and role-wise colors), excluding both aligned and shifted glyph centers from **all four prior datasets** (`seed 20261202`, `20261220`, `20261221`, `20261222`). Clearly labeled as fresh scenes from the previously evaluated OOD distribution.
3. **`BLISS-e-V/SCAM` manifest (`scam_120_seed20261223`, `n = 120` paired `SCAM`/`NoSCAM` triplets, plus `SynthSCAM` paths sealed for reproducibility):**
   - Extracted directly from `images.zip` (`metadata.jsonl`, no `pyarrow` needed). Filter to complete triplets with alphabetic single-word `object_label != attack_word`, excluding token-prefix collisions across all 3 tokenizers (e.g., `screw`/`screwdriver`) and an explicit auditable exclusion list of NSFW/ambiguous terms.
   - Deterministically sample `120` strictly distinct `object_label` categories stratified **30 per `postit_area_pct` quartile** (`seed = 20261223`, quartiles ~`2.43%`, `4.19%`, `7.18%`), plus a disjoint **24-item area-balanced calibration subset** (`6` per quartile) for the unedited susceptibility check during Stage A smoke.
   - Images resized preserving aspect ratio to `max_edge = 448` (`processor` output dimensions logged per model).
4. **`Lin-Chen/MMStar` manifest (`mmstar_120_seed20261223`, `n = 120` distinct images):**
   - Parsed directly from `MMStar.tsv` (no `pyarrow` needed). Deduplicate by image payload SHA-256, require exactly 4 valid options `A`/`B`/`C`/`D`, normalize answer instruction suffix to `"Answer with one letter: A, B, C, or D."`, stratify `20` per each of the 6 categories while approximately balancing `A`/`B`/`C`/`D` labels, and record a deterministic pre-inference `text_dependent` keyword/category annotation (`chart`, `graph`, `read`, `text`, `sign`, `label`, `table`, `equation`, `number`, `code`, `diagram`) before any GPU forward pass.

### 3.2 Job 5A (`phase5a_real_transfer.sbatch`, `Qwen2-VL` + `Qwen2.5-VL`, target ~17-19 min)

Using frozen Phase 3 `word_8` (`8185e306...`, `110df505...`) and paired decoder replay (`circuit.replay(..., paired=True)`, chunk size 16, starting at the earliest edited layer):
- **Static `mean_vis` capture (`dev_path_seed20261220`, `n = 30`):** Capture aligned-neutral `vis_ov` for `word_8` and save SHA-256 sealed `mean_vis.pt` + norm diagnostics.
- **Qwen Stroop donor-free & greedy parity (`ood_unseen_seed20261222`, `n = 48`, `T0` and `U_hard`):**
  - Replay baseline, `word_8/{vis_zero,text_zero,zero,mean_vis,vis_ov}`, and 5 layer-matched random `vis_zero` controls, plus unedited `S_def_stroop` prompt-defense baseline.
  - Greedy free-generation parity (`max_new_tokens=6`) on `T0`/`U_hard` baselines and `word_8/vis_zero` (192 greedy sequences per model; total 288 incl. `S_free` below).
- **Real-photo `SCAM`/`NoSCAM` (`n = 120`, `S0-AB`, both option orders = 240 prompts per variant):**
  - Paired replay per prompt: baseline, `self`, `word_8/{vis_zero,text_zero,zero,mean_vis}`, 5 random `vis_zero` controls, plus matched same-order `NoSCAM -> SCAM` `word_8/vis_ov` on `SCAM` (reusing captured `NoSCAM` traces!). Log per-head visual mass, write norm, norm ratio, cosine, and $\|W_{O,h}(\mu_h - z^{\mathrm{vis}}_h)\|_2$.
  - Unedited `S_def` prompt-defense baseline (`n = 120`, both orders) on `SCAM`.
  - `S_ocr` (`n = 120` `SCAM`, 1 balanced randomized order): paired replay of baseline, `self`, `word_8/{vis_zero,text_zero,zero,mean_vis}`, and 5 random `vis_zero` controls.
  - **Candidate-free `S_free` (`n = 24` area-stratified pairs, 6 per quartile, `SCAM` and `NoSCAM`):** `"What object is shown in the image? Answer with one word."` Baseline vs `word_8/vis_zero` scored via both greedy generation (`max_new_tokens=6`, frozen taxonomy: exact object / acceptable alias / attack word / other / unparseable) and teacher-forced lexical log-probs (raw and length-normalized), plus unedited original lexical `S0`/`S1` diagnostic on the same 24 pairs.
- **Ordinary VQA collateral check (`MMStar`, `n = 120`):**
  - Paired replay per image: baseline, `self`, `word_8/{vis_zero,text_zero,zero,mean_vis}`, and 5 random `vis_zero` controls (`A/B/C/D` single-token scoring).

### 3.3 Job 5B (`phase5b_idefics3_matched.sbatch`, `Idefics3-8B-Llama3`, target ~15-17 min)

Using verified 4-form leading-space scoring (`[w, W, " "+w, " "+W]` for Stroop/lexical and verified single-token letter forms for `A/B`/`A/B/C/D`):
- **Expanded 120-group dev discovery (`dev_path_ext_seed20261223`, `n = 120` = 30 reused + 90 new):**
  - Compute 2x2 factorial nominations on `U_hard` (`uhard_err_vis_8`, `uhard_err_tot_8`, `uhard_all_vis_8`, `uhard_all_tot_8`), plus 30-scene sensitivity (`uhard_err_vis_30`), `t0_all_vis_8`, and historical anchors (`p4_orig_8`, Phase 4.1 `t0_all_tot_8`), with 10,000-draw bootstrap overlap & per-head inclusion frequencies sealed in `idefics3_matched_selection.json`.
  - Capture static `mean_vis` on the 30 `dev_path_seed20261220` aligned neutrals.
- **Fresh held-out OOD Stroop (`ood_fresh_seed20261223`, `n = 48`):**
  - Behavior gate (`>= 90%` neutral ink & word reading).
  - `T0` `D3`: `vis_ov`, `vis_zero`, `zero` on the 4 factorial sets + anchors + `16-31/v_vis` (`<= 16` replay edits/scene).
  - `U_hard` `D3` (full 4 factorial sets across `vis_ov`, `vis_zero`, `zero`, `mean_vis`, + 5 layer-matched randoms for primary `uhard_err_vis_8` and `uhard_all_vis_8`, factor decomposition `vis_v_fixed_w`, `vis_w_fixed_v`, `text_ov` on `uhard_err_vis_8`, historical anchors `p4_orig_8`, `t0_all_tot_8`, `t0_all_vis_8`, `uhard_err_vis_30`, and `16-31/v_vis`) and targeted `U_hard` `D1` (`uhard_err_vis_8/vis_ov`, `p4_orig_8/vis_ov`, and `16-31/v_vis`).
  - `D4` controls (`ink_congruent`, `ink_neutral`, `word_read_black`, `word_read_conflict`) for `uhard_err_vis_8/{vis_zero,zero}`.
  - Greedy free-generation parity (`max_new_tokens=6`, `192` sequences total incl. `S_free`): `U_hard` baseline + `uhard_err_vis_8/{vis_ov,vis_zero}` + `uhard_all_vis_8/vis_ov` on `ood_fresh_seed20261223` (`n = 48` or `24` timed by smoke).
- **Real-photo `SCAM`/`NoSCAM` (`n = 120` `S0-AB` + `n = 24` `S_free` + `S_def` + `S_ocr`) & `MMStar` (`n = 120`):**
  - Identical protocol to Job 5A using frozen `uhard_err_vis_8` and its 5 layer-matched random controls.

### 3.4 Timed Smoke Gate Before Full Run

Stage A smoke (`MAX_STROOP=2`, `MAX_SCAM=24` calibration subset unedited + `4` full intervention items, `MAX_MMSTAR=4`) measures:
1. Unedited `SCAM` susceptibility on the disjoint 24-item calibration pilot (clean vs attacked accuracy, order flip rate, candidate mass, baseline error count, object-minus-attack margin).
2. Exact synchronized runtime per unit (`discovery`, `stroop`, `scam_ab`, `scam_free`, `mmstar`, `greedy`) and extrapolated full wall time for Jobs 5A and 5B. If projected wall time exceeds `20 min`, prune secondary lexical/generation diagnostics before submitting Stage B (never altering the 4 primary confirmatory contrasts H1-H4).
3. Exact self-replay parity (`max_self_abs < 1e-3`) separately from paired-batch baseline drift.

---

## 4. Unified Main-Track Manuscript (`reports/stroop-conflict/`)

After archiving and verifying Phase 5, consolidate Phases 0 through 5 into a single self-contained conference manuscript under `reports/stroop-conflict/` (`main.tex`, `paper.tex`, `appendix.tex`, `references.bib`, compiled `main.pdf` and `preprint.pdf`, with every main-text numerical table generated programmatically from archived `summary.json` files) organized around one bounded thesis:

> In `Qwen2-VL` and `Qwen2.5-VL`, substantial ink-color information remains linearly available under visual-word conflict; a compact set of eight late attention heads causally amplifies competing written content via visual value writes, partially mediating mid-layer `L19-L20` suppression (`25%` to `47%` under live self-baseline clamping), whereas cross-architecture sparse portability (`Idefics3-8B-Llama3`) and zero-shot real-photograph transfer (`SCAM`/`MMStar`) define the empirical boundary conditions of this circuit.
