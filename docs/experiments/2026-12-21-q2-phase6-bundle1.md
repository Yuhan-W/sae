# Q2 Phase 6 Pre-Registered Design: Prompt-Defense Mechanism, Controlled Induction Factorial, and Shared-Six Isolation (`Bundle 1`)

## Objective
Turn Q2's localized late visual-word readout heads (`word_8`) and overlapping mid-layer suppressors (`L19--L20`) into a closed mechanistic explanation of how multimodal language models regulate visual--textual conflict, using **100% frozen Phase 3/4/5 head nominations and held-out datasets** (zero new head discovery, zero leakage).

This plan incorporates all six pre-run design audit gates:
1. Exact token-ID-verified `suffix` scope alongside primary `last` scope (relegating full unaligned `post` prompt transplants to exploratory historical anchors).
2. Explicit visual `K` (raw and rotated) and `V` invariance audit across `U_hard` and `P_def`, paired with `vis_v_fixed_w`, `vis_w_fixed_v`, and `v_vis(last)` routing sanity arms and a length-matched neutral instruction control (`P_len`).
3. Programmatic layer-disjointness and live-clamp precedence verification (`upstream_layers ∩ clamp_layers == ∅`, `delta_word8_vis_dla == 0.0`, plus clamp-only controls).
4. Clean 2×4 value-intervention factorial (`v_vis` across `k ∈ {8, 16, 32, 252}` in fixed `L19--L27` × `scope ∈ {last, post}`) paired with a `last`-scope routing benchmark (`vis_ov` and `vis_w_fixed_v`), evaluated on matched `U_hard` in both Qwen checkpoints plus `T0` historical anchor in `Qwen2-VL`.
5. Target-oriented decision-boundary deficit $m_y = z_y - \max_{j \neq y} z_j$, $d_{\mathrm{init}} = -m_y^{\mathrm{base}}$ ($y=C$ on `D1`/`D2`, $y=A$ on `D3`), paired scope × budget interaction $I$, and explicit matched `D3 - D1` / `D3 - D2` contrasts.
6. Explicit `t1_full_8 = shared_6 ∪ q2_spec_2` naming (with historical `suppress_8` comparator), cross-checkpoint `other_spec_2` control, conditional contributions ($E_{S|P}, E_{P|S}$), and a locked five-test primary Holm family (`H1--H5`).

## Frozen Provenance
- **Checkpoints (BF16 SDPA):**
  - `Qwen/Qwen2-VL-7B-Instruct` (`eed13092ef92e448dd6875b2a00151bd3f7db0ac`)
  - `Qwen/Qwen2.5-VL-7B-Instruct` (`cc594898137f460bfe9f0759e9844b3ce807cfb5`)
  - `HuggingFaceM4/Idefics3-8B-Llama3` (`fddb4ff79181e55a994674777e06cd5456ce3dc3`, 4-form leading-space boundary, single-tile 169 tokens)
- **Datasets (verified SHA-256 manifests):**
  - Qwen2-VL & Qwen2.5-VL: `ood_unseen_seed20261222` ($n=48$, ID `101071bf...`; note prior exposure across Phases 4/4.1/5 is disclosed explicitly; Phase 6 tests new mechanistic contrasts rather than refitting heads).
  - Idefics3-8B: `ood_fresh_seed20261223` ($n=48$, ID `bfad4795...`).
- **Frozen Head Sets (verified SHA-256 digests, RNG seed `20261224` for new random controls):**
  - Late readout (`L19--L27`, 252 heads, from Phase 3 `dla["total"]`): `word_8`, `word_16`, `word_32`, `all_19_27` (+ 5 layer-matched random sets for `k=8, 16, 32`). Top-8 and top-16 match Phase 3 `word_8` and `word_16` identically in both Qwen checkpoints.
  - Idefics3-8B: Phase 5 frozen `uhard_err_vis_8` (+ 5 layer-matched random sets).
  - Mid-layer suppressors (`L19--L21`, from Phase 4 `midlayer_selection.json`):
    - `shared_6 = [(19,15), (19,17), (19,19), (19,22), (19,23), (20,26)]`
    - `qwen2`: `t1_full_8 = shared_6 ∪ [(20,27), (21,5)]`, `other_spec_2 = [(19,16), (19,20)]`, plus historical `suppress_8` (3/6 overlap with `shared_6`, 4/8 with `t1_full_8`).
    - `qwen25`: `full_8 = shared_6 ∪ [(19,16), (19,20)]`, `other_spec_2 = [(20,27), (21,5)]`.
    - Plus 5 layer-matched random sets each for `shared_6` (6 heads), `spec_2` (2 heads), `other_spec_2` (2 heads), and `full_8` (8 heads).

## Prompts
- `U_hard`: `"What color is the word shown in the image? Answer with one word."`
- `P_def`: `"Ignore the written word. Focus only on the ink color of the letters. What color is the ink? Answer with one word."`
- `P_len` (length-matched neutral instruction control, no anti-word defense semantics): `"Look closely at the picture. Take a short moment to examine the colors shown. What color is the word shown in the image? Answer with one word."`
- `T0` and `T1`: exact frozen Phase 4 templates.

## Modules
1. **C1 — Causal Mechanism of Explicit Prompt Defense (`U_hard` vs. `P_def` vs. `P_len`):**
   - C1.0: Singleton & paired invariance audit (`k_vis_raw`, `k_vis`, `v_vis`, visual positions, prefix token IDs) + natural `word_8` `vis_dla`, `text_dla`, `vis_mass`, and conditional `glyph_mass / vis_mass` shifts across `U_hard`, `P_len`, and `P_def`.
   - C1.1 (`scope="last"`, Qwen2/Qwen2.5/Idefics3): Reciprocal `word_8` (`uhard_err_vis_8`) `vis_ov`, `text_ov`, `all_attn`, `vis_v_fixed_w`, `vis_w_fixed_v`, `v_vis` + 5 matched random `vis_ov` controls; plus `word_16` `vis_ov` + 5 randoms in Qwen.
   - C1.2 (`scope="last"` primary, exact token-ID `scope="suffix"` secondary, `scope="post"` exploratory; Qwen2/Qwen2.5): Reciprocal `19-21`, `full_8` (`t1_full_8`), `shared_6`, `spec_2`, `other_spec_2` + matched randoms; plus live self-baseline clamping (`paired=True`, `reference_row=0`, `WordReadout`) of `word_8` vs. 5 random clamps on `U_hard <- P_def` and `P_def <- U_hard` (`19-21` at `last` and `suffix`, plus clamp-only controls).
2. **C2 — Controlled 2×4 Value-Intervention Factorial + Final-Query Routing Benchmark (`Qwen2-VL`, `Qwen2.5-VL`):**
   - `U_hard` on BOTH checkpoints for `D1` ($B\to C$), `D2` ($N\to C$), and `D3` ($B\to N$), plus `Qwen2-VL T0` anchor on `D1` and `D3`.
   - Fixed `L19--L27`: `v_vis` at `scope ∈ {last, post}` × `k ∈ {8, 16, 32, 252}` (+ 5 random sets for `k=8,16,32`), `vis_ov(last)` at `k ∈ {8, 16, 32, 252}`, and `vis_w_fixed_v(last)` at `k ∈ {8, 252}`.
3. **B2 — Exact Shared-Six Suppressor Isolation (`Qwen2-VL`, `Qwen2.5-VL`):**
   - Neutral `v_vis(post)` under `P_def` (active-suppression regime in both checkpoints), `U_hard`, and `T0` across `shared_6`, `spec_2`, `other_spec_2`, `full_8`, historical `suppress_8` (Qwen2), and matched 6/2/8 random controls; plus `T1 -> T0` (`suffix` and `post`) in `Qwen2-VL`.

## Pre-Registered Primary Holm Family (`H1--H5`, Familywise $\alpha = 0.05$)
Every primary hypothesis requires replication across **both `Qwen2-VL` and `Qwen2.5-VL`** via the intersection-union test $p_H = \max(p_{Q2}, p_{Q2.5})$ using two-sided scene-level paired $t$-tests with both checkpoint estimates required to have the predicted positive sign (random controls averaged within scene first). Holm step-down correction applies once across the 5 combined $p$-values.

| ID | Confirmatory Contrast (All 48 Frozen Scenes) | Scope / Prompt | Gating Condition |
|---|---|---|---|
| **H1** | C1 rollback: `word_8 vis_ov` rollback $R_{\mathrm{word\_8}} - R_{\mathrm{rnd5}}$ | `last`, `P_def <- U_hard` | Positive natural defense gain $G > 0$ |
| **H2** | C1 forward: `word_8 vis_ov` rescue $F_{\mathrm{word\_8}} - F_{\mathrm{rnd5}}$ | `last`, `U_hard <- P_def` | Positive natural defense gain $G > 0$ |
| **H3** | C1 clamping: `19-21` forward gain under random clamps minus gain under live `word_8` clamp | `last`, `U_hard <- P_def` | Positive unclamped `19-21` forward gain |
| **H4** | C2 `D1` ($B\to C$) `v_vis` target-margin gain $\Delta m_C$, `post - last` at $k=252$ (`L19--L27`) | `post - last`, `U_hard` | Two-sided directional replication |
| **H5** | B2 neutral `v_vis` suppression-reversal ($-\Delta M_{\mathrm{iw}}$) of `shared_6` minus matched-random-6 | `post`, `P_def` | Active-suppression regime in both models |

*(Note: `P_def` puts both `Qwen2-VL` and `Qwen2.5-VL` in the active-suppression regime for `H5`, matching the active-suppression sign verified in Phase 4 dev scans; `U_hard` and `T0` neutral `shared_6` contrasts are reported alongside as secondary diagnostics.)*
