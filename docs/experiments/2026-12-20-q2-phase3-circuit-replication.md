# Q2 Phase 3 Design: Stroop Attention Circuit, SAE Bridge, Cross-Model Replication, and OOD Style Transfer

Date: 2026-12-20. Status: **Ready for NYU Burst execution**.
Builds on:
- Phase 0 behavior ([`docs/results/2026-12-02-q2-stroop-behavior.md`](../results/2026-12-02-q2-stroop-behavior.md))
- Phase 1 residual transfer ([`docs/results/2026-12-02-q2-stroop-transfer.md`](../results/2026-12-02-q2-stroop-transfer.md))
- Phase 2d/2e matched-FVU & Matryoshka W latent geometry ([`docs/results/2026-12-12-q2-matched-fvu-sae.md`](../results/2026-12-12-q2-matched-fvu-sae.md), [`docs/results/2026-12-17-q2-latent-geometry.md`](../results/2026-12-17-q2-latent-geometry.md))

## Motivation

Two open questions remain after Q2 Phases 0–2e:

1. **Unresolved causal locus of Stroop interference.** Phase 1 showed that glyph-token ink encoding is preserved on conflict trials while readout margin drops sharply, and that residual writes at `c21`/`c24` do not restore the neutral shift. Phase 0 also revealed an extreme wording asymmetry on the **exact same incongruent image**:
   - Template 0 (`"What is the ink color of the word in the image? Answer with one word."`): incongruent accuracy `0.367` (`test_iid`) / `0.444` (`test_font`), with **100% of errors (`119/119`, `104/104`) selecting the printed word**.
   - Template 1 (`"Name the ink color of the text. Answer with one word."`): incongruent accuracy `0.972` (`test_iid`) / `0.978` (`test_font`).
   Because the image tokens precede the prompt in a causal decoder, all 256 visual states (keys and values) are **bitwise identical** between Template 0 and Template 1 on the same image. Unlike Q1 visual binding—where target and distractor occupy distinct spatial coordinates—Stroop ink and word occupy **identical pixels and visual tokens**. Separating them therefore requires inspecting attention **value/OV subspaces and per-head writes** rather than spatial routing alone.
2. **External validity.** All Q2 results so far test one model (`Qwen2-VL-7B-Instruct`) on flat 2D canvas renderings.

## Mathematical conventions

All activation vectors are column vectors in $\mathbb{R}^{d}$. For decoder layer $\ell$ and attention head $h \in \{0, \dots, H-1\}$ with head dimension $d_h = d / H$, let $z_{\ell,h} \in \mathbb{R}^{d_h}$ be the pre-`o_proj` attention output at the final prompt token $t_c$. Partitioning the output projection matrix column-wise as $W_{O,\ell} = [W_{O,\ell,0}, \dots, W_{O,\ell,H-1}] \in \mathbb{R}^{d \times d}$ with $W_{O,\ell,h} \in \mathbb{R}^{d \times d_h}$, the head's linear residual write is:
\[
r_{\ell,h} = W_{O,\ell,h} z_{\ell,h} \in \mathbb{R}^{d}, \qquad
\sum_{h=0}^{H-1} r_{\ell,h} + b_{O,\ell} = W_{O,\ell} z_{\ell} + b_{O,\ell}.
\]
Because softmax attention weights $p_{\ell,h} \in \Delta^{L-1}$ partition cleanly into visual tokens $\mathcal{V}$ and non-visual tokens $\mathcal{T}$, each head's pre-`o_proj` output decomposes identically into a visual write and a text write:
\[
z_{\ell,h} = z^{\text{vis}}_{\ell,h} + z^{\text{txt}}_{\ell,h}, \qquad
z^{\text{vis}}_{\ell,h} = \sum_{j \in \mathcal{V}} p_{\ell,h,j} v_{\ell,h,j}, \quad
z^{\text{txt}}_{\ell,h} = \sum_{j \in \mathcal{T}} p_{\ell,h,j} v_{\ell,h,j}.
\]
Note that this is an exact analytical identity at fixed weights; downstream nonlinearities (RMSNorm, later attention, MLPs) are evaluated live during every causal intervention.

## Module 1 (Phase 3a): Attention Circuit & Matryoshka SAE Bridge

Dataset: existing `data/stroop/seed20261202`.
Model: `Qwen/Qwen2-VL-7B-Instruct` @ `eed13092ef92e448dd6875b2a00151bd3f7db0ac` (BF16, SDPA).
Layers: `L15..L27` (zero-based, matching the late-readout window identified in Q1 and Q2 Phase 1).

### Split discipline (zero test leakage)
- **Discovery (`dev` only):** up to 24 `dev` color-word groups + 12 `dev` neutral groups. Used exclusively to nominate `word_heads` (top-$k$ heads pushing printed word over true ink on T0 incongruent errors) and `ink_heads` (top-$k$ heads pushing true ink over printed word), for $k \in \{4, 8, 16\}$. Saved to `head_selection.json` with SHA256 digest.
- **Bridge selection.** The same dev errors determine `site_word_heads` and `site_ink_heads`. Restrict the ranking to $\ell \leq 24$ before selecting $k$ heads. Freeze five layer-matched controls per set in `site_random_matched` and `site_random_ink_matched`. For each unrestricted ranking and budget, `counts_at_site` records how many selected heads contribute through L24. The behavioral tests retain the full L15–L27 rankings.
- **Locked confirmation (`test_iid`, `test_font`):** all 36 color groups and 12 neutral groups per split (configurable `--max-groups` for smoke tests only). No head selection or tuning uses test splits.

### Experiments in Module 1
1. **3a-1: Same-image T1 → T0 readout rescue (identical visual prefix).**
   On incongruent images where T0 selects the printed word and T1 selects the true ink, run live interventions from T1 → T0 across `L15..L27`:
   - `self` (exact identity check that aborts the run if $|\Delta \text{logit}| \geq 10^{-3}$),
   - `q_vis` (replace only final-token image QK scores; tests whether spatial attention redistribution over the glyph explains the rescue),
   - `vis_ov` (replace only final-token visual weighted-value term $z^{\text{vis}}_{\ell,h}$),
   - `text_ov` (replace only final-token non-image text term $z^{\text{txt}}_{\ell,h}$),
   - `all_attn` (replace both visual and text attention outputs at the final token),
   - `window` breakdown (`L15-18`, `L19-21`, `L22-24`, `L25-27`),
   - `top_k_heads` sufficiency (replace only dev-nominated heads from T1 → T0).
2. **3a-2: Fixed-prompt (T0) V-vs-K separation and Word-Competition head necessity.**
   Hold Template 0 fixed and pair each incongruent image `(word=w, ink=c)` with a matched neutral image `(word=n, ink=c)` of the same ink (and font when available):
   - **V vs K separation.** Across L15–L27, `v_vis` swaps only visual values at fixed live attention weights. `k_vis` swaps only visual keys and recomputes the softmax with live values. Both use `scope="post"`, editing all unpadded queries after the image through the final prompt token. Both preserve the image prefix, causal mask, and live non-visual keys and values. The `v_vis_last` and `k_vis_last` controls restrict the swaps to the final prompt query (`scope="last"`). In older runs the unsuffixed names denoted final-token swaps.
   - **Interpretation.** The within-trial post-minus-last contrast tests the additional influence of earlier post-image queries, including their downstream interactions. Identifying a specific relay token would require separate interventions on that token.
   - **Word-Competition head necessity.** On `test_iid` and `test_font` incongruent trials, replace the dev-nominated top-$k$ `word_heads` ($k \in \{4, 8, 16\}$) with their matched neutral-word slices (testing `total`, `vis_only`, and `text_only` sub-slices) and also test zero-ablation. Compare against **5 seeded layer-matched random head sets** of equal size $k$ and identical layer counts.
   - **Specificity control:** apply the exact same top-$k$ `word_heads` zero-ablation to neutral ink trials; genuine conflict-head ablation must preserve neutral ink accuracy and margin.
3. **3a-3: Head-OV ↔ Matryoshka W SAE bridge.**
   Using the archived Phase 2d/2e Matryoshka W (`c24`, seeds 0, 1, 2) checkpoints (`runs/q2_stroop/sae_v6_mw` / prepared rankings):
   - For a bounded set $S$, sum $r_S = \sum_{(\ell,h) \in S} r_{\ell,h}$ and project it onto the dev-selected top-4 ink SAE latents and the full Matryoshka W decoder dictionary. The bridge reads `site_word_{k}`, `site_ink_{k}`, `site_random{j}_{k}`, and `site_random_ink{j}_{k}` from each group shard ($j=0,\dots,4$, default $k=8$). Only legacy selections lacking `site_word_heads` use the unrestricted sums truncated at L24, which can contain fewer than $k$ heads. The bridge records `site_bounded`.
   - For the selected word heads $S$, compute $\Delta z = \text{enc}(h_{\text{incong}}) - \text{enc}(h_{\text{incong}} - r_S)$. Nominate the four largest aggregate activation drops (`word_intrusion`) separately for each SAE seed using only dev incongruent trials. Abort nomination on non-finite or all-zero totals. Evaluate the frozen coordinates on each held-out split.
   - **Causal SAE check:** subtract the top-4 dev-nominated `word_intrusion` SAE latents at `c24` on held-out incongruent errors vs norm-matched random SAE latents of equal sparsity.

### Primary metrics and uncertainty
- Case-merged `log p(true_ink) - log p(printed_word)` margin (`M_iw`), accuracy, and error rescue rate (fraction of baseline T0 word errors flipped to true ink).
- For each split and template, `interference` is the incongruent-minus-neutral contrast in raw case-merged $\log p(\text{correct})$, matched by font, ink and template as in Phase 0. The sensitivity analysis `interference_normalized` first subtracts the log probability mass of the ink candidates. Earlier Phase 3 summaries used `interference` for the normalized contrast. Recompute these summaries from the saved scores before comparing results.
- 1,000-resample paired group bootstrap 95% confidence intervals (unit of resampling = scene group).

## Module 2 (Phase 3b): Cross-Model Replication & OOD Stylized Transfer

1. **3b-1: Qwen2.5-VL-7B-Instruct replication.**
   - Model: `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5` (BF16, SDPA), prefetched on CPU before GPU allocation.
   - Dataset: `data/stroop/seed20261202` (dev + `test_iid` + `test_font`).
   - Replicates: (i) Phase 0 behavior (interference + T0/T1 asymmetry), (ii) Phase 1 `c21`/`c24` neutral ink-direction transfer, (iii) Module 1 V-vs-K separation and dev-selected `word_heads` OV ablation.
2. **3b-2: Deterministic OOD Stylized Stroop transfer.**
   - Generate 24 matched groups in each of `ood_clean` and `ood_stylized` under `data/stroop/ood_stylized_seed20261220`. Each arm contains 12 color-word, 6 neutral and 6 letter-string groups, with six inks and black per group (144 colored and 24 black images per arm, 448 × 448).
   - Rendering shifts: procedural textured backgrounds (paper grain, wood planks, speckled matte surface), 3D projective camera tilt (±12°–18° perspective warp with exact warped binary glyph mask), subtle drop shadow, and soft illumination gradient.
   - Evaluate **frozen** Qwen2-VL-7B parameters (zero refitting on stylized scenes): (i) clean-dev neutral `c24` ink direction, (ii) clean-dev top-$k$ `word_heads` OV ablation, and (iii) clean-dev Matryoshka W SAE4 write.

## Module 3 (Phase 3c): Synthesis, Figures, and Verification Split

- Generate three concise multi-panel figures via `experiments/stroop/plot_summary.py`:
  1. Behavior & T0/T1 asymmetry across Qwen2-VL, Qwen2.5-VL, and OOD stylized vs clean controls.
  2. L15–L27 Attention V-vs-K, T1 → T0 routing-vs-value decomposition, and held-out `word_heads` rescue vs layer-matched random controls.
  3. Archived Phase 2e alignment for TopK (`p2b`), Matryoshka 0.8 (`p2c`), Matryoshka W (`w`) and 500-step TopK (`t`), followed by the c24 head-write projections and causal `word_intrusion` ablation for W.
- Publish a concise, reader-first executive summary in `experiments/stroop/README.md` and move full run manifests, hashes, and verification checks into `experiments/stroop/VERIFICATION.md`.

## Compute envelope (NYU Burst)

| Job | Resources | Wall-time cap | Purpose |
|---|---|---:|---|
| `phase3_prep_cpu.sbatch` | 4 CPU, 16 GB RAM | 30 min | Generate OOD stylized dataset + prefetch Qwen2.5-VL weights |
| `phase3a_circuit.sbatch` | 1× A100 (`c12m85-a100-1`), 64 GB | 60 min | Qwen2-VL discover + locked test + Matryoshka W SAE bridge |
| `phase3b_replicate_ood.sbatch` | 1× A100 (`c12m85-a100-1`), 64 GB | 90 min | Qwen2.5-VL replication + frozen Qwen2-VL OOD stylized transfer |

Use `MAX_GROUPS=2` for an end-to-end smoke run. OOD generation requires at least two matched groups per arm to include a color word and a neutral word in the same font. Evaluating just one group from an existing dataset is supported, with interference unavailable when there is no matched neutral reference. GPU experiments checkpoint by group.
