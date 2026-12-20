# Q2: At what stage does a competing word interfere with ink naming?

This study traces Stroop color–word interference across `Qwen2-VL-7B-Instruct`, `Qwen2.5-VL-7B-Instruct`, and paired 3D-tilted textured scenes using paired glyph recolors, residual transfer, Matryoshka sparse autoencoders (SAEs), and head-level attention dissection.

## Headline findings (Phases 0–3.5, completed on NYU Burst)

1. **Eight late visual-word readout heads drive Stroop interference primarily through visual value writes ($v_{\ell,h}$), with a super-additive joint weight–value effect** ([Phase 3](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md), [Phase 3.5](../../docs/results/2026-12-20-q2-phase3.5-counterfactual-closure.md)).
   Replacing only the visual sub-slice (`vis_only` / `vis_ov`) of eight dev-nominated heads (`L27H22, L26H3, L24H27, L27H24, L23H11, L27H6, L26H17, L25H12`, out of 364 heads) with a matched neutral word rescues **105/114 (92.1%)** of `test_iid` errors, **90/100 (90.0%)** of `test_font` errors, and **19/20 (95.0%, 0 lost)** errors on 36 newly rendered IID-domain scenes (`confirm_fresh_seed20261221`, unseen glyph centers and independent donors) in `Qwen2-VL`, whereas `text_only` rescues **3/114 (2.6%)** / **3/100 (3.0%)**. Exact decomposition shows pure visual values at fixed receiver weights (`vis_v_fixed_w`) dominate pure attention weights at fixed values (`vis_w_fixed_v`) in both models (`D1 B→C` paired advantage **`+2.90` nats** in `Qwen2-VL` and **`+3.52` nats** in `Qwen2.5-VL`; `D3 B→N` `+0.55` and `+1.29` nats). On tri-color counterfactuals (`D1 B→C`, `D2 N→C`), `vis_ov` drives large, donor-specific surges in $\log p(C)$ (`+4.66` / `+4.09` nats in `Qwen2-VL`, `+3.04` / `+3.24` in `Qwen2.5-VL`, lifting $C$ to top-2 on `31/36` and `23/36` neutral scenes) yet almost never flips top-1 (`1/36` in `D1`, `0/36` in `D2`), establishing an honest sufficiency boundary: these eight heads are **general late visual-word readout heads** (patching them with $N$ during word reading also boosts $\log p(N)$ by `+5.17 / +7.77` nats while redundant pathways keep `36/36` accuracy) that act as necessary late conflict amplifiers rather than standalone top-1 hijackers.
2. **Cross-model convergence on `word_8`, and dissection of the Phase 3 visual K/V swap sign reversal** ([Phase 3](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md), [Phase 3.5](../../docs/results/2026-12-20-q2-phase3.5-counterfactual-closure.md)).
   `Qwen2.5-VL-7B-Instruct` nearly eliminates `Qwen2-VL`'s extreme Template 0 vs Template 1 wording asymmetry (`+60.6 pp` → `+2.8 pp` on `test_iid`), yet zeroing its own dev-nominated `word_heads` still rescues **12/15** (`k=8`) and **15/15 (100%)** (`k=16`) of IID errors and **17/21** / **21/21 (100%)** of Font errors, with **4/8 head indices coinciding** (`L23H11, L24H27, L25H12, L26H17`). Phase 3.5 dissects why unaligned fixed-T0 K/V swaps had opposite signs across models (`+2.92/+1.62` in `Qwen2-VL` vs `-1.16/-4.39` in `Qwen2.5-VL`): (a) **spatially aligning** the neutral donor flips `Qwen2.5-VL` `V post` back to **`+3.50` nats** (`-1.90` shifted → `+3.50` aligned) and removes the negative `K post` dive (`-5.30` → `+0.35`), with the spatial-shift penalty concentrated in the **356 complement heads** (`-2.85` V / `-3.20` K) plus a non-additive all-head interaction (`-1.92` V) while `word_8` remains strongly positive with only a small V shift drop (`-0.46 / -0.63` nats); and (b) aligned layer-window dissection reveals a **depth-dependent cross-model reversal in `L19–L21`** (replacing aligned `L19–L21` visual K/V in `Qwen2.5-VL` causes printed-word $\log p(B)$ to rebound by `+1.02 / +1.43` nats, $\Delta M_{\mathrm{iw}} = -1.18 / -1.57$, vs near-zero `+0.14 / +0.07` in `Qwen2-VL`, consistent with mid-layer conflict suppression or routing) ahead of shared late word readout in `L25–L27` (`+3.81 / +4.54` in `Qwen2.5-VL`, `+1.93 / +2.33` in `Qwen2-VL`).
3. **Matryoshka W SAE4 cleanly captures the `c24` ink subspace and transfers zero-refit to OOD 3D-tilted scenes, while conflict suppression peaks later in `L25–L27`** ([Phase 2e](../../docs/results/2026-12-17-q2-latent-geometry.md), [Phase 3](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md)).
   At `c24`, only Matryoshka `W` (prefix weight 0.1) passes 12/12 geometric alignment (`cos(SAE4, PCA1) = 0.938–0.963`) and recovers `91–99%` of raw ink edits. Both pre-`c24` ink and word heads write heavily into those same 4 `W` decoder columns (`cos 0.45–0.61` vs `0.11–0.14` random), while causal `c24` word-intrusion SAE subtraction is seed-unstable (`-3.38 / +1.10 / -1.21`) because the dominant word-competition heads act in `L25–L27` after `c24`. Frozen clean-dev `c24` directions (`+9.87` nats, paired `stylized − clean = +0.007`), frozen `W` SAE4 writes (`+9.07–9.63` nats, 88–94% of oracle), and frozen 8-head zeroing (`5/9` rescue, `dM = +1.50`) all transfer zero-refit to 3D-tilted, textured, shadowed stimuli.

![Stroop behavior across models and OOD rendering](figures/fig1_behavior_crossmodel.png)
![L15-L27 Stroop attention circuit and head necessity](figures/fig2_attention_circuit.png)
![Matryoshka W SAE alignment and c24 head bridge](figures/fig3_sae_head_bridge.png)
![Phase 3.5 counterfactual decomposition, task specificity, and cross-model K/V dissection](figures/fig4_counterfactual_and_crossmodel.png)

## Phase tracker

| Phase | Question | Key empirical outcome | Status | Record |
|---|---|---|---|---|
| **0** | Does conflict impair ink naming? | 100% errors name printed word (`119/119`, `104/104`); T0 `36.7%` vs T1 `97.2%` | Done | [Behavior](../../docs/results/2026-12-02-q2-stroop-behavior.md) |
| **1** | Encoding vs readout locus? | Encoding preserved; `a6/a12` local `<0.5%` vs 256-tok `~100%`; `c24` `59–63%` | Done | [Transfer](../../docs/results/2026-12-02-q2-stroop-transfer.md) |
| **2a–2d** | Do sparse SAE codes carry the edit? | Matryoshka `W` SAE4 recovers `91–99%` (vs `70–76%` matched-FVU TopK `T`) | Done | [Matched-FVU SAE](../../docs/results/2026-12-12-q2-matched-fvu-sae.md) |
| **2e** | Do SAE4 writes align with PCA1? | Only `W` passes 12/12 (`cos 0.938–0.963`); `M0.8` 10/12, TopK 4/12, `T` 0/12 | Done | [Latent geometry](../../docs/results/2026-12-17-q2-latent-geometry.md) |
| **3a** | Which L15–L27 heads drive conflict, and how do they meet `W` SAE? | 8-head `vis_only` neutral replace rescues **92.1% / 90.0%** (`text_only` ~3%); `c24` heads hit `W` span (`cos 0.45–0.61`), conflict peaks in `L25–27` | **Done** | [Phase 3 report](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md) |
| **3b** | Does it replicate on `Qwen2.5-VL` and frozen OOD scenes? | Qwen2.5 16-head zero rescues **100%** (`15/15`, `21/21`); frozen `c24`/SAE4/8-head transfer to 3D-tilted textured scenes | **Done** | [Phase 3 report](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md) |
| **3.5** | Pure V vs weights, tri-color $A/B/C$ causality, task specificity, & K/V sign reversal? | Pure V beats weights (`+2.90/+3.52` nats); `19/20` fresh rescue; selective `+3.0–4.7` nat $C$ surge without top-1 hijack; K/V reversal solved (complement shift + Qwen2.5 `L19–21` suppression) | **Done** | [Phase 3.5 report](../../docs/results/2026-12-20-q2-phase3.5-counterfactual-closure.md) |

## Reproducibility and detailed documentation

```sh
python -m pytest -q experiments/stroop/tests
```

- Full operator commands, NYU Burst Slurm runbooks, artifact schemas, and SHA-256 verification records: [VERIFICATION.md](VERIFICATION.md)
- Auditable JSON/CSV summaries committed in Git: [`results/2026-12-20-phase3/`](results/2026-12-20-phase3/) and [`results/2026-12-20-phase3.5-counterfactual/`](results/2026-12-20-phase3.5-counterfactual/)
- Experimental designs: [Phase 3](../../docs/experiments/2026-12-20-q2-phase3-circuit-replication.md), [Phase 3.5](../../docs/experiments/2026-12-20-q2-phase3.5-counterfactual-closure.md)
- Modal Phase 2b operator notes: [MODAL.md](MODAL.md)
