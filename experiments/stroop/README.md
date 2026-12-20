# Q2: At what stage does a competing word interfere with ink naming?

This study traces Stroop color–word interference across `Qwen2-VL-7B-Instruct`, `Qwen2.5-VL-7B-Instruct`, and paired 3D-tilted textured scenes using paired glyph recolors, residual transfer, Matryoshka sparse autoencoders (SAEs), and head-level attention dissection.

## Headline findings (Phases 0–3, completed on NYU Burst)

1. **Eight late attention heads drive Stroop interference through their visual-token weighted-value writes ($z^{\mathrm{vis}}_{\ell,h}$)** ([Phase 3](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md)).
   Replacing only the visual sub-slice (`vis_only`) of eight dev-nominated heads (`L27H22, L26H3, L24H27, L27H24, L23H11, L27H6, L26H17, L25H12`, out of 364 heads) with a matched neutral word rescues **105/114 (92.1%)** of `test_iid` errors and **90/100 (90.0%)** of `test_font` errors in `Qwen2-VL`, whereas replacing their text sub-slice (`text_only`) rescues **3/114 (2.6%)** and **3/100 (3.0%)** (`dM ≈ 0.00`). Zeroing those 8 heads rescues **68/114** / **62/100** (16 heads: **90/114** / **76/100** vs 3–23 for layer-matched random heads). Zeroing preserves `72/72` (`100%`) neutral accuracy while incurring a `-1.33` to `-1.36` nat neutral margin tax.
2. **Cross-model convergence at the head level, divergence in visual K/V swaps** ([Phase 3](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md)).
   `Qwen2.5-VL-7B-Instruct` nearly eliminates `Qwen2-VL`'s extreme Template 0 vs Template 1 wording asymmetry on identical images (`+60.6 pp` → `+2.8 pp` on `test_iid`). Yet zeroing its own dev-nominated `word_heads` still rescues **12/15** (`k=8`, 0 lost) and **15/15 (100%)** (`k=16`) of IID errors and **17/21** / **21/21 (100%)** of Font errors, with **4/8 head indices coinciding** across models (`L23H11, L24H27, L25H12, L26H17`). In contrast, fixed-T0 neutral visual K/V swaps shift margins positively in `Qwen2-VL` (`+2.92` V / `+1.62` K) but negatively in `Qwen2.5-VL` (`-1.16` V / `-4.39` K).
3. **Matryoshka W SAE4 cleanly captures the `c24` ink subspace and transfers zero-refit to OOD 3D-tilted scenes, while conflict suppression peaks later in `L25–L27`** ([Phase 2e](../../docs/results/2026-12-17-q2-latent-geometry.md), [Phase 3](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md)).
   At `c24`, only Matryoshka `W` (prefix weight 0.1) passes 12/12 geometric alignment (`cos(SAE4, PCA1) = 0.938–0.963`) and recovers `91–99%` of raw ink edits. Both pre-`c24` ink and word heads write heavily into those same 4 `W` decoder columns (`cos 0.45–0.61` vs `0.11–0.14` random), while causal `c24` word-intrusion SAE subtraction is seed-unstable (`-3.38 / +1.10 / -1.21`) because the dominant word-competition heads act in `L25–L27` after `c24`. Frozen clean-dev `c24` directions (`+9.87` nats, paired `stylized − clean = +0.007`), frozen `W` SAE4 writes (`+9.07–9.63` nats, 88–94% of oracle), and frozen 8-head zeroing (`5/9` rescue, `dM = +1.50`) all transfer zero-refit to 3D-tilted, textured, shadowed stimuli.

![Stroop behavior across models and OOD rendering](figures/fig1_behavior_crossmodel.png)
![L15-L27 Stroop attention circuit and head necessity](figures/fig2_attention_circuit.png)
![Matryoshka W SAE alignment and c24 head bridge](figures/fig3_sae_head_bridge.png)

## Phase tracker

| Phase | Question | Key empirical outcome | Status | Record |
|---|---|---|---|---|
| **0** | Does conflict impair ink naming? | 100% errors name printed word (`119/119`, `104/104`); T0 `36.7%` vs T1 `97.2%` | Done | [Behavior](../../docs/results/2026-12-02-q2-stroop-behavior.md) |
| **1** | Encoding vs readout locus? | Encoding preserved; `a6/a12` local `<0.5%` vs 256-tok `~100%`; `c24` `59–63%` | Done | [Transfer](../../docs/results/2026-12-02-q2-stroop-transfer.md) |
| **2a–2d** | Do sparse SAE codes carry the edit? | Matryoshka `W` SAE4 recovers `91–99%` (vs `70–76%` matched-FVU TopK `T`) | Done | [Matched-FVU SAE](../../docs/results/2026-12-12-q2-matched-fvu-sae.md) |
| **2e** | Do SAE4 writes align with PCA1? | Only `W` passes 12/12 (`cos 0.938–0.963`); `M0.8` 10/12, TopK 4/12, `T` 0/12 | Done | [Latent geometry](../../docs/results/2026-12-17-q2-latent-geometry.md) |
| **3a** | Which L15–L27 heads drive conflict, and how do they meet `W` SAE? | 8-head `vis_only` neutral replace rescues **92.1% / 90.0%** (`text_only` ~3%); `c24` heads hit `W` span (`cos 0.45–0.61`), conflict peaks in `L25–27` | **Done** | [Phase 3 report](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md) |
| **3b** | Does it replicate on `Qwen2.5-VL` and frozen OOD scenes? | Qwen2.5 16-head zero rescues **100%** (`15/15`, `21/21`); frozen `c24`/SAE4/8-head transfer to 3D-tilted textured scenes | **Done** | [Phase 3 report](../../docs/results/2026-12-20-q2-phase3-circuit-replication.md) |

## Reproducibility and detailed documentation

```sh
python -m pytest -q experiments/stroop/tests
```

- Full operator commands, NYU Burst Slurm runbooks, artifact schemas, and SHA-256 verification records: [VERIFICATION.md](VERIFICATION.md)
- Phase 3 experimental design: [`docs/experiments/2026-12-20-q2-phase3-circuit-replication.md`](../../docs/experiments/2026-12-20-q2-phase3-circuit-replication.md)
- Modal Phase 2b operator notes: [MODAL.md](MODAL.md)
