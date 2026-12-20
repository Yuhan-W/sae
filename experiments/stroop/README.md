# Q2: At what stage does a competing word interfere with ink naming?

This study measures Stroop-like color–word conflict in multimodal language models (`Qwen2-VL-7B-Instruct`, with Phase 3 replication on `Qwen2.5-VL-7B-Instruct`) across controlled glyph-recolor stimuli, residual and sparse-autoencoder (SAE) interventions, and head-level attention dissection.

## Headline findings (Phases 0–2e, completed on NYU Burst)

1. **Strong, wording-sensitive Stroop conflict — 100% of ink errors name the printed word** ([Phase 0](../../docs/results/2026-12-02-q2-stroop-behavior.md)).
   `Qwen2-VL-7B-Instruct` reads words at `100%` accuracy across all conditions and passes both single-cue gates (`72/72` letter-string ink, `96/96` black-ink word). On incongruent color words, every ink error selects the printed word (`119/119` on `test_iid`, `104/104` on `test_font`). On the **exact same incongruent image** (identical 256 visual tokens), interference depends sharply on prompt wording:
   - **Template 0** (`"What is the ink color of the word in the image?..."`): `36.7%` (`test_iid`) / `44.4%` (`test_font`) accuracy; interference `-0.997` [`-1.175, -0.833`] / `-0.893` [`-1.023, -0.762`] nats.
   - **Template 1** (`"Name the ink color of the text...."`): `97.2%` (`test_iid`) / `97.8%` (`test_font`) accuracy; interference `-0.046` / `-0.052` nats.
2. **Early visual ink encoding survives conflict, diffuses globally by L6, and drops at late readout** ([Phase 1](../../docs/results/2026-12-02-q2-stroop-transfer.md)).
   At glyph tokens (`a6`, `a12`), neutral ink-change directions predict conflict recolors with no drop in cosine, yet local glyph-only writes deliver **`<0.5%`** of the natural margin shift while full 256-token oracle replacement delivers **`~100%`**. At the final prompt token (`c24`), a neutral mean direction transfers **`59–63%`** of the natural shift, but conflict reduces natural readout margin by `3.42` nats (`test_iid`) / `1.79` nats (`test_font`) without full restoration at `c21`/`c24`.
3. **Four Matryoshka W SAE latents at `c24` recover 91–99% of the ink edit and align 12/12 with PCA1** ([Phase 2d](../../docs/results/2026-12-12-q2-matched-fvu-sae.md), [Phase 2e](../../docs/results/2026-12-17-q2-latent-geometry.md)).
   Among TopK, short-trained matched-FVU TopK (`T`), Matryoshka `M0.8`, and Matryoshka `W` (prefix weight 0.1), **only `W`** meets the geometric alignment criterion across all 12 split × template × seed cells (`cos(SAE4, PCA1) = 0.938–0.963`, reusing 13–15 distinct latents across all 15 ink pairs) while recovering `90.8–99.1%` of the raw logit shift.

## Phase tracker

| Phase | Question | Key outcome | Status | Record |
|---|---|---|---|---|
| **0** | Does conflict impair ink naming? | 100% errors name printed word; T0 `36.7%` vs T1 `97.2%` on identical images | Done | [Behavior](../../docs/results/2026-12-02-q2-stroop-behavior.md) |
| **1** | Encoding vs readout locus? | Encoding preserved; `a6/a12` local `<0.5%` vs 256-tok `~100%`; `c24` `59–63%` | Done | [Transfer](../../docs/results/2026-12-02-q2-stroop-transfer.md) |
| **2a–2d** | Do sparse SAE codes carry the edit? | Matryoshka `W` SAE4 recovers `91–99%` (vs `70–76%` matched-FVU TopK `T`) | Done | [Matched-FVU SAE](../../docs/results/2026-12-12-q2-matched-fvu-sae.md) |
| **2e** | Do SAE4 writes align with PCA1? | Only `W` passes 12/12 (`cos 0.938–0.963`); `M0.8` 10/12, TopK 4/12, `T` 0/12 | Done | [Latent geometry](../../docs/results/2026-12-17-q2-latent-geometry.md) |
| **3a** | Which L15–L27 attention heads drive conflict, and do they write into `W` SAE latents? | T1 → T0 rescue, `post`/`last` V-vs-K, dev-selected `word_heads` OV ablation + `c24` SAE bridge | **Ready for Burst** | [Phase 3 design](../../docs/experiments/2026-12-20-q2-phase3-circuit-replication.md) |
| **3b** | Does the circuit replicate on `Qwen2.5-VL-7B` and frozen OOD 3D-tilted textured scenes? | Compact Qwen2.5-VL replication + zero-refit stylized Stroop transfer | **Ready for Burst** | [Phase 3 design](../../docs/experiments/2026-12-20-q2-phase3-circuit-replication.md) |
| **3c** | Executive figures & verification split | 3-figure generator (`plot_summary.py`) + `VERIFICATION.md` | **Code verified** | [VERIFICATION.md](VERIFICATION.md) |

## Quickstart: Run Phase 3 on NYU Burst

From the repository root on NYU Burst (`/scratch/$USER/sae-q2` or your repo checkout):

### 1. Fast 5-minute end-to-end smoke test (`MAX_GROUPS=2`)
Smoke outputs write to isolated `*_smoke_2` directories and never overwrite full-run artifacts.

```sh
prep=$(MAX_GROUPS=2 sbatch --parsable experiments/stroop/phase3_prep_cpu.sbatch)
p3a=$(MAX_GROUPS=2 sbatch --parsable experiments/stroop/phase3a_circuit.sbatch)
p3b=$(MAX_GROUPS=2 sbatch --parsable --kill-on-invalid-dep=yes \
    --dependency=afterok:"${prep%%;*}:${p3a%%;*}" \
    experiments/stroop/phase3b_replicate_ood.sbatch)
```

### 2. Full Phase 3 execution (~1.5–2 GPU-hours total across two short A100 jobs)

```sh
prep=$(sbatch --parsable experiments/stroop/phase3_prep_cpu.sbatch)
p3a=$(sbatch --parsable experiments/stroop/phase3a_circuit.sbatch)
p3b=$(sbatch --parsable --kill-on-invalid-dep=yes \
    --dependency=afterok:"${prep%%;*}:${p3a%%;*}" \
    experiments/stroop/phase3b_replicate_ood.sbatch)
```

Outputs land under `runs/q2_stroop/phase3a/` (attention circuit, `head_selection.json`, SAE bridge, `summary.json`) and `runs/q2_stroop/phase3b/` (`qwen25/`, `ood-transfer/`, `summary.json`, and `figures/fig1..fig3.{png,pdf}`).

## Local tests and detailed documentation

```sh
python -m pytest -q experiments/stroop/tests
```

- Full operator commands, artifact schemas, archived paths, and verification logs: [VERIFICATION.md](VERIFICATION.md)
- Modal Phase 2b operator notes: [MODAL.md](MODAL.md)
- Phase 3 experimental protocol: [`docs/experiments/2026-12-20-q2-phase3-circuit-replication.md`](../../docs/experiments/2026-12-20-q2-phase3-circuit-replication.md)
