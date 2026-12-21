# Q2 Stroop: Verification, Provenance, and Full Operator Manual

This document holds the full technical operator commands, artifact schemas, provenance checks, and verification protocols for Q2 Stroop across Phases 0–6. For the high-level research narrative and empirical summary, see [README.md](README.md).

---

## Phase 0: Stimuli and behavior

### Stimulus generator

The generator creates groups of lowercase text images for the [Q2 Stroop study](../../docs/experiments/2026-12-02-q2-stroop.md). Each group shares a glyph mask and a light background across six colored ink variants and one near-black variant.

```sh
python -m experiments.stroop.dataset --output path/to/stimuli
```

The default run creates 240 groups across `dev`, `test_iid`, and `test_font` at 448 × 448 pixels with seed `20261202`. Use `--seed` and `--size` to change those settings (minimum 224, divisible by 28). Use `--splits` with comma-separated split names (including `sae_train`), and `--font-dir` to override bundled matplotlib TrueType fonts.

Output layout:
- `masks/{group_id}.png`: shared grayscale glyph mask per group.
- `images/{group_id}_{variant}.png`: RGB stimulus for each ink.
- `contact_sheet.png`: all seven variants for the first group of each word type per split.
- `manifest.json`: schema, seed, palette, font/generator SHA-256 hashes, templates, candidates, balance counts, and `dataset_id`.

`target_width_fraction` is the nominal box target (0.35–0.65); `ink_bbox` measures actual rendered ink extent (minimum width fraction ~0.32 at default seed). Rerunning with identical settings verifies and returns the existing dataset.

### Behavior scoring

```sh
python -m experiments.stroop.behavior score --data data/stroop/seed20261202 --output runs/q2_stroop/behavior --revision eed13092ef92e448dd6875b2a00151bd3f7db0ac
python -m experiments.stroop.behavior summarize --scores runs/q2_stroop/behavior
```

Scoring merges lowercase and capitalized candidate surface forms with log-sum-exp (`sum_answer_tokens_no_eos`). `run.json` records dataset ID, model/processor provenance, and source hashes; `groups/<group_id>/rows.json` + `complete.json` provide atomic resumable shards. Gate requires `>= 0.90` on `test_iid` letter-string ink accuracy and black-ink word accuracy.

On NYU Burst: `sbatch experiments/stroop/behavior.sbatch` (smoke: `MAX_GROUPS=4 sbatch experiments/stroop/behavior.sbatch`).

---

## Phase 1: Activation capture, geometry, and residual transfer

### Capture and geometry

```sh
python -m experiments.stroop.capture --data data/stroop/seed20261202 --output runs/q2_stroop/acts --revision eed13092ef92e448dd6875b2a00151bd3f7db0ac
python -m experiments.stroop.geometry --acts runs/q2_stroop/acts --output runs/q2_stroop/geometry
```

Captures decoder block outputs at layers `0,3,6,9,12,15,18,21,24,27` for site `a` (glyph-mask pooled visual tokens), site `b` (`" color"` task token), and site `c` (final prompt token). Site `a` is verified identical across prompts (`max_abs_diff = 0.0`). On NYU Burst: `sbatch experiments/stroop/capture.sbatch`.

### Residual transfer

```sh
MODE=sweep sbatch experiments/stroop/transfer.sbatch
MODE=test LAYERS_A=18,12,6 LAYERS_B=15,24,12 LAYERS_C=21,24,27 sbatch experiments/stroop/transfer.sbatch
python -m experiments.stroop.transfer summarize --runs runs/q2_stroop/transfer_test
```

Verifies capture/direction/model/processor provenance before any forward pass. Enforces exact `self` write identity against in-batch baseline (`check_self`), reports `cached` numerical floor, and runs `aligned`, `reversed`, `oracle`, `exchanged` (site `a`), and five norm-matched `random` controls.

---

## Phase 2: SAE training, codes, splice, transfer, and latent geometry

Train three TopK or Matryoshka SAEs per site/layer (`seeds 0, 1, 2`; width 4096, `k = 32`, 6000 steps with AuxK/resampling). For Modal execution, see [MODAL.md](MODAL.md).

| SAE | Site | Layer | Training data |
| --- | --- | ---: | --- |
| `a6` | Glyph image tokens | 6 | Stroop glyph + matched background + L6 shape-scene tokens |
| `a12` | Glyph image tokens | 12 | Stroop glyph + matched background tokens |
| `c21` | Question tokens | 21 | Stroop question tokens + Q1 generic C4 text activations |
| `c24` | Question tokens | 24 | Stroop question tokens + generic C4 text activations |

### NYU Burst Phase 2 submission chain

```sh
c4=$(sbatch --parsable experiments/stroop/sae_generic.sbatch)
prep=$(PREP=dataset sbatch --parsable experiments/stroop/sae_prep_cpu.sbatch)
collect=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:"${prep%%;*}" \
    experiments/stroop/sae_collect.sbatch)
shape=$(PREP=shape sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:"${collect%%;*}" \
    experiments/stroop/sae_prep_cpu.sbatch)

for seed in 0 1 2; do
    TASKS="a6:$seed a12:$seed" sbatch --partition=c24m170-a100-2 --gres=gpu:2 \
        --kill-on-invalid-dep=yes --dependency=afterok:"${shape%%;*}" \
        experiments/stroop/sae_train.sbatch
    TASKS="c21:$seed c24:$seed" sbatch --partition=c24m170-a100-2 --gres=gpu:2 \
        --kill-on-invalid-dep=yes --dependency=afterok:"${shape%%;*}:${c4%%;*}" \
        experiments/stroop/sae_train.sbatch
done
```

Codes, transfer, splice, and latent geometry:

```sh
sbatch experiments/stroop/sae_codes.sbatch
sbatch experiments/stroop/sae_transfer.sbatch
python -m experiments.stroop.sae_splice run --data "$DATA" --sae-root "$SAE_ROOT" --output "$OUT" --revision "$MODEL_REVISION"
python -m experiments.stroop.sae_splice summarize --runs "$OUT"
python -m experiments.stroop.sae_summary --sae-root "$SAE_ROOT" --collect-root "$COLLECT" --output "$SAE_ROOT" --splice "$OUT/splice_summary.json"
```

Archived NYU Burst paths for the Phase 2d/2e Matryoshka W (`prefix_weight=0.1`) recipe:
- Checkpoints: `/scratch/jm11683/sae-q2/runs/q2_stroop/sae_v6_mw` (`c24_s0..s2/sae.pt`)
- Prepared rankings: `/scratch/jm11683/sae-q2/runs/q2_stroop/sae_codes_v6_mw/prepared`
- Phase 2e geometry archive: `/scratch/jm11683/sae-q2/runs/q2_stroop/geometry_v7/geometry.json`

---

## Phase 3: Attention circuit, Matryoshka SAE bridge, Qwen2.5-VL replication, and OOD transfer

Design specification: [`docs/experiments/2026-12-20-q2-phase3-circuit-replication.md`](../../docs/experiments/2026-12-20-q2-phase3-circuit-replication.md).

### Pinned model checkpoints
- `Qwen/Qwen2-VL-7B-Instruct` @ `eed13092ef92e448dd6875b2a00151bd3f7db0ac`
- `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5`

### Built-in integrity checks
1. **Native SDPA parity (`attention_hooks.py`):** every unedited capture verifies `(p @ v.float()).to(dtype)` matches native pre-`o_proj` activations (`rtol=1e-5, atol=1e-6` in FP32; `rtol=0.025, atol=0.06` in BF16).
2. **Exact self-identity (`circuit.py`, `replicate_qwen25.py`):** every intervened trial includes a `self` pass. In FP32, full-vocab logits must match within `1e-3`; in BF16 (as of `78157a6`), all 12 scored candidate log-probabilities must match strictly within `1e-3` while full-vocab raw BF16 logits allow up to `0.13` (1–2 BF16 ULPs) with explicit warning logging if `>= 1e-3`. Observed full-vocab `max_self_abs` was `0.0` across all completed Phase 3a, Qwen2.5, and recovered OOD runs. Identical-donor swaps preserve native SDPA rounding with zero BF16 drift.
3. **Zero split leakage:** `circuit.py discover` accepts `dev` only and seals `head_selection.json` with a SHA-256 digest; `test` and `ood-transfer` validate that digest and reject any overlap with discovery groups.
4. **Site-bounded SAE bridge:** `nominate()` emits both full-window (`L15..L27`) and site-bounded (`layer <= 24`) head rankings with separate layer-matched random controls (`site_word_*`, `site_ink_*`, `site_random*`). `_nominate_intrusion()` raises an error on all-zero writes.
5. **No-refit OOD discipline:** `replicate_qwen25.py ood-transfer` validates that the OOD dataset ID is disjoint from the clean discovery dataset and reuses frozen Phase 1 `directions.npz`, Phase 3a `head_selection.json`, and Phase 2d/2e Matryoshka W checkpoints without refitting.

### Local and NYU Burst verification log (2026-12-20)
- Local `pytest -q experiments/stroop/tests`: **155 passed, 0 failed, 3 skipped** (3 existing Modal symlink tests require Windows elevation); post-fix `test_circuit.py` + `test_replicate_qwen25.py`: **10 passed** (`78157a6`).
- Real tiny `Qwen2VLForConditionalGeneration` and `Qwen2_5_VLForConditionalGeneration` verified on both CPU (FP32) and CUDA (BF16) across 139 intervention conditions (`post` and `last` scopes, zero self/identical-donor drift).
- Archived Phase 0 scores reproduced all eight template-level interference estimates and 95% bootstrap intervals to reported precision.
- All three Phase 3 `.sbatch` scripts verified with pure LF line endings (`CR=0`) and `bash -n`.
- **NYU Burst smoke runs (`MAX_GROUPS=2`, `ff9a21a`):** `85637` prep (`42 s`, `0:0`), `85638` Phase 3a (`290 s`, `0:0`, `max_self_abs = 0.0`), `85639` Phase 3b (`474 s`, `0:0`, `max_self_abs = 0.0`).
- **NYU Burst full runs (`ff9a21a` + OOD recovery `78157a6`):**
  - `85648` CPU prep (`52 s`, `0:0`): 48 paired OOD groups / 336 images verified.
  - `85649` Phase 3a (`1,375 s` = `22m 55s`, `0:0`): 36 dev + 96 held-out + 72 SAE bridge groups, `max_self_abs = 0.0`.
  - `85650` Phase 3b (`2,854 s` = `47m 34s`, `FAILED 1:0`): completed all 132 behavior + 96 transfer + 36 dev / 96 test Qwen2.5 circuit groups (`max_self_abs = 0.0`), stopped at OOD group `ood_clean-0002` with `0.0625` (1 BF16 ULP) due to `lm.norm(hidden[:, -1:])` vs `lm.norm(hidden)[:, -1:]`.
  - `85670` targeted OOD recovery (`SKIP_QWEN25=1`, `721 s` = `12m 01s`, `0:0`, `78157a6`): all 48 OOD behavior + 48 OOD transfer groups + `summarize` + 3 figure pairs completed with **`max_self_abs = 0.0`** across 192 behavior replays and 288 transfer self-checks (zero BF16 warnings). All 1,886 prior `phase3a`/`qwen25` files verified unchanged by SHA-256; all 24 Stage C artifacts hash-verified locally under `runs/q2_stroop_p3_dl/full/`.
- Committed auditable Phase 3 summaries: [`results/2026-12-20-phase3/`](results/2026-12-20-phase3/).

---

## Phase 3.5: Exact V vs. routing decomposition, tri-color counterfactuals, task specificity, and cross-model K/V dissection

Design specification: [`docs/experiments/2026-12-20-q2-phase3.5-counterfactual-closure.md`](../../docs/experiments/2026-12-20-q2-phase3.5-counterfactual-closure.md).
Results report: [`docs/results/2026-12-20-q2-phase3.5-counterfactual-closure.md`](../../docs/results/2026-12-20-q2-phase3.5-counterfactual-closure.md).

### Reproducible command sequence

```sh
python -m experiments.stroop.counterfactual generate --output data/stroop/confirm_fresh_seed20261221
python -m experiments.stroop.counterfactual run --model qwen2 --data data/stroop/confirm_fresh_seed20261221 \
    --head-selection experiments/stroop/results/2026-12-20-phase3/phase3a_head_selection.json \
    --output runs/q2_stroop/phase35 --batch-size 16
python -m experiments.stroop.counterfactual run --model qwen25 --data data/stroop/confirm_fresh_seed20261221 \
    --head-selection experiments/stroop/results/2026-12-20-phase3/qwen25_head_selection.json \
    --output runs/q2_stroop/phase35 --batch-size 16
python -m experiments.stroop.counterfactual summarize --output runs/q2_stroop/phase35 \
    --export experiments/stroop/results/2026-12-20-phase3.5-counterfactual
python -m experiments.stroop.plot_phase35 --summary runs/q2_stroop/phase35/summary.json \
    --output runs/q2_stroop/phase35/figures
```

On NYU Burst (clear inherited `SLURM_GET_USER_ENV` and `SLURM_EXPORT_ENV` if submitting from OOD Jupyter; `--export=NIL` strips shell env vars, so pass `MAX_GROUPS=2` explicitly via `--export=ALL,MAX_GROUPS=2` or omit `--export=NIL` when overriding `MAX_GROUPS`):
- Smoke: `sbatch --export=ALL,MAX_GROUPS=2 experiments/stroop/phase35_counterfactual.sbatch`
- Full: `sbatch --export=NIL experiments/stroop/phase35_counterfactual.sbatch`

### Built-in integrity checks
1. **Exact algebraic bilinear parity (`attention_hooks.py`):** unit tests verify `vis_v_fixed_w` ($\sum_{j\in\mathcal V} p^{\mathrm{rec}}_j v^{\mathrm{don}}_j$) and `vis_w_fixed_v` ($\sum_{j\in\mathcal V} p^{\mathrm{don}}_j v^{\mathrm{rec}}_j$) against native SDPA and the bilinear decomposition identity (`< 1e-5` FP32, `0` drift on self-swaps in BF16).
2. **Fresh confirmatory dataset (`confirm_fresh_seed20261221`):** `dataset_id = fc074da04d570669940feba52cfe565360909e2eadacd9f01fd53bb7f11a0b51`, `36` independent 6-variant groups (`216` distinct rendered images + `216` masks). Samples `(A, B, C, N, font)` from the IID 6-color × `TRAIN_FONTS` domain while explicitly excluding all legacy `(cx, cy)` glyph-center coordinates from `seed 20261202` (`dev`, `test_iid`, `test_font`) and assigning per-group independent donors. Aligned neutral donors achieve mean glyph-token `IoU = 0.757` (`0.500–1.000`); shifted neutral donors enforce `IoU = 0.000` for `36/36` groups.
3. **Frozen head-selection SHA-256 verification:** `counterfactual.py run` verifies SHA-256 of the frozen Phase 3 `dev`-only `head_selection.json` (`Qwen2-VL`: `8185e306...`, `Qwen2.5-VL`: `110df505...`) before executing any forward pass.
4. **In-batch baseline pairing & zero self-drift:** every batched intervention compares against its shape-matched in-batch baseline (`max_batch_logit_drift`: `0.34375` `Qwen2-VL`, `0.4375` `Qwen2.5-VL`), while every group validates exact `self` replay (`max_self_abs = 0.0` and `max_word_self_logp_abs = 0.0` across all 36 groups for both models, zero BF16 warnings).

### Local and NYU Burst verification log (2026-12-20, revision `6f8ec4d`)
- Local `pytest -q experiments/stroop/tests`: **164 passed, 0 failed, 3 skipped** (3 existing Windows symlink Modal tests); independent Phase 3.5 suite (`test_attention_hooks.py`, `test_counterfactual.py`, `test_plot_phase35.py`): **22 passed**.
- `experiments/stroop/phase35_counterfactual.sbatch` verified pure LF (`CR=0`) and `bash -n`.
- **NYU Burst runs (`6f8ec4d`, `c12m85-a100-1`):**
  - `85773` smoke (`MAX_GROUPS=2`): `COMPLETED 0:0`, `00:07:36` (`456 s` A100).
  - `85775` and `85778` pre-launch holds (`SLURM_EXPORT_ENV=NONE`): `CANCELLED`, `00:00:00` (`0 s` GPU).
  - `85786` full (`--export=NIL`, `36` groups × `180` conditions × `2` models = `12,960` effect records): `COMPLETED 0:0`, `00:25:18` (`1,518 s` A100; `generate 12 s`, `qwen2 698 s`, `qwen25 778 s`, `summarize 20 s`, `figures 6 s`), `max_self_abs = 0.0`, `max_word_self_logp_abs = 0.0`.
- **Independent post-download audit:** all 24 Stage C files matched remote SHA-256 digests under `runs/q2_stroop_p35_dl/full/`, and all `2,714` summary estimates and 95% group-bootstrap intervals (`1,000` draws, seed `20261221`) were independently recomputed from `per_trial.json.gz`.
- Committed auditable Phase 3.5 artifacts: [`results/2026-12-20-phase3.5-counterfactual/`](results/2026-12-20-phase3.5-counterfactual/) (`summary.json`, `per_trial.json.gz`, `confirm_fresh_manifest.json`, `headline_metrics.csv`, `supplementary_paired_contrasts.csv`).

---

## Phase 4: Upstream-to-downstream path mediation, bidirectional steering curve, unseen-domain generalization, and `Idefics3-8B-Llama3` replication

Design specification: [`docs/experiments/2026-12-20-q2-phase4-path-and-generalization.md`](../../docs/experiments/2026-12-20-q2-phase4-path-and-generalization.md).
Results report: [`docs/results/2026-12-20-q2-phase4-path-and-generalization.md`](../../docs/results/2026-12-20-q2-phase4-path-and-generalization.md).

### Pinned model checkpoints
- `Qwen/Qwen2-VL-7B-Instruct` @ `eed13092ef92e448dd6875b2a00151bd3f7db0ac`
- `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5`
- `HuggingFaceM4/Idefics3-8B-Llama3` @ `fddb4ff79181e55a994674777e06cd5456ce3dc3`

### Reproducible command sequence (matches `phase4_common.sh`, `phase4a_qwen_path.sbatch`, `phase4b_idefics3.sbatch`)

```sh
python -m experiments.stroop.path_closure generate --split dev_path --output data/stroop/dev_path_seed20261220
python -m experiments.stroop.path_closure generate --split ood_unseen --output data/stroop/ood_unseen_seed20261222

for model in qwen2 qwen25; do
    if [ "$model" = "qwen2" ]; then
        sel="experiments/stroop/results/2026-12-20-phase3/phase3a_head_selection.json"
    else
        sel="experiments/stroop/results/2026-12-20-phase3/qwen25_head_selection.json"
    fi
    python -m experiments.stroop.path_closure discover-midlayer --model "$model" \
        --data data/stroop/dev_path_seed20261220 --output runs/q2_stroop/phase4 --batch-size 16
    python -m experiments.stroop.path_closure run-qwen --model "$model" \
        --data data/stroop/ood_unseen_seed20261222 --dev-data data/stroop/dev_path_seed20261220 \
        --head-selection "$sel" --midlayer-selection "runs/q2_stroop/phase4/$model/midlayer_selection.json" \
        --output runs/q2_stroop/phase4 --batch-size 16
done

python -m experiments.stroop.path_closure run-idefics3 \
    --data data/stroop/ood_unseen_seed20261222 --dev-data data/stroop/dev_path_seed20261220 \
    --output runs/q2_stroop/phase4 --batch-size 16

python -m experiments.stroop.path_closure summarize --output runs/q2_stroop/phase4 \
    --export experiments/stroop/results/2026-12-20-phase4-path-crossarch
python -m experiments.stroop.plot_phase4 --summary runs/q2_stroop/phase4/summary.json \
    --output runs/q2_stroop/phase4/figures
```

On NYU Burst (both `.sbatch` scripts set `#SBATCH --export=NIL`; clear inherited `SLURM_GET_USER_ENV` / `SLURM_EXPORT_ENV` in the submitting shell if inside OOD Jupyter):
- Smokes (`MAX_GROUPS=2`): `sbatch experiments/stroop/phase4a_qwen_path.sbatch 2` and `sbatch experiments/stroop/phase4b_idefics3.sbatch 2`
- Full parallel runs: `sbatch experiments/stroop/phase4a_qwen_path.sbatch` and `sbatch experiments/stroop/phase4b_idefics3.sbatch`

### Built-in integrity checks
1. **Disjoint unseen domain (`path_data.py`):** `dev_path_seed20261220` (`dataset_id = bee05972...`, 30 groups, 180 images, aligned IoU `0.717`) and `ood_unseen_seed20261222` (`dataset_id = 101071bf...`, 48 groups, 288 images, aligned IoU `0.745`, shifted IoU `0.000`) exclude all `seed 20261202` glyph centers and share zero fonts, neutral words, group IDs, or image hashes.
2. **Frozen selection & no-leakage enforcement (`path_closure.py`):** Qwen runs verify SHA-256 of both frozen Phase 3 `dev` head selections (`8185e306...`, `110df505...`) and `dev_path` mid-layer selections (`a5c34832...`, `6ec2a6dc...`); `Idefics3` passes the 90% neutral-ink and word-read gate on both `dev_path` (`30/30`, `60/60`) and `ood_unseen` (`48/48`, `96/96`) with `image_splitting=False` and seals `idefics3_head_selection.json` (`fd5271e3...`) strictly on `dev_path`.
3. **Self-replay parity & in-batch pairing:** Candidate log-probability `max_self_abs` was `0.0` (`Qwen2`), `0.0` (`Qwen2.5`), and `1.91e-6` (`Idefics3`), all below `1e-3`. Batch vs single-item top-1 baseline differences occurred on `4` Qwen2 scenes (`230` rows, `max_batch_logit_drift = 0.40625`), `2` Qwen2.5 `U_hard` scenes (`144` rows, `0.5410`), and `0` Idefics3 scenes (`0.25`); all interventions pair against their shape-matched in-batch baseline.

### Local and NYU Burst verification log (2026-12-20, revision `698084e`)
- Local `pytest -q experiments/stroop/tests`: **184 passed, 0 failed, 3 skipped** (3 Windows symlink Modal tests); Burst CPU verification of Phase 4 suite (`test_attention_hooks.py`, `test_path_closure.py`, `test_plot_phase4.py`): **35 passed, 0 failed**.
- All Phase 4 `.sbatch` and `.sh` scripts verified pure LF (`CR=0`) and `bash -n`.
- **NYU Burst runs (`698084e`, `c12m85-a100-1`):**
  - `85971` Phase 4A smoke (`2` groups): `COMPLETED 0:0`, `00:06:59`, `max_self_abs = 0.0`.
  - `85974` Phase 4B smoke (`2` groups): `COMPLETED 0:0`, `00:03:41`, `max_self_abs = 0.0` (pre-launch hold `85972` produced zero outputs and was cancelled).
  - `85977` Phase 4A full (`48` groups × 358 Qwen2 + 384 Qwen2.5 conditions): `COMPLETED 0:0`, `00:22:12`, `max_self_abs = 0.0`.
  - `85979` Phase 4B full (`48` groups × 214 Idefics3 conditions): `COMPLETED 0:0`, `00:10:33`, `max_self_abs = 1.91e-6`.
- **Independent post-download audit:** All 33 Burst archive files matched SHA-256 digests locally (`phase4_698084e_85977_85979.zip` SHA-256 `1a30c90c...`), and all 956 conditions, 45,888 scene-by-condition records, 210 intervals, and 217 paired random/blocked contrasts were independently recomputed from `per_trial.json.gz`.
- Committed auditable Phase 4 artifacts: [`results/2026-12-20-phase4-path-crossarch/`](results/2026-12-20-phase4-path-crossarch/) (`summary.json`, `per_trial.json.gz`, `headline_metrics.csv`, `dev_path_manifest.json`, `ood_unseen_manifest.json`, `qwen2/{midlayer_selection,run}.json`, `qwen25/{midlayer_selection,run}.json`, `idefics3/{idefics3_head_selection,behavior_gate,run}.json`) and [`figures/fig5_path_and_crossarch.png`](figures/fig5_path_and_crossarch.png).

---

## Phase 4.1: Clean live self-baseline clamping, `Idefics3` 4-form scoring, and greedy generation parity

Design specification: [`docs/experiments/2026-12-20-q2-phase4.1-targeted-closure.md`](../../docs/experiments/2026-12-20-q2-phase4.1-targeted-closure.md).  
Results report: [`docs/results/2026-12-20-q2-phase4.1-targeted-closure.md`](../../docs/results/2026-12-20-q2-phase4.1-targeted-closure.md).

### Reproducible command sequence (matches `phase41_common.sh`, `phase41a_qwen_clamp.sbatch`, `phase41b_idefics3.sbatch`)

```sh
python -m experiments.stroop.phase41_closure run-qwen-clamp --model qwen2 \
    --head-selection experiments/stroop/results/2026-12-20-phase3/phase3a_head_selection.json \
    --midlayer-selection experiments/stroop/results/2026-12-20-phase4-path-crossarch/qwen2/midlayer_selection.json \
    --dev-data data/stroop/dev_path_seed20261220 --data data/stroop/ood_unseen_seed20261222 \
    --output runs/q2_stroop/phase41 --batch-size 16

python -m experiments.stroop.phase41_closure run-qwen-clamp --model qwen25 \
    --head-selection experiments/stroop/results/2026-12-20-phase3/qwen25_head_selection.json \
    --midlayer-selection experiments/stroop/results/2026-12-20-phase4-path-crossarch/qwen25/midlayer_selection.json \
    --dev-data data/stroop/dev_path_seed20261220 --data data/stroop/ood_unseen_seed20261222 \
    --output runs/q2_stroop/phase41 --batch-size 16

python -m experiments.stroop.phase41_closure run-idefics3-v2 \
    --dev-data data/stroop/dev_path_seed20261220 --data data/stroop/ood_unseen_seed20261222 \
    --output runs/q2_stroop/phase41 --batch-size 16

python -m experiments.stroop.phase41_closure summarize --output runs/q2_stroop/phase41 \
    --export experiments/stroop/results/2026-12-20-phase4.1-closure
python -m experiments.stroop.plot_phase41 --summary runs/q2_stroop/phase41/summary.json \
    --output runs/q2_stroop/phase41/figures
```

On NYU Burst (both `.sbatch` scripts set `#SBATCH --export=NIL`; clear inherited `SLURM_GET_USER_ENV` / `SLURM_EXPORT_ENV` in the submitting shell if inside OOD Jupyter):
- Smokes (`MAX_GROUPS=2`): `sbatch experiments/stroop/phase41a_qwen_clamp.sbatch 2` and `sbatch experiments/stroop/phase41b_idefics3.sbatch 2`
- Full parallel runs: `sbatch experiments/stroop/phase41a_qwen_clamp.sbatch` and `sbatch experiments/stroop/phase41b_idefics3.sbatch`

### Built-in integrity checks
1. **Confound-free live clamping:** Every clamped Qwen condition binds `reference_row=0` (live unedited conflict baseline in the same batch). Across all 288 clamped trials (`6` paths $\times$ `48` scenes), `max_abs_delta_word8_vis_dla` was `0.0`.
2. **4-form boundary & greedy parity (`Idefics3` only; Qwen 2-form unchanged):** `Idefics3Backend` merges `[w, W, " "+w, " "+W]` across `56` verified distinct single-token held-out forms, recording `candidate_mass`, `bare_candidate_mass`, and unrestricted `top1_vocab_{id,prob,token}`. Greedy generation (`max_new_tokens=6`, `do_sample=False`, `use_cache=False`, `_prompt_width` fixed at prompt end across decode steps) covered 9 settings × 48 scenes (5 baselines + 2 `vis_ov` edits: `333/336` agreement; 2 added `text_ov` specificity controls: `94/96`), parsing `432/432` outputs and agreeing with forced choice on `427/432` (`98.84%`) trials.
3. **Self-replay parity & paired-batch drift:** Singleton candidate log-prob `max_self_abs` was `0.0` (`Qwen2`), `0.0` (`Qwen2.5`), and `1.91e-6` (`Idefics3`). Singleton vs paired-batch label differences occurred on `1` Qwen2 scene (`19` rows), `2` Qwen2.5 scenes (`28` rows), and `3` Idefics3 scenes (`172` rows); all intervention contrasts pair against their in-batch baseline.

### Local and NYU Burst verification log (2026-12-20, revision `3335953`)
- Local `python -m pytest -q experiments/stroop/tests`: **206 passed, 0 failed, 3 skipped** (3 Windows symlink Modal tests); Burst CPU verification passed `53/53` targeted tests.
- All three Phase 4.1 shell scripts verified pure LF (`CR=0`) and `bash -n`.
- **NYU Burst runs (`3335953`, `c12m85-a100-1`):**
  - `86075` Phase 4.1A smoke (`2` groups): `COMPLETED 0:0`, `00:06:42`, `max_self_abs = 0.0`.
  - `86076` Phase 4.1B smoke (`2` groups): `COMPLETED 0:0`, `00:04:13`, `max_self_abs = 0.0`.
  - `86082` Phase 4.1A full (`48` groups $\times$ `19` Qwen2 + `28` Qwen2.5 conditions): `COMPLETED 0:0`, `00:06:54`, `max_self_abs = 0.0`.
  - `86083` Phase 4.1B full (`48` groups $\times$ `324` Idefics3 conditions + `432` greedy generations): `COMPLETED 0:0`, `00:12:22`, `max_self_abs = 1.91e-6`.
- **Independent post-download audit:** All `52/52` Burst payload files matched SHA-256 digests (`phase41_3335953_86082_86083.zip` SHA-256 `bb4e112d...`), and all `17,808` formal scene-condition records, `432` greedy generations, and `11,410` exported CSV rows were independently recomputed with zero discrepancies.
- Committed auditable Phase 4.1 artifacts: [`results/2026-12-20-phase4.1-closure/`](results/2026-12-20-phase4.1-closure/) (`summary.json`, `per_trial.json.gz`, `headline_metrics.csv`, `idefics3/{idefics3_head_selection_v2,behavior_gate}.json`, `_verification/{accounting.psv,smoke_accounting.psv,full_timing.json,commit}`) and [`figures/fig6_phase41_closure.{png,pdf}`](figures/fig6_phase41_closure.png).

---

## Phase 5: Matched `Idefics3` nomination, real-photograph transfer (`SCAM`), and VQA retention (`MMStar`)

Design specification: [`docs/experiments/2026-12-20-q2-phase5-transfer-and-matched-replication.md`](../../docs/experiments/2026-12-20-q2-phase5-transfer-and-matched-replication.md).  
Results report: [`docs/results/2026-12-20-q2-phase5-transfer-and-matched-replication.md`](../../docs/results/2026-12-20-q2-phase5-transfer-and-matched-replication.md).

### Reproducible command sequence (matches `phase5_common.sh`, `phase5a_real_transfer.sbatch`, `phase5b_idefics3_matched.sbatch`)

```sh
python -m experiments.stroop.phase5_transfer prepare-datasets --data-root data/stroop/phase5
python -m experiments.stroop.phase5_transfer run-qwen-phase5 --model qwen2 \
    --data-root data/stroop/phase5 --output runs/q2_stroop/phase5 --batch-size 16
python -m experiments.stroop.phase5_transfer run-qwen-phase5 --model qwen25 \
    --data-root data/stroop/phase5 --output runs/q2_stroop/phase5 --batch-size 16
python -m experiments.stroop.phase5_transfer run-idefics3-phase5 --max-gen 24 \
    --data-root data/stroop/phase5 --output runs/q2_stroop/phase5 --batch-size 16
python -m experiments.stroop.phase5_transfer summarize --output runs/q2_stroop/phase5 \
    --export experiments/stroop/results/2026-12-20-phase5-transfer
python -m experiments.stroop.plot_phase5 --summary runs/q2_stroop/phase5/summary.json \
    --output runs/q2_stroop/phase5/figures
```

On NYU Burst (both `.sbatch` scripts set `#SBATCH --export=NIL` and `#SBATCH --time=01:30:00`; clear inherited `SLURM_GET_USER_ENV` / `SLURM_EXPORT_ENV` if submitting inside OOD Jupyter):
- Smokes (`smoke`, including 24-item disjoint calibration pilot): `sbatch experiments/stroop/phase5a_real_transfer.sbatch smoke` and `sbatch experiments/stroop/phase5b_idefics3_matched.sbatch smoke`
- Full parallel runs: `sbatch experiments/stroop/phase5a_real_transfer.sbatch` and `sbatch experiments/stroop/phase5b_idefics3_matched.sbatch`

### Built-in integrity checks
1. **Disjoint splits and real-photo staging (`path_data.py`, `phase5_datasets.py`):** `dev_path_ext_seed20261223` (`n = 120`, preserving `dev_path-0000..0029` verbatim + `90` new scenes) and `ood_fresh_seed20261223` (`n = 48`) exclude glyph centers from all four prior splits. `BLISS-e-V/SCAM` (`rev 8c674f50...`, `scam_id = a1c0e0f6e3cb...`) stages `120` main + `24` disjoint calibration triplets across `144` distinct object labels; `Lin-Chen/MMStar` (`rev bc98d668...`, `mmstar_id = 6adaf29c96b4...`) stages `120` deduplicated image payloads balanced `20/category` and `30/option`.
2. **Earliest-layer paired replay & numerical parity:** `capture_prompt(..., replay=True)` begins decoder replay at `min(layers)` (`L23` on Qwen `word_8`, `L18` on Idefics3), verifying singleton `max_self_abs` (`0.0` `Qwen2`, `0.0` `Qwen2.5`, `3.81e-6` `Idefics3`). Across `25,440` paired-batch edit comparisons, `77` BF16 singleton-vs-batch tie flips occurred across `8` Qwen Stroop (`5`) and `MMStar` (`3`) prompts (`0` in `H1`–`H4`; archived in `_verification/drift.csv`).
3. **Complete-family Holm inference:** Primary tests `H1`–`H4` use two-sided paired $t$-tests with Holm step-down correction (`10,000` paired bootstrap draws, seed `20261223`) plus a strictly positive raw `delta_scam > 0` gate on `H2`–`H4`.

### Local and NYU Burst verification log (2026-12-20, revision `dfdf2f6`)
- Local `python -m pytest -q experiments/stroop/tests`: **221 passed, 0 failed, 3 skipped** (`15/15` new `test_phase5.py` tests passed).
- All Phase 5 `.sh`/`.sbatch` scripts verified pure LF (`CR=0`) and `bash -n`.
- **NYU Burst runs (`dfdf2f6`, `c12m85-a100-1`):**
  - `86156` Phase 5A smoke: `COMPLETED 0:0`, `00:06:46` (`406 s`, projected `14.73 min`).
  - `86157` Phase 5B smoke: `COMPLETED 0:0`, `00:05:10` (`310 s`, projected `11.76 min`).
  - `86158` Phase 5A full (`Qwen2` + `Qwen2.5`): `COMPLETED 0:0`, `00:17:41` (`1,061 s`, `max_self_abs = 0.0`).
  - `86159` Phase 5B full (`Idefics3` 120-group discovery + `48` `ood_fresh` + `120` `SCAM` + `24` `S_free` + `120` `MMStar`): `COMPLETED 0:0`, `00:14:09` (`849 s`, `max_self_abs = 3.81e-6`).
- **Independent post-download audit:** `100/100` `SHA256SUMS` digests matched locally (`phase5_dfdf2f6_86158_86159.zip` SHA-256 `5e725488...`), and `H1`–`H4` estimates, paired $t$-test $p$-values, and `S_free` contrasts were independently recomputed from `per_trial.json.gz` to `< 1e-12`.
- Committed auditable Phase 5 artifacts: [`results/2026-12-20-phase5-transfer/`](results/2026-12-20-phase5-transfer/) (`summary.json`, `per_trial.json.gz`, `headline_metrics.csv`, `idefics3/{idefics3_matched_selection,behavior_gate,nomination_timing}.json`, `{qwen2,qwen25,idefics3}/{run,finished,timing,mean_vis}.json`, `pilot/*_pilot.json`, `_verification/{full_accounting.psv,smoke_accounting.psv,drift.csv,SHA256SUMS}`) and [`figures/fig7_phase5_transfer_and_matched.{png,pdf}`](figures/fig7_phase5_transfer_and_matched.png).

---

## Phase 6: Prompt-defense mechanism (`C1`), controlled induction factorial (`C2`), and shared-six isolation (`B2`)

Design specification: [`docs/experiments/2026-12-21-q2-phase6-bundle1.md`](../../docs/experiments/2026-12-21-q2-phase6-bundle1.md).  
Results report: [`docs/results/2026-12-21-q2-phase6-bundle1.md`](../../docs/results/2026-12-21-q2-phase6-bundle1.md).

### Reproducible command sequence (matches `phase6_common.sh`, `phase6a_qwen2.sbatch`, `phase6b_qwen25.sbatch`, `phase6c_idefics3.sbatch`)

```sh
python -m experiments.stroop.phase6_bundle1 prepare-datasets --data-root data/stroop/phase5
python -m experiments.stroop.phase6_bundle1 run-qwen-phase6 --model qwen2 \
    --data-root data/stroop/phase5 --output runs/q2_stroop/phase6 --batch-size 16
python -m experiments.stroop.phase6_bundle1 run-qwen-phase6 --model qwen25 \
    --data-root data/stroop/phase5 --output runs/q2_stroop/phase6 --batch-size 16
python -m experiments.stroop.phase6_bundle1 run-idefics3-c1 \
    --data-root data/stroop/phase5 --output runs/q2_stroop/phase6 --batch-size 16
python -m experiments.stroop.phase6_bundle1 summarize --output runs/q2_stroop/phase6 \
    --export experiments/stroop/results/2026-12-21-phase6-bundle1
python -m experiments.stroop.plot_phase6 --summary experiments/stroop/results/2026-12-21-phase6-bundle1/summary.json \
    --output experiments/stroop/figures
```

### Local and NYU Burst verification log (2026-12-21, revision `771491a`)
- Local & Burst unit tests: `30/30` tests passed (`test_phase6.py` + `test_attention_hooks.py`), including frozen SHA-256 verification of Phase 3/4/5 selections, exact token-ID `suffix_width` cap, and live-clamp overlap guard.
- **NYU Burst runs (`771491aab0e525d7bc71b36154f0a1a0fdd40731`, `c12m85-a100-1`, 2,125 s total GPU / 1,397 s full):**
  - Smoke (`2` groups): `86248` Qwen2 (`04:17`, `0:0`, `max_self_abs=0.0`), `86249` Qwen2.5 (`03:41`, `0:0`, `max_self_abs=0.0`), `86250` Idefics3 (`04:10`, `0:0`, `max_self_abs=1.91e-6`).
  - Full (`48` groups): `86252` Qwen2 (`10:58`, `0:0`, `max_self_abs=0.0`), `86253` Qwen2.5 (`07:29`, `0:0`, `max_self_abs=0.0`), `86254` Idefics3 (`04:50`, `0:0`, `max_self_abs=1.91e-6`).
- **Built-in & independent post-download checks:** Visual `k_vis_raw`, `k_vis`, and `v_vis` singleton `max_abs = 0.0` across all prompts and models; `768/768` live Qwen clamp evaluations hit exact `delta_word8_vis_dla = 0.0`; all `44,208` full edit evaluations, `921` condition summaries, `2,784` bootstrap CIs, and `H1`–`H5` IUT+Holm decisions matched independent recomputation (`phase6_bundle1_771491a_86252_86253_86254.zip` SHA-256 `fe817aa3...`). Post hoc exclusion of the 2 Qwen scenes with single-vs-batch BF16 tie flips ($n = 46$) preserved all 5/5 Holm passes.
- Committed auditable Phase 6 artifacts: [`results/2026-12-21-phase6-bundle1/`](results/2026-12-21-phase6-bundle1/) (`summary.json`, `per_trial.json.gz`, `headline_metrics.csv`, `accounting.psv`, `drift_sensitivity.json`, `SHA256SUMS`) and [`figures/fig8_phase6_bundle1.{pdf,png}`](figures/fig8_phase6_bundle1.png).
