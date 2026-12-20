#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-phase3b
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/stroop/circuit.py ]]; then
    printf 'Submit this job from the repository root.\n' >&2
    exit 1
fi
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
MAX_GROUPS="${MAX_GROUPS:-}"
suffix=""
smoke=()
if [[ -n "$MAX_GROUPS" ]]; then
    suffix="_smoke_$MAX_GROUPS"
    smoke+=(--max-groups "$MAX_GROUPS")
fi
date; hostname; nvidia-smi || true
step() {
    local name="$1"
    shift
    local start
    start=$(date +%s)
    "$@"
    printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}

DATA="${DATA:-data/stroop/seed20261202}"
BATCH_SIZE="${BATCH_SIZE:-16}"
SAE_ROOT="${SAE_ROOT:-runs/q2_stroop/sae_v6_mw}"
PREPARED="${PREPARED:-runs/q2_stroop/sae_codes_v6_mw/prepared}"
OUT="${OUT:-runs/q2_stroop/phase3b$suffix}"
CIRCUIT="${CIRCUIT:-runs/q2_stroop/phase3a$suffix}"
GEO="${GEO:-runs/q2_stroop/geometry}"
LATENT_GEOMETRY="${LATENT_GEOMETRY:-runs/q2_stroop/geometry_v7/geometry.json}"
OOD_DATA="${OOD_DATA:-data/stroop/ood_stylized_seed20261220$suffix}"
if [[ ! -f "$OOD_DATA/manifest.json" && -n "$suffix" ]]; then
    OOD_DATA="data/stroop/ood_stylized_seed20261220"
fi
common=(--output "$OUT" --batch-size "$BATCH_SIZE" "${smoke[@]}")
replica=()
if [[ -n "${MAX_DEV_GROUPS:-}" ]]; then replica+=(--max-dev-groups "$MAX_DEV_GROUPS"); fi
if [[ -n "${MAX_TEST_GROUPS:-}" ]]; then replica+=(--max-test-groups "$MAX_TEST_GROUPS"); fi
ood=(--geometry "$GEO" --head-selection "${HEAD_SELECTION:-$CIRCUIT/head_selection.json}")
if [[ "${USE_SAE:-1}" == 1 ]]; then ood+=(--sae-root "$SAE_ROOT" --prepared "$PREPARED"); fi
if [[ "${SKIP_QWEN25:-0}" != 1 ]]; then
    step qwen25 "$PY" -m experiments.stroop.replicate_qwen25 qwen25 --data "$DATA" \
        "${common[@]}" "${replica[@]}"
fi
step ood "$PY" -m experiments.stroop.replicate_qwen25 ood-transfer --data "$OOD_DATA" \
    "${common[@]}" "${ood[@]}"
step summarize "$PY" -m experiments.stroop.replicate_qwen25 summarize --output "$OUT"
step figures "$PY" -m experiments.stroop.plot_summary --circuit "$CIRCUIT/summary.json" \
    --replication "$OUT/summary.json" --geometry "$LATENT_GEOMETRY" --output "${FIGURES:-$OUT/figures}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
