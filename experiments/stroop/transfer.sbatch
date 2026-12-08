#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-transfer
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/stroop/transfer.py ]]; then
    printf 'Submit this job from the repository root.\n' >&2
    exit 1
fi
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
DATA="${DATA:-data/stroop/seed20261202}"
MODE="${MODE:?Set MODE to sweep or test.}"
if [[ "$MODE" != sweep && "$MODE" != test ]]; then
    printf 'MODE must be sweep or test.\n' >&2
    exit 1
fi
ACTS="${ACTS:-runs/q2_stroop/acts}"
OUT="${OUT:-runs/q2_stroop/transfer_${MODE}}"
GEO="${GEO:-runs/q2_stroop/geometry}"
MAX_GROUPS="${MAX_GROUPS:-}"
date; hostname; nvidia-smi || true
step() {
    local name="$1"
    shift
    local start
    start=$(date +%s)
    "$@"
    printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}

run_args=(--mode "$MODE" --data "$DATA" --directions "$GEO" --output "$OUT" --revision "$MODEL_REVISION" --acts "$ACTS")
if [[ -n "${LAYERS_A:-}" ]]; then run_args+=(--layers-a "$LAYERS_A"); fi
if [[ -n "${LAYERS_B:-}" ]]; then run_args+=(--layers-b "$LAYERS_B"); fi
if [[ -n "${LAYERS_C:-}" ]]; then run_args+=(--layers-c "$LAYERS_C"); fi
if [[ -n "$MAX_GROUPS" ]]; then run_args+=(--max-groups "$MAX_GROUPS"); fi
step run "$PY" -m experiments.stroop.transfer run "${run_args[@]}"
step summarize "$PY" -m experiments.stroop.transfer summarize --runs "$OUT"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
