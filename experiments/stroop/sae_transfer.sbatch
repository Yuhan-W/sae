#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-sae-transfer
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/stroop/sae_transfer.py ]]; then
    printf 'Submit this job from the repository root.\n' >&2
    exit 1
fi
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
DATA="${DATA:-data/stroop/seed20261202}"
SAE_ROOT="${SAE_ROOT:-runs/q2_stroop/sae}"
CODES="${CODES:-runs/q2_stroop/sae_codes}"
PREPARED="${PREPARED:-$CODES/prepared}"
OUT="${OUT:-runs/q2_stroop/sae_transfer}"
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

run_args=(--data "$DATA" --sae-root "$SAE_ROOT" --prepared "$PREPARED" --codes "$CODES"
          --output "$OUT" --revision "$MODEL_REVISION")
if [[ -n "${LAYERS_A:-}" ]]; then run_args+=(--layers-a "$LAYERS_A"); fi
if [[ -n "${LAYERS_C:-}" ]]; then run_args+=(--layers-c "$LAYERS_C"); fi
if [[ -n "${BUDGET_PAIRS:-}" ]]; then run_args+=(--budget-pairs "$BUDGET_PAIRS"); fi
if [[ -n "${TOP_K:-}" ]]; then run_args+=(--top-k "$TOP_K"); fi
if [[ -n "${QUESTIONS:-}" ]]; then run_args+=(--questions "$QUESTIONS"); fi
if [[ -n "${SPLITS:-}" ]]; then run_args+=(--splits "$SPLITS"); fi
if [[ -n "$MAX_GROUPS" ]]; then run_args+=(--max-groups "$MAX_GROUPS"); fi
step run "$PY" -m experiments.stroop.sae_transfer run "${run_args[@]}"
step summarize "$PY" -m experiments.stroop.sae_transfer summarize --runs "$OUT"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
