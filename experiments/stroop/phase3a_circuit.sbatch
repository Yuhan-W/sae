#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-phase3a
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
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
OUT="${OUT:-runs/q2_stroop/phase3a$suffix}"
run_args=(--data "$DATA" --output "$OUT" --batch-size "$BATCH_SIZE" "${smoke[@]}")
bridge=(--sae-root "$SAE_ROOT" --prepared "$PREPARED" --bridge-k "${BRIDGE_K:-8}")
if [[ "${CAUSAL_GPU:-1}" == 1 ]]; then bridge+=(--causal-gpu); fi
step discover "$PY" -m experiments.stroop.circuit discover "${run_args[@]}"
step test "$PY" -m experiments.stroop.circuit test "${run_args[@]}"
step bridge "$PY" -m experiments.stroop.circuit sae-bridge "${run_args[@]}" "${bridge[@]}"
step summarize "$PY" -m experiments.stroop.circuit summarize --output "$OUT"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
