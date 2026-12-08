#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-capture
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/stroop/capture.py ]]; then
    printf 'Submit this job from the repository root.\n' >&2
    exit 1
fi
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
DATA="${DATA:-data/stroop/seed20261202}"
OUT="${OUT:-runs/q2_stroop/acts}"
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

if [[ ! -f "$DATA/manifest.json" ]]; then
    step generate "$PY" -m experiments.stroop.dataset --output "$DATA"
fi
capture_args=(--data "$DATA" --output "$OUT" --revision "$MODEL_REVISION")
if [[ -n "$MAX_GROUPS" ]]; then capture_args+=(--max-groups "$MAX_GROUPS"); fi
step capture "$PY" -m experiments.stroop.capture "${capture_args[@]}"
if [[ -z "$MAX_GROUPS" ]]; then
    step geometry "$PY" -m experiments.stroop.geometry --acts "$OUT" --output "$GEO"
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
