#!/usr/bin/env bash
#SBATCH --job-name=q1-selection-smoke
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out

# Run pairs, sweep, and analysis end to end for a four-group smoke test only.
# Submit from the repository root with `sbatch experiments/visual_binding/selection_smoke.sbatch`.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/visual_binding/selection_sweep.py ]]; then
  printf 'Submit from the repository root.\n' >&2
  exit 1
fi

VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
if [[ -f "$VENV/bin/activate" ]]; then
  source "$VENV/bin/activate"
fi
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
OUT="${OUT:-runs/q1_selection/smoke_${SLURM_JOB_ID:-local}}"

date
hostname
nvidia-smi || true

step() {
  local name="$1"
  shift
  local start
  start=$(date +%s)
  "$@"
  printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}

step pairs "$PY" -m experiments.visual_binding.selection_pairs --output "$OUT/data" --dev-groups 4 --test-groups 4 --seed 20261130
step sweep "$PY" -m experiments.visual_binding.selection_sweep --data "$OUT/data" --output "$OUT/sweep" --layers 6,18 --groups-limit 4 --revision "$MODEL_REVISION" --device cuda --dtype bfloat16
step analyze "$PY" -m experiments.visual_binding.analyze_selection --sweep "$OUT/sweep" --output "$OUT/analysis" --split all

printf 'Smoke complete: %s\n' "$OUT"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
