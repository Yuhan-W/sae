#!/usr/bin/env bash
#SBATCH --job-name=q1v2-eval
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
[[ ! -f "$VENV/bin/activate" ]] || source "$VENV/bin/activate"
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
SAES_L21="${SAES_L21:?Set SAES_L21 to one or more layer-21 checkpoints}"
SAES_L12="${SAES_L12:-}"
date
hostname
nvidia-smi || true
step() {
  local name="$1"; shift
  local start; start=$(date +%s)
  "$@"
  printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}
# shellcheck disable=SC2206
L21=( $SAES_L21 )
step decompose_final21 "$PY" -m experiments.visual_binding.selection_decompose --data runs/q1_selection/data_g60x60 --site final --layer 21 --sae-checkpoints "${L21[@]}" --output runs/q1_v2/decomp_final21 --revision "$MODEL_REVISION" --device cuda --dtype bfloat16
if [[ "${RUN_P12:-0}" == 1 ]]; then
  [[ -n "$SAES_L12" ]] || { printf 'Set SAES_L12 when RUN_P12=1.\n' >&2; exit 2; }
  # shellcheck disable=SC2206
  L12=( $SAES_L12 )
  step decompose_position12 "$PY" -m experiments.visual_binding.selection_decompose --data runs/q1_selection/data_g60x60 --site position --layer 12 --sae-checkpoints "${L12[@]}" --output runs/q1_v2/decomp_position12 --revision "$MODEL_REVISION" --device cuda --dtype bfloat16
fi
step directions "$PY" -m experiments.visual_binding.selection_direction_compare --data runs/q1_selection/data_g60x60 --output runs/q1_v2/dirs --sae-checkpoints "${L21[@]}" --revision "$MODEL_REVISION" --device cuda --dtype bfloat16 --layers-final 21 --layer-position-early 12
if [[ -n "${SLURM_JOB_ID:-}" ]]; then sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true; fi
date
