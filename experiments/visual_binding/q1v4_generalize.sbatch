#!/usr/bin/env bash
#SBATCH --job-name=q1v4-generalize
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
[[ ! -f "$VENV/bin/activate" ]] || source "$VENV/bin/activate"
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
GROUPS_LIMIT="${GROUPS_LIMIT:-}"
LAYER="${LAYER:-21}"
group_args=()
if [[ -n "$GROUPS_LIMIT" ]]; then
  OUT="${OUT:-runs/q1_v4/generalize_${SLURM_JOB_ID:-local}}"
  group_args=(--groups-limit "$GROUPS_LIMIT")
else
  OUT="${OUT:-runs/q1_v4/generalize}"
fi
date
hostname
nvidia-smi || true
step() {
  local name="$1"; shift
  local start; start=$(date +%s)
  "$@"
  printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}
for condition in T S TS; do
  data="runs/q1_v4/data_$condition"
  if [[ ! -f "$data/manifest.json" ]]; then
    step "data_$condition" "$PY" -m experiments.visual_binding.selection_pairs_ood \
      --condition "$condition" --output "$data" --exclude-data runs/q1_selection/data_g60x60
  fi
done
step generalize "$PY" -m experiments.visual_binding.selection_steer_generalize \
  --original-data runs/q1_selection/data_g60x60 --conditions T,S,TS --output "$OUT" --layer "$LAYER" \
  --revision "$MODEL_REVISION" --device cuda --dtype bfloat16 ${group_args[@]+"${group_args[@]}"}
if [[ -n "${SLURM_JOB_ID:-}" ]]; then sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true; fi
date
