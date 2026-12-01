#!/usr/bin/env bash
#SBATCH --job-name=q1v2-train
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
[[ ! -f "$VENV/bin/activate" ]] || source "$VENV/bin/activate"
PY="${PY:-python}"
ARM="${ARM:?Set ARM to A, B, or C}"
LAYER="${LAYER:-21}"
SEED="${SEED:-0}"
STEPS="${STEPS:-6000}"
MAX_EXTRA="${MAX_EXTRA:-}"
case "$ARM" in A|B|C) ;; *) printf 'ARM must be A, B, or C.\n' >&2; exit 2 ;; esac
OUTDIR="runs/q1_v2/sae/L${LAYER}_arm${ARM}_s${SEED}"
ARGS=(--text-shards runs/q1_v2/text --layer "$LAYER" --steps "$STEPS" --seed "$SEED" --checkpoint-every 1000 --device cuda --data-on-device --output "$OUTDIR")
if [[ "$ARM" == B || "$ARM" == C ]]; then ARGS+=(--aux-coef 0.25 --aux-k 256 --resample-every 1000); fi
if [[ "$ARM" == C ]]; then
  ARGS+=(--extra-train-tokens "runs/q1_v2/generic/layer_${LAYER}.npy" --extra-val-fraction 0.05)
  [[ -z "$MAX_EXTRA" ]] || ARGS+=(--max-extra-tokens "$MAX_EXTRA")
fi
[[ ! -f "$OUTDIR/train_state.pt" ]] || ARGS+=(--resume)
date
hostname
nvidia-smi || true
step() {
  local name="$1"; shift
  local start; start=$(date +%s)
  "$@"
  printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}
step train "$PY" -m experiments.sae_analysis.train "${ARGS[@]}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true; fi
date
