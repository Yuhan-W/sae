#!/usr/bin/env bash
#SBATCH --job-name=q1v2-smoke
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/visual_binding/selection_pairs.py ]]; then
  printf 'Submit from the repository root.\n' >&2
  exit 1
fi
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
[[ ! -f "$VENV/bin/activate" ]] || source "$VENV/bin/activate"
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
OUT="${OUT:-runs/q1_v2/smoke_${SLURM_JOB_ID:-local}}"
GENERIC_TEXT="${GENERIC_TEXT:-data/generic_text/*.txt}"
date
hostname
nvidia-smi || true
step() {
  local name="$1"; shift
  local start; start=$(date +%s)
  "$@"
  printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}
step pairs "$PY" -m experiments.visual_binding.selection_pairs --output "$OUT/train_pairs" --dev-groups 8 --test-groups 0 --seed 20261202
step collect_text "$PY" -m experiments.visual_binding.selection_collect_text --data "$OUT/train_pairs" --output "$OUT/text" --layers 12,21 --shard-size 4 --revision "$MODEL_REVISION" --device cuda --dtype bfloat16
# shellcheck disable=SC2086
step generic "$PY" -m experiments.visual_binding.collect_generic_text --text ${GENERIC_TEXT} --output "$OUT/generic" --layers 12,21 --max-tokens 20000 --revision "$MODEL_REVISION" --device cuda --dtype bfloat16
step train "$PY" -m experiments.sae_analysis.train --text-shards "$OUT/text" --layer 21 --steps 200 --extra-train-tokens "$OUT/generic/layer_21.npy" --extra-val-fraction 0.1 --aux-coef 0.25 --aux-k 256 --resample-every 50 --output "$OUT/sae_l21"
step directions "$PY" -m experiments.visual_binding.selection_direction_compare --data runs/q1_selection/data_g60x60 --output "$OUT/dirs" --groups-limit 4 --sae-checkpoints "$OUT/sae_l21/sae.pt" --revision "$MODEL_REVISION" --device cuda --dtype bfloat16 --layers-final 21 --layer-position-early 12
printf 'Smoke complete: %s\n' "$OUT"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true; fi
date
