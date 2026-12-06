#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-sae-collect
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/stroop/sae_collect.py ]]; then
    printf 'Submit this job from the repository root.\n' >&2
    exit 1
fi
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
DATA="${DATA:-data/stroop/sae_train_seed20261202}"
OUT="${OUT:-runs/q2_stroop/sae_collect}"
C4_TEXT="${C4_TEXT:-data/generic_text/c4_validation_00000.txt}"
GENERIC_OUT="${GENERIC_OUT:-runs/q2_stroop/generic}"
GENERIC_LAYERS="${GENERIC_LAYERS:-24}"
SHAPE_DATA="${SHAPE_DATA:-data/visual_binding/seed20261115_g200}"
SHAPE_COLLECTION="${SHAPE_COLLECTION:-runs/sae_analysis/qwen2vl7b_seed20261115_g200_full}"
SHAPE_LAYER="${SHAPE_LAYER:-6}"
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
    step generate "$PY" -m experiments.stroop.dataset --output "$DATA" --splits sae_train
fi
collect_args=(--data "$DATA" --output "$OUT" --revision "$MODEL_REVISION")
if [[ -n "$MAX_GROUPS" ]]; then collect_args+=(--max-groups "$MAX_GROUPS"); fi
step collect "$PY" -m experiments.stroop.sae_collect collect "${collect_args[@]}"
if [[ -z "$MAX_GROUPS" ]]; then
    if [[ ! -f "$GENERIC_OUT/run.json" ]]; then
        # run.json is written last; leftover arrays from an interrupted run are replaced.
        step generic "$PY" -m experiments.visual_binding.collect_generic_text --text "$C4_TEXT" \
            --output "$GENERIC_OUT" --layers "$GENERIC_LAYERS" --max-tokens 400000 \
            --revision "$MODEL_REVISION" --overwrite
    fi
    shape_output="$OUT/shape_L${SHAPE_LAYER}.npy"
    if [[ ! -f "$shape_output" || ! -f "${shape_output%.npy}.json" ]] ||
        ! "$PY" -c '
import sys
from pathlib import Path
from experiments.stroop.sae_collect import count_training_rows
from experiments.visual_binding.common import file_hash, read_json

path = Path(sys.argv[1])
record = read_json(path.with_suffix(".json"))
stale = (record["sha256"] != file_hash(path)
         or record["requested"] != count_training_rows(sys.argv[2], int(sys.argv[3]))
         or record["layer"] != int(sys.argv[3])
         or record["data"] != sys.argv[4] or record["collection"] != sys.argv[5])
sys.exit(stale)
' "$shape_output" "$OUT/visual" "$SHAPE_LAYER" "$SHAPE_DATA" "$SHAPE_COLLECTION"; then
        step shape "$PY" -m experiments.stroop.sae_collect export-collection --data "$SHAPE_DATA" \
            --collection "$SHAPE_COLLECTION" --layer "$SHAPE_LAYER" --splits train \
            --match-shards "$OUT/visual" --output "$shape_output"
    fi
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
