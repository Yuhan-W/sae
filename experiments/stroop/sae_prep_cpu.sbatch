#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-sae-prep
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/stroop/sae_collect.py ]]; then
    printf 'Submit this job from the repository root.\n' >&2
    exit 1
fi
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
DATA="${DATA:-data/stroop/sae_train_seed20261202}"
OUT="${OUT:-runs/q2_stroop/sae_collect_v4}"
SHAPE_DATA="${SHAPE_DATA:-data/visual_binding/seed20261115_g200}"
SHAPE_COLLECTION="${SHAPE_COLLECTION:-runs/sae_analysis/qwen2vl7b_seed20261115_g200_full}"
SHAPE_LAYER="${SHAPE_LAYER:-6}"
PER_WORD_FONT="${PER_WORD_FONT:-4}"
step() {
    local name="$1"
    shift
    local start
    start=$(date +%s)
    "$@"
    printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}

case "${PREP:-dataset}" in
    dataset)
        if [[ ! -f "$DATA/manifest.json" ]]; then
            step generate "$PY" -m experiments.stroop.dataset --output "$DATA" --splits sae_train
        fi
        exit 0
        ;;
    shape)
        "$PY" -m experiments.stroop.sae_collect check --data "$DATA" --output "$OUT" \
            --per-word-font "$PER_WORD_FONT"
        ;;
    *)
        printf 'Set PREP to dataset or shape.\n' >&2
        exit 2
        ;;
esac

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
        --match-shards "$OUT/visual" --output "$shape_output" --cap-to-available
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
