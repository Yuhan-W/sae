#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-sae-generic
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
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
C4_TEXT="${C4_TEXT:-data/generic_text/c4_validation_00000.txt}"
GENERIC_OUT="${GENERIC_OUT:-runs/q2_stroop/generic_v4}"
GENERIC_LAYERS="${GENERIC_LAYERS:-21,24}"

date; hostname; nvidia-smi || true
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 \
    > "${UTIL_LOG:-gpu_util-${SLURM_JOB_ID:-local}.csv}" 2>&1 &
util_pid=$!
trap 'kill "$util_pid" 2>/dev/null || true' EXIT

verify_c4() {
    "$PY" - "$GENERIC_OUT" "$GENERIC_LAYERS" "$MODEL_REVISION" <<'PYTHON'
import json
from pathlib import Path
import sys

import numpy as np

directory = Path(sys.argv[1])
try:
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    layer_list = run["args"]["layers"]
    if isinstance(layer_list, str):
        layer_list = layer_list.split(",")
    recorded_layers = set(map(int, layer_list))
    expected_shape = (run["n_tokens"], run["d"])
    if min(expected_shape) < 1 or run["args"]["revision"] != sys.argv[3]:
        raise ValueError("incompatible model revision or empty activations")
    for layer in map(int, sys.argv[2].split(",")):
        if layer not in recorded_layers:
            raise ValueError(f"layer {layer} is missing from the run record")
        path = directory / f"layer_{layer}.npy"
        rows = np.load(path, mmap_mode="r", allow_pickle=False)
        if rows.shape != expected_shape or rows.dtype != np.float16:
            raise ValueError(f"unexpected shape or data type in {path.name}")
except (OSError, KeyError, TypeError, ValueError) as error:
    sys.exit(f"Could not verify C4 activations in {directory}: {error}")
print(f"Verified C4 layers {sys.argv[2]} in {directory}.")
PYTHON
}

# Serialize verification and replacement so two C4 jobs never overwrite the same arrays.
mkdir -p "$GENERIC_OUT"
if command -v flock >/dev/null 2>&1; then
    exec 9> "$GENERIC_OUT/.lock"
    flock 9
fi
if [[ ! -f "$GENERIC_OUT/run.json" ]] || ! verify_c4; then
    # Invalidate the previous completion record before replacing any arrays.
    # The collector publishes the new record after saving all requested layers.
    rm -f -- "$GENERIC_OUT/run.json"
    "$PY" -m experiments.visual_binding.collect_generic_text --text "$C4_TEXT" \
        --output "$GENERIC_OUT" --layers "$GENERIC_LAYERS" --max-tokens 400000 \
        --revision "$MODEL_REVISION" --overwrite
    verify_c4
fi
date
