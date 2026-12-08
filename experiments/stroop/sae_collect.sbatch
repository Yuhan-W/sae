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
OUT="${OUT:-runs/q2_stroop/sae_collect_v4}"
MAX_GROUPS="${MAX_GROUPS:-}"
PER_WORD_FONT="${PER_WORD_FONT:-4}"
if [[ ! -f "$DATA/manifest.json" ]]; then
    printf 'Missing %s/manifest.json. Run sae_prep_cpu.sbatch with PREP=dataset first.\n' "$DATA" >&2
    exit 1
fi
date; hostname; nvidia-smi || true
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 \
    > "${UTIL_LOG:-gpu_util-${SLURM_JOB_ID:-local}.csv}" 2>&1 &
util_pid=$!
trap 'kill "$util_pid" 2>/dev/null || true' EXIT
gpu_devices=()
IFS=, read -r -a gpu_devices <<< "${CUDA_VISIBLE_DEVICES:-}"
if (( ${#gpu_devices[@]} > 0 )); then
    visible_gpus=${#gpu_devices[@]}
else
    visible_gpus=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ') || visible_gpus=1
fi
NUM_GPUS="${NUM_GPUS:-$visible_gpus}"
if [[ ! "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] ||
    (( NUM_GPUS > visible_gpus )); then
    printf 'NUM_GPUS must be between 1 and %s for this allocation.\n' "$visible_gpus" >&2
    exit 2
fi
step() {
    local name="$1"
    shift
    local start
    start=$(date +%s)
    "$@" || return $?
    printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}

collect_args=(--data "$DATA" --output "$OUT" --revision "$MODEL_REVISION" --per-word-font "$PER_WORD_FONT")
if [[ -n "$MAX_GROUPS" ]]; then collect_args+=(--max-groups "$MAX_GROUPS"); fi
if (( NUM_GPUS > 1 )); then
    pids=()
    for (( g=0; g<NUM_GPUS; g++ )); do
        CUDA_VISIBLE_DEVICES="${gpu_devices[g]:-$g}" step "collect_worker_${g}" \
            "$PY" -m experiments.stroop.sae_collect collect "${collect_args[@]}" \
            --num-workers "$NUM_GPUS" --worker-index "$g" &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=$?
    done
    if (( failed != 0 )); then exit "$failed"; fi
else
    CUDA_VISIBLE_DEVICES="${gpu_devices[0]:-0}" step collect \
        "$PY" -m experiments.stroop.sae_collect collect "${collect_args[@]}"
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
