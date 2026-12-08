#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-sae-splice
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
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
MODEL_REVISION="${MODEL_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
DATA="${DATA:-data/stroop/seed20261202}"
SAE_ROOT="${SAE_ROOT:-runs/q2_stroop/sae}"
OUT="${OUT:-$SAE_ROOT/splice}"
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
# Refuse any multi-GPU allocation, even with NUM_GPUS=1: splice uses one GPU, and an idle
# second GPU is the suspected trigger for Burst's low-utilization cancellation.
if (( visible_gpus > 1 )); then
    printf 'Submit splice on c12m85-a100-1 with one GPU. Concurrent runs share run.json.\n' >&2
    exit 2
fi
args=(--data "$DATA" --sae-root "$SAE_ROOT" --output "$OUT" --revision "$MODEL_REVISION"
      --names "${NAMES:-a6,a12,c21,c24}" --seeds "${SEEDS:-0,1,2}")
if [[ -n "${MAX_GROUPS:-}" ]]; then args+=(--max-groups "$MAX_GROUPS"); fi
"$PY" -m experiments.stroop.sae_splice run "${args[@]}"
"$PY" -m experiments.stroop.sae_splice summarize --runs "$OUT"
if [[ -n "${COLLECT:-}" ]]; then
    "$PY" -m experiments.stroop.sae_summary --sae-root "$SAE_ROOT" --collect-root "$COLLECT" \
        --output "$SAE_ROOT" --splice "$OUT/splice_summary.json"
fi
