#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-phase35
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/stroop/counterfactual.py ]]; then
    printf 'Submit this job from the repository root.\n' >&2
    exit 1
fi
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
MAX_GROUPS="${MAX_GROUPS:-}"
suffix=""
smoke=()
archive=()
if [[ -n "$MAX_GROUPS" ]]; then
    if [[ ! "$MAX_GROUPS" =~ ^[1-9][0-9]*$ ]] || (( MAX_GROUPS < 2 )); then
        printf 'MAX_GROUPS must be an integer of at least 2.\n' >&2
        exit 1
    fi
    suffix="_smoke_$MAX_GROUPS"
    smoke+=(--max-groups "$MAX_GROUPS")
else
    archive+=(--export "${EXPORT:-experiments/stroop/results/2026-12-20-phase3.5-counterfactual}")
fi
DATA="${DATA:-data/stroop/confirm_fresh_seed20261221$suffix}"
OUT="${OUT:-runs/q2_stroop/phase35$suffix}"
FROZEN="experiments/stroop/results/2026-12-20-phase3"
QWEN2_HEAD_SELECTION="${QWEN2_HEAD_SELECTION:-$FROZEN/phase3a_head_selection.json}"
QWEN25_HEAD_SELECTION="${QWEN25_HEAD_SELECTION:-$FROZEN/qwen25_head_selection.json}"
for selection in "$QWEN2_HEAD_SELECTION" "$QWEN25_HEAD_SELECTION"; do
    if [[ ! -r "$selection" ]]; then
        printf 'Missing frozen Phase 3 selection %s\n' "$selection" >&2
        exit 1
    fi
done
date; hostname; nvidia-smi || true
step() {
    local name="$1"
    shift
    local start
    start=$(date +%s)
    "$@"
    printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}

cmd=("$PY" -m experiments.stroop.counterfactual)
common=(--data "$DATA" --output "$OUT" --batch-size "${BATCH_SIZE:-16}" "${smoke[@]}")
step generate "${cmd[@]}" generate --output "$DATA" "${smoke[@]}"
step qwen2 "${cmd[@]}" run --model qwen2 --head-selection "$QWEN2_HEAD_SELECTION" "${common[@]}"
step qwen25 "${cmd[@]}" run --model qwen25 --head-selection "$QWEN25_HEAD_SELECTION" "${common[@]}"
step summarize "${cmd[@]}" summarize --output "$OUT" "${archive[@]}"
step figures "$PY" -m experiments.stroop.plot_phase35 --summary "$OUT/summary.json" \
    --output "${FIGURES:-$OUT/figures}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
