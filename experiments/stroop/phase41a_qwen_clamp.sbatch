#!/usr/bin/env bash
#SBATCH --job-name=q2-phase41a-qwen
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NIL
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MAX_GROUPS="${MAX_GROUPS:-${1:-}}"
source experiments/stroop/phase41_common.sh

PHASE3="experiments/stroop/results/2026-12-20-phase3"
PHASE4="experiments/stroop/results/2026-12-20-phase4-path-crossarch"
for model in qwen2 qwen25; do
    if [[ "$model" == qwen2 ]]; then
        heads="${QWEN2_HEAD_SELECTION:-$PHASE3/phase3a_head_selection.json}"
    else
        heads="${QWEN25_HEAD_SELECTION:-$PHASE3/qwen25_head_selection.json}"
    fi
    "${cmd[@]}" run-qwen-clamp --model "$model" --head-selection "$heads" \
        --midlayer-selection "$PHASE4/$model/midlayer_selection.json" "${common[@]}"
done
phase41_report
