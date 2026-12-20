#!/usr/bin/env bash
#SBATCH --job-name=q2-phase4a-qwen
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NIL
set -euo pipefail
# With --export=NIL, pass the smoke limit as a positional argument (e.g. 2).
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MAX_GROUPS="${MAX_GROUPS:-${1:-}}"
source experiments/stroop/phase4_common.sh

FROZEN="experiments/stroop/results/2026-12-20-phase3"
for model in qwen2 qwen25; do
    if [[ "$model" == qwen2 ]]; then
        selection="${QWEN2_HEAD_SELECTION:-$FROZEN/phase3a_head_selection.json}"
    else
        selection="${QWEN25_HEAD_SELECTION:-$FROZEN/qwen25_head_selection.json}"
    fi
    if [[ ! -r "$selection" ]]; then
        printf 'Missing frozen Phase 3 selection %s\n' "$selection" >&2
        exit 1
    fi
    "${cmd[@]}" discover-midlayer --model "$model" --data "$DEV" "${common[@]}"
    "${cmd[@]}" run-qwen --model "$model" --data "$OOD" --dev-data "$DEV" \
        --head-selection "$selection" --midlayer-selection "$OUT/$model/midlayer_selection.json" "${common[@]}"
done
phase4_report
