#!/usr/bin/env bash
#SBATCH --job-name=q2-phase5a
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
#SBATCH --export=NIL
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source experiments/stroop/phase5_common.sh
exec 7>"$OUT/.phase5a.lock"
if [[ "$PY" != echo ]]; then flock -x 7; fi
phase5_prepare
for model in qwen2 qwen25; do
    "${cmd[@]}" run-qwen-phase5 --model "$model" "${common[@]}"
done
phase5_report
