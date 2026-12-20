#!/usr/bin/env bash
#SBATCH --job-name=q2-phase4b-idefics3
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

options=()
if [[ "${IMAGE_SPLITTING:-0}" == 1 ]]; then options+=(--image-splitting); fi
"${cmd[@]}" run-idefics3 --data "$OOD" --dev-data "$DEV" "${options[@]}" "${common[@]}"
phase4_report
