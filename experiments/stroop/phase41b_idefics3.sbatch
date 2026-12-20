#!/usr/bin/env bash
#SBATCH --job-name=q2-phase41b-idefics3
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

options=()
if [[ "${IMAGE_SPLITTING:-0}" == 1 ]]; then options+=(--image-splitting); fi
"${cmd[@]}" run-idefics3-v2 "${common[@]}" "${options[@]}"
phase41_report
