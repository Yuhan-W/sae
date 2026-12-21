#!/usr/bin/env bash
#SBATCH --job-name=q2-phase6b-q25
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
source experiments/stroop/phase6_common.sh
exec 7>"$OUT/.phase6b.lock"
if [[ "$PY" != echo ]]; then flock -x 7; fi
phase6_prepare
"${cmd[@]}" run-qwen-phase6 --model qwen25 "${common[@]}"
phase6_report
