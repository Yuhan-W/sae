#!/usr/bin/env bash
#SBATCH --job-name=q2-phase5b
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
exec 7>"$OUT/.phase5b.lock"
if [[ "$PY" != echo ]]; then flock -x 7; fi
phase5_prepare
"${cmd[@]}" run-idefics3-phase5 --max-gen "${MAX_GEN:-24}" "${common[@]}"
phase5_report
