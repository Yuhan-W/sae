#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-phase3-prep
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/stroop/circuit.py ]]; then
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
if [[ -n "$MAX_GROUPS" ]]; then
    if [[ ! "$MAX_GROUPS" =~ ^([2-9]|[1-9][0-9]+)$ ]]; then
        printf 'Set MAX_GROUPS to at least 2 to include a color word and a matched neutral group per arm.\n' >&2
        exit 2
    fi
    suffix="_smoke_$MAX_GROUPS"
    smoke+=(--max-groups "$MAX_GROUPS")
fi
date; hostname
step() {
    local name="$1"
    shift
    local start
    start=$(date +%s)
    "$@"
    printf 'STEP %s seconds=%s\n' "$name" "$(( $(date +%s) - start ))"
}

OOD_DATA="${OOD_DATA:-data/stroop/ood_stylized_seed20261220$suffix}"
step generate "$PY" -m experiments.stroop.ood_stylized --output "$OOD_DATA" "${smoke[@]}"
step prefetch "$PY" -m experiments.stroop.replicate_qwen25 prefetch
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
