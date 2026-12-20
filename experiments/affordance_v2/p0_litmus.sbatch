#!/bin/bash
#SBATCH --job-name=q4-v2-p0
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --export=NIL
#SBATCH --output=experiments/affordance_v2/%x-%j.out
set -euo pipefail

# With NIL, pass overrides after the script name, e.g. MAX_GROUPS=4 'MODELS=qwen2 qwen3'.
export PATH="${PATH:-/usr/local/bin:/usr/bin:/bin}"
export USER="${USER:-$(id -un)}"
export HOME="${HOME:-/home/$USER}"
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
pkg=experiments/affordance_v2
if [[ ! -r "$pkg/litmus.py" ]]; then
    printf 'Submit this job from the repository root.\n' >&2
    exit 1
fi
for assignment in "$@"; do
    case "$assignment" in
        MAX_GROUPS=*|MODELS=*|BATCH_SIZE=*|VENV=*|HF_HOME=*|PY=*|DATA=*|OUT=*|EXPORT=*)
            export "$assignment" ;;
        *) printf 'Unknown argument %s\n' "$assignment" >&2; exit 2 ;;
    esac
done
VENV="${VENV:-/scratch/$USER/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
export MPLCONFIGDIR="$PWD/$pkg/.work/matplotlib"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
MAX_GROUPS="${MAX_GROUPS:-60}"
MODELS="${MODELS:-qwen2 qwen25 qwen3}"
if [[ ! "$MAX_GROUPS" =~ ^[1-9][0-9]*$ ]] || (( MAX_GROUPS > 60 )); then
    printf 'MAX_GROUPS must be an integer from 1 to 60.\n' >&2
    exit 2
fi
read -ra models <<< "$MODELS"
if (( ${#models[@]} == 0 )); then printf 'No models selected.\n' >&2; exit 2; fi
suffix=""
if (( MAX_GROUPS < 60 )); then suffix="_smoke_$MAX_GROUPS"; fi
DATA="${DATA:-$pkg/data/p0_seed20261222$suffix}"
OUT="${OUT:-$pkg/runs/p0$suffix}"
EXPORT="${EXPORT:-$pkg/results/p0$suffix}"

date
hostname
nvidia-smi || true
step() {
    local label="$1" start=$SECONDS
    shift
    "$@"
    printf 'STEP %s seconds=%s\n' "$label" "$((SECONDS - start))"
}
cmd=("$PY" -m experiments.affordance_v2.litmus)
step generate "$PY" -m experiments.affordance_v2.stimuli generate --output "$DATA" --max-groups "$MAX_GROUPS"
for model in "${models[@]}"; do
    step "$model" "${cmd[@]}" run --model "$model" --data "$DATA" --output "$OUT" \
        --batch-size "${BATCH_SIZE:-16}" --max-groups "$MAX_GROUPS"
done
step summarize "${cmd[@]}" summarize --output "$OUT" --models "${models[@]}" --export "$EXPORT"
step figures "$PY" -m experiments.affordance_v2.plot_litmus --summary "$EXPORT/summary.json" --output "$EXPORT"
(cd "$EXPORT" && sha256sum -c SHA256SUMS && sha256sum -c fig1_p0_litmus.sha256)
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
