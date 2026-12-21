#!/usr/bin/env bash
#SBATCH --export=NIL
# Source from the repository root. Pass a positional 2 for a separate smoke run.
set -euo pipefail
export PATH="${PATH:-/usr/local/bin:/usr/bin:/bin}"
export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "$USER" | cut -d: -f6)}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
export MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
VENV="${VENV:-/scratch/$USER/venv-sae}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
smoke=()
archive=()
suffix=""
EXPORT="${EXPORT:-experiments/stroop/results/2026-12-20-phase4.1-closure}"
if [[ -n "$MAX_GROUPS" ]]; then
    if [[ ! "$MAX_GROUPS" =~ ^[1-9][0-9]*$ ]] || (( MAX_GROUPS < 2 )); then
        printf 'MAX_GROUPS must be an integer of at least 2.\n' >&2
        exit 1
    fi
    suffix="_smoke_$MAX_GROUPS"
    smoke+=(--max-groups "$MAX_GROUPS")
else
    archive+=(--export "$EXPORT")
fi
DEV="${DEV:-data/stroop/dev_path_seed20261220$suffix}"
OOD="${OOD:-data/stroop/ood_unseen_seed20261222$suffix}"
OUT="${OUT:-runs/q2_stroop/phase41$suffix}"
cmd=("$PY" -m experiments.stroop.phase41_closure)
common=(--dev-data "$DEV" --data "$OOD" --output "$OUT" --batch-size "${BATCH_SIZE:-16}" "${smoke[@]}")
date
hostname
nvidia-smi || true
[[ -d "$OUT" ]] || mkdir -p "$OUT"
# Preserve existing Phase 4 inputs. The runner authenticates their manifests and files.
prepare_split() {
    (
        if command -v flock >/dev/null; then flock -x 8; fi
        if [[ ! -f "$2/manifest.json" ]]; then
            "$PY" -m experiments.stroop.path_closure generate --split "$1" --output "$2" "${smoke[@]}"
        fi
    ) 8>"$OUT/.prepare.lock"
}
prepare_split dev_path "$DEV"
prepare_split ood_unseen "$OOD"

phase41_report() {
    (
        if command -v flock >/dev/null; then
            flock -x 9
        elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
            printf 'The shared Slurm snapshot requires flock.\n' >&2
            exit 1
        fi
        "${cmd[@]}" summarize --output "$OUT" "${archive[@]}"
        "$PY" -m experiments.stroop.plot_phase41 --summary "$OUT/summary.json" \
            --output "${FIGURES:-$OUT/figures}"
    ) 9>"$OUT/.report.lock"
    date
}
