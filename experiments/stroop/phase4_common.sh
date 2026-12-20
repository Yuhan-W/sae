#!/usr/bin/env bash
# Sourced from the repository root by both Phase 4 jobs.
set -euo pipefail
export PATH="${PATH:-/usr/local/bin:/usr/bin:/bin}"
export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "$USER" | cut -d: -f6)}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
VENV="${VENV:-/scratch/$USER/venv-sae}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
smoke=()
archive=()
suffix=""
if [[ -n "$MAX_GROUPS" ]]; then
    if [[ ! "$MAX_GROUPS" =~ ^[1-9][0-9]*$ ]] || (( MAX_GROUPS < 2 )); then
        printf 'MAX_GROUPS must be an integer of at least 2.\n' >&2
        exit 1
    fi
    suffix="_smoke_$MAX_GROUPS"
    smoke+=(--max-groups "$MAX_GROUPS")
else
    archive+=(--export "${EXPORT:-experiments/stroop/results/2026-12-20-phase4-path-crossarch}")
fi
DEV="${DEV:-data/stroop/dev_path_seed20261220$suffix}"
OOD="${OOD:-data/stroop/ood_unseen_seed20261222$suffix}"
OUT="${OUT:-runs/q2_stroop/phase4$suffix}"
cmd=("$PY" -m experiments.stroop.path_closure)
common=(--output "$OUT" --batch-size "${BATCH_SIZE:-16}" "${smoke[@]}")
date
hostname
nvidia-smi || true
"${cmd[@]}" generate --split dev_path --output "$DEV" "${smoke[@]}"
"${cmd[@]}" generate --split ood_unseen --output "$OOD" "${smoke[@]}"

phase4_report() {
    # Serialize the snapshot and figure if the two allocations finish together.
    (
        if command -v flock >/dev/null; then flock -x 9; fi
        "${cmd[@]}" summarize --output "$OUT" "${archive[@]}"
        "$PY" -m experiments.stroop.plot_phase4 --summary "$OUT/summary.json" \
            --output "${FIGURES:-$OUT/figures}"
    ) 9>"$OUT/.report.lock"
    date
}
