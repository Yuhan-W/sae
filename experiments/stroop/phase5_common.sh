#!/usr/bin/env bash
#SBATCH --export=NIL
set -euo pipefail
export PATH="${PATH:-/usr/local/bin:/usr/bin:/bin}"
export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "$USER" | cut -d: -f6)}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf_cache}"
export MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
VENV="${VENV:-/scratch/$USER/venv-sae}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
limits=()
pilot=()
sources=()
suffix=""
case "${1:-full}" in
    smoke)
        MAX_STROOP=2 MAX_SCAM=4 MAX_MMSTAR=4
        suffix="_smoke"
        limits+=(--max-stroop "$MAX_STROOP" --max-scam "$MAX_SCAM" --max-mmstar "$MAX_MMSTAR")
        pilot+=(--include-pilot)
        printf 'Smoke includes the disjoint 24-item unedited pilot and projected full runtime.\n'
        ;;
    full) ;;
    *) printf 'Expected smoke or full.\n' >&2; exit 2 ;;
esac
if [[ -n "${SCAM_ZIP:-}" ]]; then sources+=(--scam-zip "$SCAM_ZIP"); fi
if [[ -n "${MMSTAR_TSV:-}" ]]; then sources+=(--mmstar-tsv "$MMSTAR_TSV"); fi
OUT="${OUT:-runs/q2_stroop/phase5$suffix}"
DATA_ROOT="${DATA_ROOT:-data/stroop/phase5$suffix}"
cmd=("$PY" -m experiments.stroop.phase5_transfer)
common=(--data-root "$DATA_ROOT" --output "$OUT" --batch-size "${BATCH_SIZE:-16}" "${limits[@]}" "${pilot[@]}")
[[ -d "$OUT" ]] || mkdir -p "$OUT"
if [[ "$PY" != echo ]]; then
    command -v flock >/dev/null || { printf 'Phase 5 requires flock.\n' >&2; exit 1; }
    [[ -d "$DATA_ROOT" ]] || mkdir -p "$DATA_ROOT"
    date
    hostname
    nvidia-smi || true
fi

phase5_prepare() {
    if [[ "$PY" == echo ]]; then
        "${cmd[@]}" prepare-datasets --data-root "$DATA_ROOT" "${limits[@]}" "${sources[@]}"
        return
    fi
    (
        flock -x 8
        "${cmd[@]}" prepare-datasets --data-root "$DATA_ROOT" "${limits[@]}" "${sources[@]}"
    ) 8>"$DATA_ROOT/.prepare.lock"
}

phase5_report() {
    (
        if [[ "$PY" != echo ]]; then flock -x 9; fi
        "${cmd[@]}" summarize --output "$OUT"
        "$PY" -m experiments.stroop.plot_phase5 --summary "$OUT/summary.json" --output "${FIGURES:-$OUT/figures}"
    ) 9>"$OUT/.report.lock"
    date
}
