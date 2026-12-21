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
suffix=""
case "${1:-full}" in
    smoke)
        MAX_GROUPS="${MAX_GROUPS:-2}"
        suffix="_smoke"
        limits+=(--max-groups "$MAX_GROUPS")
        ;;
    full) ;;
    *) printf 'Expected smoke or full.\n' >&2; exit 2 ;;
esac
OUT="${OUT:-runs/q2_stroop/phase6$suffix}"
DATA_ROOT="${DATA_ROOT:-data/stroop/phase5$suffix}"
cmd=("$PY" -m experiments.stroop.phase6_bundle1)
common=(--data-root "$DATA_ROOT" --output "$OUT" --batch-size "${BATCH_SIZE:-16}" "${limits[@]}")
[[ -d "$OUT" ]] || mkdir -p "$OUT"
if [[ "$PY" != echo ]]; then
    command -v flock >/dev/null || { printf 'Phase 6 requires flock.\n' >&2; exit 1; }
    [[ -d "$DATA_ROOT" ]] || mkdir -p "$DATA_ROOT"
    date
    hostname
    nvidia-smi || true
fi

phase6_prepare() {
    if [[ "$PY" == echo ]]; then
        "${cmd[@]}" prepare-datasets --data-root "$DATA_ROOT" "${limits[@]}"
        return
    fi
    (
        flock -x 8
        "${cmd[@]}" prepare-datasets --data-root "$DATA_ROOT" "${limits[@]}"
    ) 8>"$DATA_ROOT/.prepare.lock"
}

phase6_report() {
    (
        if [[ "$PY" != echo ]]; then flock -x 9; fi
        "${cmd[@]}" summarize --output "$OUT"
        "$PY" -m experiments.stroop.plot_phase6 --summary "$OUT/summary.json" --output "${FIGURES:-$OUT/figures}"
    ) 9>"$OUT/.report.lock"
    date
}
