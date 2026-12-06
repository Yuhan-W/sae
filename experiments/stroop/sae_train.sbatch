#!/usr/bin/env bash
#SBATCH --job-name=q2-stroop-sae-train
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/stroop/sae_summary.py ]]; then
    printf 'Submit this job from the repository root.\n' >&2
    exit 1
fi
VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
if [[ -f "$VENV/bin/activate" ]]; then source "$VENV/bin/activate"; fi
PY="${PY:-python}"
SAE="${SAE:-}"
SEEDS="${SEEDS:-0 1 2}"
CONCURRENT="${CONCURRENT:-3}"
STEPS="${STEPS:-6000}"
COLLECT="${COLLECT:-runs/q2_stroop/sae_collect}"
SAE_ROOT="${SAE_ROOT:-runs/q2_stroop/sae}"
GENERIC_L21="${GENERIC_L21:-runs/q1_v2/generic/layer_21.npy}"
GENERIC_L24="${GENERIC_L24:-runs/q2_stroop/generic/layer_24.npy}"
MAX_EXTRA="${MAX_EXTRA:-352000}"

extra_args=()
case "$SAE" in
    a6)
        kind=visual
        layer=6
        extra_args=(--extra-train-tokens "$COLLECT/shape_L6.npy" --extra-val-fraction 0.05)
        ;;
    a12)
        kind=visual
        layer=12
        ;;
    c21|c24)
        kind=text
        layer="${SAE#c}"
        generic="$GENERIC_L21"
        if [[ "$SAE" == c24 ]]; then generic="$GENERIC_L24"; fi
        extra_args=(--extra-train-tokens "$generic" --extra-val-fraction 0.05
                    --max-extra-tokens "$MAX_EXTRA")
        ;;
    *)
        printf 'Set SAE to a6, a12, c21, or c24.\n' >&2
        exit 2
        ;;
esac

date; hostname; nvidia-smi || true
mkdir -p "$SAE_ROOT"
train_seed() {
    local seed="$1" output="$2" start status=0
    local recovery_args=()
    if [[ -f "$output/train_state.pt" ]]; then
        recovery_args+=(--resume)
    elif [[ -f "$output/sae.pt" || -f "$output/config.json" || -f "$output/metrics.json" ]] ||
        [[ -d "$output" && -n "$(ls -A -- "$output")" ]]; then
        recovery_args+=(--overwrite)
    fi
    start=$(date +%s)
    "$PY" -m experiments.sae_analysis.train --text-shards "$COLLECT/$kind" --layer "$layer" \
        --steps "$STEPS" --seed "$seed" --width 4096 --k 32 --batch-size 4096 --aux-coef 0.25 \
        --aux-k 256 --resample-every 1000 --checkpoint-every 1000 --device cuda --data-on-device \
        --output "$output" "${extra_args[@]}" "${recovery_args[@]}" > "$output.log" 2>&1 || status=$?
    printf 'STEP train_%s_s%s seconds=%s\n' "$SAE" "$seed" "$(( $(date +%s) - start ))"
    return "$status"
}

wait_for_seeds() {
    local pid status failed=0
    for pid in "${pids[@]}"; do
        if wait "$pid"; then
            continue
        else
            status=$?
            printf 'Training process %s failed with exit status %s.\n' "$pid" "$status" >&2
            failed="$status"
        fi
    done
    return "$failed"
}

pids=()
failed=0
read -r -a seeds <<< "$SEEDS"
for seed in "${seeds[@]}"; do
    output="$SAE_ROOT/${SAE}_s${seed}"
    if [[ -f "$output/sae.pt" && -f "$output/config.json" && -f "$output/metrics.json" ]] &&
        "$PY" -c 'import json, sys; [json.load(open(p, encoding="utf-8")) for p in sys.argv[1:]]' \
            "$output/config.json" "$output/metrics.json" 2>/dev/null; then
        printf 'Skipping completed seed %s_s%s.\n' "$SAE" "$seed"
        continue
    fi
    train_seed "$seed" "$output" &
    pids+=("$!")
    if (( ${#pids[@]} >= CONCURRENT )); then
        wait_for_seeds || failed=$?
        pids=()
    fi
done
wait_for_seeds || failed=$?
if (( failed != 0 )); then exit "$failed"; fi

# Training jobs for different SAEs may finish together; serialize the shared summary.
flock "$SAE_ROOT/.summary.lock" \
    "$PY" -m experiments.stroop.sae_summary --sae-root "$SAE_ROOT" --collect-root "$COLLECT" \
    --output "$SAE_ROOT" --device cuda
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
