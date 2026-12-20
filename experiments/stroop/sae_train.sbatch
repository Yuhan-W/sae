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
TASKS="${TASKS:-}"
STEPS="${STEPS:-6000}"
COLLECT="${COLLECT:-runs/q2_stroop/sae_collect_v4}"
DATA="${DATA:-data/stroop/sae_train_seed20261202}"
PER_WORD_FONT="${PER_WORD_FONT:-4}"
SAE_ROOT="${SAE_ROOT:-runs/q2_stroop/sae}"
GENERIC_L21="${GENERIC_L21:-runs/q1_v2/generic/layer_21.npy}"
GENERIC_L24="${GENERIC_L24:-${GENERIC_OUT:-runs/q2_stroop/generic_v4}/layer_24.npy}"
MAX_EXTRA="${MAX_EXTRA:-352000}"
WIDTH="${WIDTH:-4096}"
K=32
text_val_every=10
LR_WARMUP="${LR_WARMUP:-0}"
LR_DECAY_FRAC="${LR_DECAY_FRAC:-0}"
BALANCE="${BALANCE:-0}"
EVAL_EVERY="${EVAL_EVERY:-0}"
MATRYOSHKA="${MATRYOSHKA:-}"
MATRYOSHKA_WEIGHT="${MATRYOSHKA_WEIGHT:-}"
SUMMARY="${SUMMARY:-1}"

configure_sae() {
    local generic
    extra_val_fraction=0.0
    extra_args=()
    extra_paths=()
    extra_limit=""
    case "$1" in
        a6)
            kind=visual
            layer=6
            extra_paths=("$COLLECT/shape_L6.npy")
            extra_val_fraction=0.05
            extra_args=(--extra-train-tokens "${extra_paths[@]}" --extra-val-fraction "$extra_val_fraction")
            ;;
        a12)
            kind=visual
            layer=12
            ;;
        c21|c24)
            kind=text
            layer="${1#c}"
            generic="$GENERIC_L21"
            if [[ "$1" == c24 ]]; then generic="$GENERIC_L24"; fi
            extra_paths=("$generic")
            extra_limit="$MAX_EXTRA"
            extra_val_fraction=0.05
            extra_args=(--extra-train-tokens "${extra_paths[@]}" --extra-val-fraction "$extra_val_fraction"
                        --max-extra-tokens "$extra_limit")
            ;;
        *)
            printf 'Set SAE to a6, a12, c21, or c24.\n' >&2
            return 2
            ;;
    esac

    training_args=()
    balance_sources=0
    if [[ "$LR_WARMUP" != 0 ]]; then training_args+=(--lr-warmup "$LR_WARMUP"); fi
    if [[ "$LR_DECAY_FRAC" != 0 ]]; then training_args+=(--lr-decay-frac "$LR_DECAY_FRAC"); fi
    if [[ "$BALANCE" == 1 && "$kind" == text ]]; then
        training_args+=(--balance-sources)
        balance_sources=1
    fi
    if [[ "$EVAL_EVERY" != 0 ]]; then training_args+=(--eval-every "$EVAL_EVERY"); fi
    if [[ -n "$MATRYOSHKA" ]]; then training_args+=(--matryoshka-prefixes "$MATRYOSHKA"); fi
    if [[ -n "$MATRYOSHKA_WEIGHT" ]]; then training_args+=(--matryoshka-prefix-weight "$MATRYOSHKA_WEIGHT"); fi
}

if ! "$PY" -m experiments.stroop.sae_collect check --data "$DATA" --output "$COLLECT" \
        --per-word-font "$PER_WORD_FONT"; then
    exit 4
fi

date; hostname; nvidia-smi || true
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 \
    > "${UTIL_LOG:-gpu_util-${SLURM_JOB_ID:-local}.csv}" 2>&1 &
util_pid=$!
trap 'kill "$util_pid" 2>/dev/null || true' EXIT
gpu_devices=()
IFS=, read -r -a gpu_devices <<< "${CUDA_VISIBLE_DEVICES:-}"
if (( ${#gpu_devices[@]} > 0 )); then
    visible_gpus=${#gpu_devices[@]}
else
    visible_gpus=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ') || visible_gpus=1
fi
NUM_GPUS="${NUM_GPUS:-$visible_gpus}"
if [[ ! "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] ||
    (( NUM_GPUS > visible_gpus )); then
    printf 'NUM_GPUS must be between 1 and %s for this allocation.\n' "$visible_gpus" >&2
    exit 2
fi
CONCURRENT="${CONCURRENT:-$NUM_GPUS}"
if [[ ! "$CONCURRENT" =~ ^[1-9][0-9]*$ ]]; then
    printf 'CONCURRENT must be a positive integer.\n' >&2
    exit 2
fi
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
        --text-val-every "$text_val_every" --steps "$STEPS" --seed "$seed" --width "$WIDTH" --k "$K" --batch-size 4096 --aux-coef 0.25 \
        --aux-k 256 --resample-every 1000 --checkpoint-every 1000 --device cuda --data-on-device \
        --output "$output" "${extra_args[@]}" "${training_args[@]}" "${recovery_args[@]}" > "$output.log" 2>&1 || status=$?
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
slot=0
if [[ -n "$TASKS" ]]; then
    read -r -a tasks <<< "$TASKS"
else
    read -r -a seeds <<< "$SEEDS"
    tasks=()
    for seed in "${seeds[@]}"; do
        tasks+=("$SAE:$seed")
    done
fi
if (( ${#tasks[@]} == 0 )); then
    printf 'Provide at least one training task.\n' >&2
    exit 2
fi
declare -A requested=()
for task in "${tasks[@]}"; do
    if [[ ! "$task" =~ ^(a6|a12|c21|c24):[0-9]+$ || -n "${requested[$task]:-}" ]]; then
        printf 'Invalid or repeated training task %s. Use SAE:seed pairs.\n' "$task" >&2
        exit 2
    fi
    requested[$task]=1
done
pending=()
for task in "${tasks[@]}"; do
    SAE=${task%:*}
    seed=${task#*:}
    configure_sae "$SAE"
    output="$SAE_ROOT/${SAE}_s${seed}"
    if [[ -f "$output/sae.pt" && -f "$output/config.json" && -f "$output/metrics.json" ]]; then
        if "$PY" -c '
from pathlib import Path
import sys

from experiments.stroop.sae_collect import completed_layer_paths
from experiments.visual_binding.common import file_hash, read_json

(output, width, k, steps, warmup, decay, balance, eval_every, matryoshka, matryoshka_weight,
 shards, layer, max_extra, seed, text_val_every, extra_val_fraction, *extra_paths) = sys.argv[1:]
output = Path(output)


def checked(key, read):
    try:
        return read()
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        print(f"Completed seed {output.name} could not verify {key}: {error}", file=sys.stderr)
        sys.exit(3)


def require_object(value):
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def saved_number(config, key, types):
    value = config[key]
    if type(value) not in types:
        raise ValueError("expected a JSON number of the requested type")
    return value


def current_run_id():
    run_id = read_json(Path(shards) / "run.json")["run_id"]
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("expected a non-empty run ID")
    return run_id


def saved_extra_hashes(config):
    sources = config.get("extra_train_token_sources", [])
    if not isinstance(sources, list):
        raise ValueError("expected a list of source records")
    return [source["sha256"] for source in sources]


config = checked("config.json", lambda: require_object(read_json(output / "config.json")))
metrics = checked("metrics.json", lambda: require_object(read_json(output / "metrics.json")))
provenance = checked("train_provenance", lambda: require_object(config["train_provenance"]))

expected = {
    "width": int(width), "k": int(k), "steps": int(steps),
    "layer": int(layer), "seed": int(seed), "text_val_every": int(text_val_every),
    "extra_val_fraction": float(extra_val_fraction),
    "lr_warmup": int(warmup), "lr_decay_frac": float(decay),
    "balance_sources": balance == "1", "eval_every": int(eval_every),
    "matryoshka_prefixes": checked("matryoshka_prefixes",
                                   lambda: [int(p) for p in matryoshka.split(",")] if matryoshka else None),
    "matryoshka_prefix_weight": checked("matryoshka_prefix_weight",
                                       lambda: float(matryoshka_weight) if matryoshka_weight else None),
    "shards_dir": checked("shards_dir", lambda: Path(shards).resolve()),
    "run_id": checked("run_id", current_run_id),
    "n_shards": checked("n_shards", lambda: sum(1 for _ in completed_layer_paths(shards, int(layer)))),
    "extra_train_token_sources": checked("extra_train_token_sources", lambda: [file_hash(path) for path in extra_paths]),
}
saved = {"lr_warmup": 0, "lr_decay_frac": 0.0, "balance_sources": False, "eval_every": 0,
         "matryoshka_prefixes": None, "matryoshka_prefix_weight": None, **metrics}
for key in ("layer", "seed", "text_val_every", "extra_val_fraction"):
    types = (int, float) if key == "extra_val_fraction" else (int,)
    saved[key] = checked(key, lambda: saved_number(config, key, types))
saved_shards = provenance.get("shards_dir")
saved["shards_dir"] = checked("shards_dir", lambda: Path(saved_shards).resolve()) if saved_shards is not None else None
saved["run_id"] = provenance.get("run_id")
saved["n_shards"] = provenance.get("n_shards")
if type(saved["n_shards"]) is not int:
    print(f"Completed seed {output.name} could not verify n_shards: expected an integer", file=sys.stderr)
    sys.exit(3)
saved["extra_train_token_sources"] = checked("extra_train_token_sources", lambda: saved_extra_hashes(config))
if max_extra:
    expected["max_extra_tokens"] = int(max_extra)
    saved["max_extra_tokens"] = config.get("max_extra_tokens")
differences = [
    f"{key} (saved={saved.get(key)!r}, requested={value!r})"
    for key, value in expected.items() if saved.get(key) != value
]
if differences:
    print(f"Completed seed {output.name} has different settings: " + ", ".join(differences),
          file=sys.stderr)
    sys.exit(3)
' "$output" "$WIDTH" "$K" "$STEPS" "$LR_WARMUP" "$LR_DECAY_FRAC" \
            "$balance_sources" "$EVAL_EVERY" "$MATRYOSHKA" "$MATRYOSHKA_WEIGHT" "$COLLECT/$kind" "$layer" "$extra_limit" \
            "$seed" "$text_val_every" "$extra_val_fraction" "${extra_paths[@]}"; then
            printf 'Skipping completed seed %s_s%s.\n' "$SAE" "$seed"
            continue
        else
            status=$?
            if [[ "$status" != 3 ]]; then
                printf 'Verification of completed seed %s_s%s failed with exit status %s. Training aborted.\n' \
                    "$SAE" "$seed" "$status" >&2
            fi
            exit "$status"
        fi
    fi
    for source in "${extra_paths[@]}"; do
        if [[ "$kind" == text ]]; then
            record="$(dirname -- "$source")/run.json"
            for required in "$source" "$record"; do
                if [[ ! -f "$required" || ! -s "$required" ]]; then
                    printf 'Missing or empty C4 input %s for %s. Complete its input job first.\n' \
                        "$required" "$task" >&2
                    exit 5
                fi
            done
        elif [[ ! -s "$source" ]]; then
            printf 'Missing or empty training tokens %s for %s. Complete its input job first.\n' \
                "$source" "$task" >&2
            exit 4
        fi
    done
    pending+=("$task")
done

pending_count=${#pending[@]}
if (( NUM_GPUS > 1 )) &&
    (( CONCURRENT != NUM_GPUS || (pending_count > NUM_GPUS && pending_count % NUM_GPUS != 0) )); then
    printf 'Pending training tasks (%s) cannot fill the planned waves. Supply TASKS in multiples of %s, set CONCURRENT=%s, or submit a one-GPU job for the remainder or summary.\n' \
        "${pending[*]:-none}" "$NUM_GPUS" "$NUM_GPUS" >&2
    exit 2
fi
if (( pending_count > 0 && pending_count < NUM_GPUS )); then
    printf 'Warning: pending training tasks (%s) use %s of %s GPUs.\n' \
        "${pending[*]}" "$pending_count" "$NUM_GPUS" >&2
fi
for task in "${pending[@]}"; do
    SAE=${task%:*}
    seed=${task#*:}
    configure_sae "$SAE"
    output="$SAE_ROOT/${SAE}_s${seed}"
    if [[ ! -d "$SAE_ROOT" ]]; then mkdir -p "$SAE_ROOT"; fi
    gpu=$((slot % NUM_GPUS))
    CUDA_VISIBLE_DEVICES="${gpu_devices[gpu]:-$gpu}" train_seed "$seed" "$output" &
    slot=$((slot + 1))
    pids+=("$!")
    if (( ${#pids[@]} >= CONCURRENT )); then
        wait_for_seeds || failed=$?
        pids=()
    fi
done
wait_for_seeds || failed=$?
if (( failed != 0 )); then exit "$failed"; fi

# Training jobs for different SAEs may finish together; serialize the shared summary.
if [[ "$SUMMARY" != 0 ]]; then
    flock "$SAE_ROOT/.summary.lock" \
        "$PY" -m experiments.stroop.sae_summary --sae-root "$SAE_ROOT" --collect-root "$COLLECT" \
        --output "$SAE_ROOT" --device cuda
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    sacct -j "$SLURM_JOB_ID" --format=JobID,JobName,Elapsed,MaxRSS,State || true
fi
date
