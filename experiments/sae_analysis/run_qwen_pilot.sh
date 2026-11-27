#!/usr/bin/env bash
# Generate paired scenes, collect activations, train three SAEs, and measure paired-change geometry.
# Run inside an already allocated Cloud Bursting GPU session; this script does not submit a job.
# Rerunning resumes collection and training from saved state.
# IID and composition test splits are reserved and are not evaluated here.
set -euo pipefail
PILOT_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PILOT_REPO"

PILOT_PYTHON="${PILOT_PYTHON:-python}"
PILOT_GROUPS="${PILOT_GROUPS:-200}"
PILOT_MAX_GROUPS="${PILOT_MAX_GROUPS:-20}"
PILOT_SEED="${PILOT_SEED:-20261115}"
PILOT_DATA="${PILOT_DATA:-data/visual_binding/seed${PILOT_SEED}_g${PILOT_GROUPS}}"
PILOT_RUN="${PILOT_RUN:-runs/sae_analysis/qwen2vl7b_seed${PILOT_SEED}_g${PILOT_GROUPS}}"
PILOT_MODEL="${PILOT_MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
PILOT_REVISION="${PILOT_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
PILOT_DTYPE="${PILOT_DTYPE:-bfloat16}"
PILOT_PROMPT_BATCH="${PILOT_PROMPT_BATCH:-4}"
PILOT_CANDIDATE_BATCH="${PILOT_CANDIDATE_BATCH:-4}"
PILOT_LAYER="${PILOT_LAYER:-6}"
PILOT_WIDTH="${PILOT_WIDTH:-4096}"
PILOT_K="${PILOT_K:-32}"
PILOT_STEPS="${PILOT_STEPS:-800}"
PILOT_BATCH="${PILOT_BATCH:-256}"
PILOT_LR="${PILOT_LR:-0.0005}"
PILOT_SAE_SEEDS="${PILOT_SAE_SEEDS:-0 1 2}"
PILOT_DEVICE="${PILOT_DEVICE:-cuda}"
PILOT_MAX_MINUTES="${PILOT_MAX_MINUTES:-15}"
PILOT_CHECKPOINT_EVERY="${PILOT_CHECKPOINT_EVERY:-200}"
PILOT_SKIP_COLLECT="${PILOT_SKIP_COLLECT:-0}"
PILOT_COLLECTION="${PILOT_COLLECTION:-${PILOT_RUN}/collection}"

if [[ "$PILOT_SKIP_COLLECT" != "1" ]]; then
  if [[ ! -f "$PILOT_DATA/manifest.json" ]]; then
    "$PILOT_PYTHON" -m experiments.visual_binding.dataset \
      --output "$PILOT_DATA" --groups "$PILOT_GROUPS" --seed "$PILOT_SEED"
  else
    printf 'Dataset exists: %s\n' "$PILOT_DATA"
  fi

  done=0
  if [[ -d "$PILOT_COLLECTION/groups" ]]; then
    shopt -s nullglob
    completed=("$PILOT_COLLECTION"/groups/*/complete.json)
    shopt -u nullglob
    done="${#completed[@]}"
  fi
  if [[ -n "$PILOT_MAX_GROUPS" && "$done" -ge "$PILOT_MAX_GROUPS" ]]; then
    printf 'Collection complete: %s groups\n' "$done"
  else
    collect_args=(
      -m experiments.visual_binding.collect
      --data "$PILOT_DATA" --output "$PILOT_COLLECTION"
      --model "$PILOT_MODEL" --revision "$PILOT_REVISION" --seed "$PILOT_SEED"
      --dtype "$PILOT_DTYPE" --prompt-batch "$PILOT_PROMPT_BATCH"
      --candidate-batch "$PILOT_CANDIDATE_BATCH"
    )
    if [[ -n "$PILOT_MAX_GROUPS" ]]; then
      collect_args+=(--max-groups "$((PILOT_MAX_GROUPS - done))")
    fi
    "$PILOT_PYTHON" "${collect_args[@]}"
  fi
fi

# The seed list is intentionally whitespace-separated; disable glob expansion so filenames
# in the repository cannot replace seed values.
set -f
for seed in $PILOT_SAE_SEEDS; do
  out="$PILOT_RUN/sae_L${PILOT_LAYER}_w${PILOT_WIDTH}_k${PILOT_K}_seed${seed}"
  if [[ -f "$out/sae.pt" ]]; then
    printf 'Done: %s\n' "$out"
  else
    train_args=(
      -m experiments.sae_analysis.train
      --collection "$PILOT_COLLECTION" --data "$PILOT_DATA"
      --layer "$PILOT_LAYER" --width "$PILOT_WIDTH" --k "$PILOT_K"
      --steps "$PILOT_STEPS" --batch-size "$PILOT_BATCH" --lr "$PILOT_LR"
      --seed "$seed" --device "$PILOT_DEVICE"
      --max-minutes "$PILOT_MAX_MINUTES" --checkpoint-every "$PILOT_CHECKPOINT_EVERY"
      --output "$out"
    )
    if [[ -f "$out/train_state.pt" ]]; then
      train_args+=(--resume)
    else
      # A killed checkpoint save can leave a temporary file that blocks a clean restart.
      rm -f -- "$out/train_state.pt.tmp"
    fi
    "$PILOT_PYTHON" "${train_args[@]}"
    if [[ ! -f "$out/sae.pt" ]]; then
      printf 'Training paused at the time budget for %s; rerun this script to resume.\n' "$out"
      exit 0
    fi
  fi

  geo="$PILOT_RUN/geometry_L${PILOT_LAYER}_seed${seed}"
  if [[ -f "$geo/geometry.json" ]]; then
    printf 'Done: %s\n' "$geo"
  else
    geometry_args=(
      -m experiments.sae_analysis.geometry
      --checkpoint "$out/sae.pt" --collection "$PILOT_COLLECTION" --data "$PILOT_DATA"
      --layer "$PILOT_LAYER" --splits validation --seed "$seed"
      --device "$PILOT_DEVICE" --output "$geo"
    )
    if [[ -d "$geo" ]]; then
      geometry_args+=(--overwrite)
    fi
    "$PILOT_PYTHON" "${geometry_args[@]}"
  fi
done
set +f

printf 'Pilot complete: %s\n' "$PILOT_RUN"
