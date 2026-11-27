#!/usr/bin/env bash
#SBATCH --job-name=sae-overnight
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out

# Complete activation collection and train/evaluate layers 6, 13, and 27.
# Submit with `sbatch experiments/sae_analysis/overnight_qwen.sbatch` from the repository root.
# Validation only; rerunning the same submission resumes collection and training.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f experiments/sae_analysis/run_qwen_pilot.sh ]]; then
  printf 'Submit from the repository root.\n' >&2
  exit 1
fi

VENV="${VENV:-/scratch/${USER:-$(id -un)}/venv-sae}"
export HF_HOME="${HF_HOME:-/scratch/${USER:-$(id -un)}/hf_cache}"
if [[ -f "$VENV/bin/activate" ]]; then
  source "$VENV/bin/activate"
fi
date
hostname
nvidia-smi || true

export PILOT_GROUPS="${PILOT_GROUPS:-200}"
export PILOT_SEED="${PILOT_SEED:-20261115}"
export PILOT_DATA="${PILOT_DATA:-data/visual_binding/seed20261115_g200}"
export PILOT_COLLECTION="${PILOT_COLLECTION:-runs/sae_analysis/qwen2vl7b_seed20261115_g200/collection}"
export PILOT_RUN="${PILOT_RUN:-runs/sae_analysis/qwen2vl7b_seed20261115_g200_full}"
export PILOT_WIDTH="${PILOT_WIDTH:-4096}"
export PILOT_K="${PILOT_K:-32}"
export PILOT_STEPS="${PILOT_STEPS:-5000}"
export PILOT_BATCH="${PILOT_BATCH:-4096}"
export PILOT_LR="${PILOT_LR:-0.0005}"
export PILOT_SAE_SEEDS="${PILOT_SAE_SEEDS:-0 1 2}"
export PILOT_DEVICE="${PILOT_DEVICE:-cuda}"
export PILOT_MAX_MINUTES="${PILOT_MAX_MINUTES:-300}"
export PILOT_CHECKPOINT_EVERY="${PILOT_CHECKPOINT_EVERY:-500}"
OVERNIGHT_LAYERS="${OVERNIGHT_LAYERS:-6 13 27}"
# Testing hook: skip collection on the first layer when using stand-in data locally.
OVERNIGHT_FIRST_SKIP_COLLECT="${OVERNIGHT_FIRST_SKIP_COLLECT:-0}"

first_layer=1
set -f
for layer in $OVERNIGHT_LAYERS; do
  if [[ "$first_layer" == "1" ]]; then
    PILOT_MAX_GROUPS="$PILOT_GROUPS" PILOT_SKIP_COLLECT="$OVERNIGHT_FIRST_SKIP_COLLECT" \
      PILOT_LAYER="$layer" bash experiments/sae_analysis/run_qwen_pilot.sh
    first_layer=0
  else
    PILOT_SKIP_COLLECT=1 PILOT_LAYER="$layer" \
      bash experiments/sae_analysis/run_qwen_pilot.sh
  fi

  for seed in $PILOT_SAE_SEEDS; do
    if [[ ! -f "$PILOT_RUN/sae_L${layer}_w${PILOT_WIDTH}_k${PILOT_K}_seed${seed}/sae.pt" ]]; then
      printf 'Layer %s did not finish; resubmit the job to resume.\n' "$layer"
      exit 0
    fi
  done
done
set +f

printf 'Overnight job complete: %s\n' "$PILOT_RUN"
date
