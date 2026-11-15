#!/usr/bin/env bash
# Run inside an already allocated Cloud Bursting GPU session. No scheduler submission.
set -euo pipefail
BINDING_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$BINDING_REPO"
BINDING_PYTHON="${BINDING_PYTHON:-python}"
BINDING_DATA="${BINDING_DATA:-data/visual_binding/seed20261115}"
BINDING_RUN="${BINDING_RUN:-runs/visual_binding/qwen2vl7b_seed20261115}"
BINDING_MODEL="${BINDING_MODEL:-Qwen/Qwen2-VL-7B-Instruct}"
BINDING_REVISION="${BINDING_REVISION:-eed13092ef92e448dd6875b2a00151bd3f7db0ac}"
BINDING_SEED="${BINDING_SEED:-20261115}"
BINDING_PROMPT_BATCH="${BINDING_PROMPT_BATCH:-4}"
BINDING_CANDIDATE_BATCH="${BINDING_CANDIDATE_BATCH:-4}"
BINDING_DTYPE="${BINDING_DTYPE:-bfloat16}"
"$BINDING_PYTHON" -m experiments.visual_binding.dataset --output "$BINDING_DATA" --seed "$BINDING_SEED"
"$BINDING_PYTHON" -m experiments.visual_binding.collect \
  --data "$BINDING_DATA" --output "$BINDING_RUN/collection" \
  --model "$BINDING_MODEL" --revision "$BINDING_REVISION" --seed "$BINDING_SEED" \
  --dtype "$BINDING_DTYPE" --prompt-batch "$BINDING_PROMPT_BATCH" --candidate-batch "$BINDING_CANDIDATE_BATCH"
"$BINDING_PYTHON" -m experiments.visual_binding.patch \
  --data "$BINDING_DATA" --collection "$BINDING_RUN/collection" --output "$BINDING_RUN/patches" \
  --model "$BINDING_MODEL" --revision "$BINDING_REVISION" --seed "$BINDING_SEED" \
  --dtype "$BINDING_DTYPE" --candidate-batch "$BINDING_CANDIDATE_BATCH"
# Run analysis separately on CPU after collection and patching, to release the GPU promptly.
