#!/bin/bash
# SageMaker starts the container as `docker run <image> serve`; the argument is ignored.
# vLLM's API server already answers GET /ping and POST /invocations on port 8080.
# The same image serves Raon-1 nano and mini; the model is whatever is mounted at /opt/ml/model.
set -euo pipefail

MODEL_DIR="${RAON_MODEL_DIR:-/opt/ml/model}"
SERVED_NAME="${RAON_SERVED_NAME:-Raon-1-nano}"
MAX_MODEL_LEN="${RAON_MAX_MODEL_LEN:-65536}"
GPU_MEM_UTIL="${RAON_GPU_MEM_UTIL:-0.85}"

# dtype: RAON_DTYPE=auto leaves it to vLLM (mini ships FP8 weights and must not be cast).
# Unset means nano's default: bfloat16, or float16 on GPUs older than Ampere.
DTYPE_ARGS=()
if [ "${RAON_DTYPE:-}" != "auto" ]; then
  if [ -z "${RAON_DTYPE:-}" ]; then
    CAP=$(python -c "import torch; print(torch.cuda.get_device_capability(0)[0])" 2>/dev/null || echo 8)
    if [ "$CAP" -lt 8 ]; then RAON_DTYPE=float16; else RAON_DTYPE=bfloat16; fi
  fi
  DTYPE_ARGS=(--dtype "$RAON_DTYPE")
fi

echo "RAON serve: model=$MODEL_DIR name=$SERVED_NAME dtype=${RAON_DTYPE:-auto} max_model_len=$MAX_MODEL_LEN extra=${RAON_EXTRA_ARGS:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
ls -la "$MODEL_DIR" | head -40

# shellcheck disable=SC2086
exec vllm serve "$MODEL_DIR" \
  --host 0.0.0.0 \
  --port 8080 \
  --served-model-name "$SERVED_NAME" \
  --trust-remote-code \
  "${DTYPE_ARGS[@]}" \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --reasoning-parser raon_1 \
  --enable-auto-tool-choice \
  --tool-call-parser raon_1 \
  --default-chat-template-kwargs '{"enable_thinking": true, "truncate_history_thinking": false}' \
  ${RAON_EXTRA_ARGS:-}
