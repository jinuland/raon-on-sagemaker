#!/bin/bash
# SageMaker starts the container as `docker run <image> serve`; the argument is ignored.
# vLLM-Omni listens on 127.0.0.1:8091. proxy.py listens on 8080, answers SageMaker's
# GET /ping and POST /invocations, and forwards each request to the matching OpenAI route.
set -euo pipefail

export RAON_MODEL_DIR="${RAON_MODEL_DIR:-/opt/ml/model}"
export RAON_SERVED_NAME="${RAON_SERVED_NAME:-Raon-Speech-9B}"
# Relative to /workspace/vllm-omni. Raon-Speech-9B uses raon.yaml; A.X-K2 uses the 96 GB single-GPU profile.
export RAON_STAGE_CONFIG="${RAON_STAGE_CONFIG:-vllm_omni/model_executor/stage_configs/raon.yaml}"

cd /workspace/vllm-omni
echo "RAON serve: model=$RAON_MODEL_DIR name=$RAON_SERVED_NAME stage_config=$RAON_STAGE_CONFIG extra=${RAON_EXTRA_ARGS:-}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "RAON shm: $(df -h /dev/shm | tail -1)"
ls -la "$RAON_MODEL_DIR" | head -40

exec python3 /usr/local/bin/proxy.py
