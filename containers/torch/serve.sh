#!/bin/bash
# SageMaker starts the container as `docker run <image> serve`; the argument is ignored.
# server.py answers GET /ping and POST /invocations on port 8080. RAON_HANDLER picks the model type.
set -euo pipefail
export RAON_MODEL_DIR="${RAON_MODEL_DIR:-/opt/ml/model}"
echo "RAON serve: handler=${RAON_HANDLER:?set RAON_HANDLER to duplex, tts or vision} model=$RAON_MODEL_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
ls -la "$RAON_MODEL_DIR" | head -40
exec python /opt/raon/server.py
