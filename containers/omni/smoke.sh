#!/bin/bash
# Build-time check, run without a GPU.
set -e
cd /workspace/vllm-omni
python3 -c "
import fastapi, httpx, torch, transformers, uvicorn, vllm, vllm_omni
print('vllm', vllm.__version__, '| vllm_omni', getattr(vllm_omni, '__version__', '?'), '| torch', torch.__version__,
      '| transformers', transformers.__version__)
assert transformers.__version__.startswith('5.6.'), 'transformers moved off the version the vLLM base image ships'
"
# The model code itself needs a GPU to import (vLLM picks its platform at import time), so only check it is there.
test -f vllm_omni/model_executor/models/raon/raon.py
test -f vllm_omni/model_executor/models/raon/raon_axk1.py
which vllm-omni
test -f vllm_omni/model_executor/stage_configs/raon.yaml
test -f examples/offline_inference/raon/raon_axk1_local.yaml
HF_HUB_OFFLINE=1 python3 -c "
from huggingface_hub import hf_hub_download
print('speaker encoder cached at', hf_hub_download('speechbrain/spkrec-ecapa-voxceleb', 'embedding_model.ckpt'))"
git log -1 --format='vllm-omni %H %cd'
echo OMNI_SMOKE_OK
