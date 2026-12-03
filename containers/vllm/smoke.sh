#!/bin/bash
# Build-time check, run without a GPU: the fork imports, and FlashInfer can compile its sampler with the toolkit in the image.
set -e
python -c "
import pathlib, torch, transformers, vllm
print('vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__)
print('raon files in vllm:', sorted(p.name for p in pathlib.Path(vllm.__file__).parent.rglob('*raon*'))[:20])
"
# Best effort: without a GPU the module may fail to load, which is reported but does not fail the build.
FLASHINFER_CUDA_ARCH_LIST=8.9 python -c "
from flashinfer.sampling import get_sampling_module
get_sampling_module(); print('FLASHINFER_JIT_OK')" 2>&1 | tail -30 || true
