#!/bin/bash
# Build-time check, run without a GPU: every handler's imports resolve and the helper models are in the image.
set -e
python - <<'PY'
import fastapi, timm, torch, torchaudio, torchvision, transformers, uvicorn
print("torch", torch.__version__, "| torchaudio", torchaudio.__version__, "| transformers", transformers.__version__, "| timm", timm.__version__)
from raon import RaonPipeline  # noqa: F401
from raon.duplex_generate import run_duplex_inference  # noqa: F401
print("raon (Raon-Speech) imports")
from f5_tts.infer.utils_infer import infer_process, load_vocoder  # noqa: F401
from f5_tts.model import CFM  # noqa: F401
print("f5_tts (Raon-OpenTTS) imports")
import os
assert os.path.isfile("/opt/aux/tts-hifigan-libritts-16kHz/generator.ckpt")
assert os.path.isdir("/opt/aux/speechbrain/speechbrain_spkrec-ecapa-voxceleb")
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained("timm/ViT-SO400M-16-SigLIP2-256")
print("helper models present")
import ast
ast.parse(open("/opt/raon/server.py").read())
print("TORCH_SMOKE_OK")
PY
