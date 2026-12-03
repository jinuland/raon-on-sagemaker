# Serving image for the Raon models that run on KRAFTON's own PyTorch inference code:
#   RAON_HANDLER=duplex  Raon-SpeechChat-9B   (github.com/krafton-ai/Raon-Speech)
#   RAON_HANDLER=tts     Raon-OpenTTS 1B/0.3B (github.com/krafton-ai/Raon-OpenTTS)
#   RAON_HANDLER=vision  Raon-VisionEncoder   (code ships with the weights)
# Weights are NOT in the image: SageMaker mounts them at /opt/ml/model from S3,
# so the container runs with network isolation enabled.
FROM public.ecr.aws/docker/library/ubuntu:24.04

ARG RAON_SPEECH_COMMIT=afec41185e27653aa905d4ad28a7b8497681275e
ARG OPENTTS_COMMIT=0dd28405c9348e9505c2a1c92a250cb3beffd950
ARG SRC_COMMIT=unknown

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/root/.local/bin:$PATH \
    UV_HTTP_TIMEOUT=500 \
    PYTHONUNBUFFERED=1

# archive.ubuntu.com is sometimes unreachable from CodeBuild; fall back to the EC2-hosted mirror.
ARG APT_MIRROR=http://us-east-1.ec2.archive.ubuntu.com/ubuntu
RUN set -eu; \
    PKGS="python3.12 python3.12-venv python3.12-dev git curl ca-certificates build-essential ffmpeg libsndfile1"; \
    install_pkgs() { apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends $PKGS; }; \
    install_pkgs || { \
      echo "default Ubuntu mirror failed, switching to ${APT_MIRROR}"; \
      sed -i "s|http://archive.ubuntu.com/ubuntu|${APT_MIRROR}|g; s|http://security.ubuntu.com/ubuntu|${APT_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; \
      install_pkgs; \
    }; \
    rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

RUN git clone https://github.com/krafton-ai/Raon-Speech.git /opt/Raon-Speech \
 && git -C /opt/Raon-Speech checkout "${RAON_SPEECH_COMMIT}" \
 && git clone https://github.com/krafton-ai/Raon-OpenTTS.git /opt/Raon-OpenTTS \
 && git -C /opt/Raon-OpenTTS checkout "${OPENTTS_COMMIT}" \
 && rm -rf /opt/Raon-Speech/.git /opt/Raon-OpenTTS/.git /opt/Raon-Speech/assets /opt/Raon-Speech/data \
 # Raon-OpenTTS names a build backend that setuptools does not have; point it at the standard one.
 && sed -i 's/setuptools.backends._legacy:_Backend/setuptools.build_meta/' /opt/Raon-OpenTTS/pyproject.toml

# One resolve for everything, so the two packages and the vision encoder agree on torch and transformers.
RUN uv venv --python 3.12 /opt/venv \
 && uv pip install --python /opt/venv/bin/python \
      -e /opt/Raon-Speech -e /opt/Raon-OpenTTS \
      torchvision timm ftfy pillow \
      # imported by Raon-OpenTTS but missing from its dependency list
      matplotlib hydra-core librosa torchdiffeq wandb \
      "fastapi>=0.115" "uvicorn>=0.30" \
 && rm -rf /root/.cache

# Small helper models that the inference code fetches from the Hub on first use.
# The endpoint has no network, so they go into the image now.
ENV HF_HOME=/opt/hf \
    SPEECHBRAIN_ECAPA_SAVEDIR=/opt/aux/speechbrain
RUN python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer
# OpenTTS vocoder: HiFi-GAN, LibriTTS, 16 kHz
print(hf_hub_download("speechbrain/tts-hifigan-libritts-16kHz", "generator.ckpt", local_dir="/opt/aux/tts-hifigan-libritts-16kHz"))
# Speaker encoder for voice conditioning in Raon-SpeechChat (same folder name the raon package derives)
print(snapshot_download("speechbrain/spkrec-ecapa-voxceleb", local_dir="/opt/aux/speechbrain/speechbrain_spkrec-ecapa-voxceleb"))
# Text tokenizer named in Raon-VisionEncoder's config.json
AutoTokenizer.from_pretrained("timm/ViT-SO400M-16-SigLIP2-256")
print("helper models cached")
PY

# Runtime: GPU visible, no outbound calls.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    DO_NOT_TRACK=1 \
    TOKENIZERS_PARALLELISM=false

COPY server.py /opt/raon/server.py
COPY serve.sh /usr/local/bin/serve
COPY smoke.sh /usr/local/bin/smoke
RUN chmod +x /usr/local/bin/serve /usr/local/bin/smoke

LABEL raon.speech.commit="${RAON_SPEECH_COMMIT}" raon.opentts.commit="${OPENTTS_COMMIT}"
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/serve"]
