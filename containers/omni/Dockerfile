# Serving image for the Raon speech language models on SageMaker real-time endpoints:
# Raon-Speech-9B and A.X-K2-Raon-Speech-21B-A3B, served by KRAFTON's vLLM-Omni.
# Built the way KRAFTON's own docker/Dockerfile.ci builds it: the vLLM release image plus vLLM-Omni.
# Weights are NOT in the image: SageMaker mounts them at /opt/ml/model from S3,
# so the container runs with network isolation enabled.
ARG VLLM_BASE_TAG=v0.20.0
FROM vllm/vllm-openai:${VLLM_BASE_TAG}

# The A.X-K2 branch also serves Raon-Speech-9B. The commit is the one KRAFTON validated the 21B checkpoint with.
ARG OMNI_REF=feat/axk2_raon_speech
ARG OMNI_COMMIT=7bcaf21df881bda4280cbbf9752fc356e753d3bb
ARG SRC_COMMIT=unknown

RUN apt-get update \
 && apt-get install -y --no-install-recommends espeak-ng git jq ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

RUN git clone --branch "${OMNI_REF}" --single-branch https://github.com/krafton-ai/vllm-omni.git /workspace/vllm-omni \
 && cd /workspace/vllm-omni && git checkout "${OMNI_COMMIT}" \
 # Keep the base image's transformers, tokenizers and huggingface-hub. Left alone, the install moves
 # transformers from 5.6 to the newest 5.x, which splits Raon-Speech's speaker token into pieces and
 # the server stops with "Failed to align Raon tokenizer special tokens".
 && uv pip freeze --system | grep -iE '^(transformers|tokenizers|huggingface[-_]hub|vllm|torch|torchaudio|torchvision)==' > /tmp/base-constraints.txt \
 && cat /tmp/base-constraints.txt \
 && uv pip install --system -e . -c /tmp/base-constraints.txt \
 && (ln -sf /usr/bin/python3 /usr/bin/python || true) \
 && rm -rf /root/.cache

# The speaker encoder used for voice cloning is fetched from the Hub on first use.
# The endpoint has no network, so it goes into the image's Hugging Face cache now.
ENV HF_HOME=/opt/hf
RUN python3 -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('speechbrain/spkrec-ecapa-voxceleb', 'embedding_model.ckpt'))"

# Runtime: GPU visible, no outbound calls.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    PYTHONUNBUFFERED=1

COPY serve.sh /usr/local/bin/serve
COPY smoke.sh /usr/local/bin/smoke
COPY proxy.py /usr/local/bin/proxy.py
RUN chmod +x /usr/local/bin/serve /usr/local/bin/smoke

LABEL raon.omni.ref="${OMNI_REF}" raon.omni.commit="${OMNI_COMMIT}"
WORKDIR /workspace/vllm-omni
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/serve"]
