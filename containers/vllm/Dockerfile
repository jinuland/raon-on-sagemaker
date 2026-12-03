# Serving image for Raon-1 nano and mini on SageMaker real-time endpoints.
# vLLM comes from KRAFTON's fork, installed the way the model card documents it.
# Weights are NOT in the image: SageMaker mounts them at /opt/ml/model from S3,
# so the container runs with network isolation enabled.
FROM public.ecr.aws/docker/library/ubuntu:24.04

ARG VLLM_REF=raon
ARG SRC_COMMIT=unknown

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/root/.local/bin:/usr/local/cuda/bin:$PATH \
    UV_HTTP_TIMEOUT=500 \
    PYTHONUNBUFFERED=1

# archive.ubuntu.com is sometimes unreachable from CodeBuild; fall back to the EC2-hosted mirror.
ARG APT_MIRROR=http://us-east-1.ec2.archive.ubuntu.com/ubuntu
RUN set -eu; \
    PKGS="python3.12 python3.12-venv python3.12-dev git curl ca-certificates build-essential ninja-build libnuma1 libgomp1"; \
    install_pkgs() { apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends $PKGS; }; \
    install_pkgs || { \
      echo "default Ubuntu mirror failed, switching to ${APT_MIRROR}"; \
      sed -i "s|http://archive.ubuntu.com/ubuntu|${APT_MIRROR}|g; s|http://security.ubuntu.com/ubuntu|${APT_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; \
      install_pkgs; \
    }; \
    rm -rf /var/lib/apt/lists/*

# CUDA 13.0 compiler and headers. vLLM's FlashInfer sampler JIT-compiles its
# kernels with nvcc on first start, so the toolkit has to be in the image.
RUN curl -fsSL -o /tmp/cuda-keyring.deb \
      https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
 && dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      cuda-minimal-build-13-0 cuda-nvrtc-dev-13-0 cuda-nvml-dev-13-0 \
      libcurand-dev-13-0 libcublas-dev-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0 \
 && rm -rf /var/lib/apt/lists/* \
 && ln -sfn /usr/local/cuda-13.0 /usr/local/cuda \
 && /usr/local/cuda/bin/nvcc --version
ENV CUDA_HOME=/usr/local/cuda

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

RUN uv venv --python 3.12 /opt/venv \
 && VLLM_USE_PRECOMPILED=1 uv pip install --python /opt/venv/bin/python \
      "vllm @ git+https://github.com/krafton-ai/vllm.git@${VLLM_REF}" \
 && rm -rf /root/.cache

# Runtime: GPU visible, no outbound calls (the endpoint has no network).
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    HF_HOME=/tmp/hf

COPY serve.sh /usr/local/bin/serve
COPY smoke.sh /usr/local/bin/smoke
RUN chmod +x /usr/local/bin/serve /usr/local/bin/smoke

LABEL raon.vllm.ref="${VLLM_REF}" raon.vllm.commit="${SRC_COMMIT}"
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/serve"]
