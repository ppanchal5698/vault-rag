# =============================================================================
# RAG Application Container - Python 3.12 + CUDA (FastEmbed GPU)
# Used for: API server, ingestion workers, Flower monitor
# =============================================================================
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    build-essential \
    curl \
    gosu \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.12 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.12 /usr/bin/python

WORKDIR /app

COPY requirements.txt .
RUN python3.12 -m ensurepip --upgrade && \
    python3.12 -m pip install --no-cache-dir --upgrade pip && \
    python3.12 -m pip install --no-cache-dir -r requirements.txt

COPY . .

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app

COPY entrypoint-app.sh /entrypoint-app.sh
RUN chmod +x /entrypoint-app.sh

ENV FASTEMBED_CACHE_PATH=/cache/fastembed
ENV FASTEMBED_USE_GPU=true

# Pre-download FastEmbed models at build time so the app never needs internet egress
# at runtime. `docker build` uses the host network (which works), whereas the rag_net
# bridge cannot reach the internet under WSL2. Models are cached at FASTEMBED_CACHE_PATH
# and the directory is made writable for the unprivileged runtime user.
# An optional HF_TOKEN is supplied via a BuildKit secret (never baked into the image) to
# raise HuggingFace download rate limits; anonymous download is used when it is absent.
RUN --mount=type=secret,id=hf_token \
    mkdir -p /cache/fastembed && \
    if [ -s /run/secrets/hf_token ]; then export HF_TOKEN="$(cat /run/secrets/hf_token)"; fi && \
    python3.12 -c "from fastembed import TextEmbedding, SparseTextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding(model_name='BAAI/bge-large-en-v1.5'); \
SparseTextEmbedding(model_name='Qdrant/bm25'); \
TextCrossEncoder(model_name='Xenova/ms-marco-MiniLM-L-6-v2')" && \
    chown -R appuser:appuser /cache/fastembed

ENTRYPOINT ["/entrypoint-app.sh"]

EXPOSE 8000
