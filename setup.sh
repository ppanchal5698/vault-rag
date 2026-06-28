#!/usr/bin/env bash
# =============================================================================
# Local RAG System — One-Click Setup Script
# Run this script from the local_rag_system directory after cloning.
# Prerequisites: Docker, Docker Compose v2, Ollama installed on host
# =============================================================================
set -euo pipefail

echo "============================================"
echo "  Local RAG System Setup"
echo "============================================"

# 1. Check prerequisites
echo "[1/6] Checking prerequisites..."
command -v docker >/dev/null 2>&1 || { echo "ERROR: Docker is required."; exit 1; }
command -v ollama >/dev/null 2>&1 || { echo "ERROR: Ollama is required. Install from https://ollama.com"; exit 1; }

docker info >/dev/null 2>&1 || { echo "ERROR: Docker daemon is not running."; exit 1; }
echo "  Prerequisites OK"

# 2. Create .env if not present
echo "[2/6] Setting up environment..."
if [ ! -f .env ]; then
    cp .env.example .env
    echo "  Created .env from .env.example"
    echo "  IMPORTANT: Edit .env and change all CHANGE_ME values before proceeding!"
    echo "  Press Enter when ready..."
    read -r
else
    echo "  .env already exists"
fi

# 3. Set Ollama concurrency on host
echo "[3/6] Configuring Ollama concurrency..."
export OLLAMA_NUM_PARALLEL=4
export OLLAMA_MAX_QUEUE=512
echo "  OLLAMA_NUM_PARALLEL=4, OLLAMA_MAX_QUEUE=512"
echo "  Add these to your shell profile (~/.bashrc or ~/.zshrc) for persistence:"
echo "  export OLLAMA_NUM_PARALLEL=4"
echo "  export OLLAMA_MAX_QUEUE=512"

# 4. Pull Ollama models
echo "[4/6] Pulling Ollama models (this may take 30-60 minutes on first run)..."
echo "  Pulling deepseek-r1:32b (planner + synthesis, ~19.5GB)..."
ollama pull deepseek-r1:32b

echo "  Pulling llama-guard3:8b (security gates, ~5.5GB)..."
ollama pull llama-guard3:8b

echo "  Pulling qwen2.5:7b (metadata enrichment, ~4.8GB)..."
ollama pull qwen2.5:7b

echo "  Pulling qwen2.5:14b (LLM-as-Judge evaluation)..."
ollama pull qwen2.5:14b

echo "  Verifying pulled models..."
ollama list

# 5. Create storage directories
echo "[5/6] Creating storage directories..."
mkdir -p qdrant_storage clickhouse_storage postgres_storage
mkdir -p qdrant_storage/docling_cache

# 6. Start services
echo "[6/6] Starting Docker services..."
docker compose pull
docker compose up -d --build

echo ""
echo "============================================"
echo "  Services starting up..."
echo "  Wait ~60 seconds for all services to be healthy"
echo ""
echo "  API Server:    http://localhost:8000"
echo "  API Docs:      http://localhost:8000/docs"
echo "  Langfuse UI:   http://localhost:3000"
echo "  Flower UI:     http://localhost:5555"
echo "  Qdrant UI:     http://localhost:6333/dashboard"
echo ""
echo "  After Langfuse starts, create an account at http://localhost:3000"
echo "  then copy your Public/Secret keys to .env:"
echo "    LANGFUSE_PUBLIC_KEY=pk-lf-..."
echo "    LANGFUSE_SECRET_KEY=sk-lf-..."
echo "  then restart: docker compose restart api_server ingestion_worker"
echo "============================================"
