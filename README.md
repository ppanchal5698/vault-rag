<div align="center">
  <h1>🚀 VaultRAG</h1>
  <p><i>A deterministic, multi-agent, late-interaction local RAG system running entirely inside Docker containers with a host-side Ollama inference engine.</i></p>
  
  [![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
  [![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com/)
  [![Qdrant](https://img.shields.io/badge/Qdrant-v1.13-red.svg)](https://qdrant.tech/)
  [![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://www.docker.com/)
  [![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
</div>

<hr/>

## ✨ Key Features
- **Local First & Privacy Preserving:** No external API calls. Runs fully locally with on-premise hardware using Docker and Ollama.
- **Advanced Retrieval Architecture:** Utilizes Hybrid Search (RRF) combining dense and sparse embeddings (Qdrant).
- **Multi-Agent Orchestration:** Powered by LangGraph state machines and DeepSeek-R1 for intelligent planning and synthesis.
- **Robust Ingestion Pipeline:** Celery-backed asynchronous document ingestion utilizing Docling for parsing and semantic chunking.
- **Enterprise-Grade Observability:** Langfuse integration backed by ClickHouse and PostgreSQL for tracing and LLM-as-Judge metrics.

---

## 🏛️ System Architecture

```mermaid
graph TD
    %% Ingestion Path
    subgraph Ingestion Path [OLAP / Write Path]
        A1[Raw Documents] --> A2(Docling Engine)
        A2 --> A3[Hierarchical AST]
        A3 --> A4(Semantic Chunking)
        A4 --> A5[Qwen-2.5-7B <br/> Metadata Extraction]
        A5 --> A6[(Qdrant Vector DB <br/> Dense + Sparse)]
    end

    %% Retrieval Path
    subgraph Retrieval Path [OLTP / Read Path]
        B1[User Query] --> B2{Llama-Guard-3}
        B2 -- Safe --> B3(DeepSeek-R1 Planner)
        B3 --> B4[Dual Query Generation]
        B4 --> B5[(Qdrant Hybrid Search <br/> RRF)]
        B5 --> B6[Top 100 Candidates]
        B6 --> B7(ColBERT Reranker)
        B7 --> B8[Top 5 Chunks]
        B8 --> B9(DeepSeek-R1 Synthesis)
        B9 --> B10{Llama-Guard-3}
        B10 -- Safe --> B11[Final Response]
    end
```

---

## 💻 Hardware Requirements

| Model / Service        | Destination    | Quantization | VRAM / RAM    |
|------------------------|----------------|--------------|---------------|
| **deepseek-r1:32b**    | GPU (Ollama)   | Q4_K_M       | ~19.5 GB VRAM |
| **llama-guard3:8b**    | GPU / CPU Swap | INT8         | ~5.5 GB VRAM  |
| **qwen2.5:7b**         | GPU (on-demand)| Q4_K_M       | ~4.8 GB VRAM  |
| **nomic-embed + ColBERT**| GPU (FastEmbed)| FP16/ONNX  | ~1.2 GB VRAM  |
| **Qdrant+Langfuse+CH** | CPU (Docker)   | Native       | ~8.0 GB RAM   |

> [!IMPORTANT]
> **Recommended Hardware**: RTX 3090 / 4090 / 5090 (24GB VRAM) + 64GB System RAM.

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/your-username/local_rag_system.git
cd local_rag_system
```

### 2. Configure Environment Variables
Copy the template and modify the values (especially those marked as `CHANGE_ME`).
```bash
cp .env.example .env
```

### 3. Run Automated Setup
Execute the provided script to set up the complete environment.
```bash
chmod +x setup.sh
./setup.sh
```

---

## 🔌 Services & Ports

Once running, the following services will be available:

| Service     | URL                        | Purpose                    |
|-------------|----------------------------|----------------------------|
| **API**         | http://localhost:8000      | Main RAG query endpoint    |
| **API Docs**    | http://localhost:8000/docs | Interactive Swagger UI     |
| **Langfuse**    | http://localhost:3000      | LLM observability platform |
| **Flower**      | http://localhost:5555      | Celery task monitor        |
| **Qdrant**      | http://localhost:6333      | Vector DB dashboard        |

---

## 🛠️ API Usage Examples

### Ingest a Document
```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -F "file=@your_document.pdf"
```

### Check Ingestion Status
```bash
curl http://localhost:8000/api/v1/ingest/{task_id}
```

### Query the RAG System
```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the fiscal exception procedures?", "top_k": 5}'
```

---

## 📁 Project Structure

```text
local_rag_system/
├── docker-compose.yml          # Full infrastructure stack
├── .env                        # Environment configuration (gitignored)
├── .env.example                # Template for .env
├── setup.sh                    # One-click setup script
├── docker/
│   ├── Dockerfile.app          # API server + workers container
│   ├── Dockerfile.docling      # Document parsing service
│   └── ...                     # Additional infra configs
└── app_code/
    ├── requirements.txt        # Python dependencies (pinned)
    ├── common/                 # Config & Pydantic models
    ├── ingestion/              # Celery tasks, Chunking, Emdedding
    ├── retrieval/              # Hybrid Search & ColBERT Reranking
    ├── security/               # Llama-Guard-3 Integration
    ├── agents/                 # LangGraph state machine logic
    ├── observability/          # Langfuse traces & telemetry
    ├── api/                    # FastAPI routes
    └── tests/                  # Pytest test suite
```

---

## 🧪 Running Tests

To run tests locally (from the `app_code` directory):
```bash
pip install pytest pytest-asyncio
pytest tests/test_chunker.py tests/test_guard.py -v
```

For integration tests that require a running Qdrant instance:
```bash
QDRANT_AVAILABLE=1 pytest tests/test_hybrid_search.py -v
```

---

## 📚 Technical References

- [Qdrant Hybrid Search (RRF)](https://qdrant.tech/documentation/search/hybrid-queries/)
- [Docling Document Parser](https://github.com/docling-project/docling)
- [FastEmbed Rerankers](https://qdrant.tech/documentation/fastembed/fastembed-rerankers/)
- [LangGraph State Machines](https://langchain-ai.github.io/langgraph/concepts/)
- [Langfuse Observability](https://langfuse.com/docs/deployment/self-host)
- [Llama Guard 3](https://llama.meta.com/docs/model-cards-and-prompt-formats/llama-guard-3/)
- [ColBERTv2 Paper (arXiv)](https://arxiv.org/abs/2112.01488)
- [RRF Paper](https://dl.acm.org/doi/10.1145/1571941.1572114) — Cormack et al., 2009 (Reciprocal Rank Fusion)
- [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)
- [HyDE (Metadata Generation)](https://arxiv.org/abs/2212.10496)

---
<div align="center">
  <i>Built with ❤️ for deterministic, local-first RAG deployments.</i>
</div>
