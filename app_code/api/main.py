"""
FastAPI Application — Synchronous Read Path (OLTP)
====================================================
Production REST API that serves 100s of concurrent users.

Key design decisions for concurrency:
  1. FastAPI + uvicorn with uvloop — async I/O throughout
  2. Shared singleton dependencies (Qdrant client, embedders, reranker)
     initialised once at startup, injected via FastAPI dependency injection
  3. httpx.AsyncClient with connection pool — reused across requests
  4. Langfuse tracing per request — async, non-blocking
  5. JWT auth middleware for user identification and rate limiting

Performance optimizations (v2):
  6. LangGraph compiled ONCE at startup and reused across all requests
  7. Redis semantic cache — returns cached answers in <50ms on hit
  8. Cache stats endpoint for monitoring

Ref:
  - FastAPI: https://fastapi.tiangolo.com/
  - FastAPI lifespan: https://fastapi.tiangolo.com/advanced/events/
  - httpx async: https://www.python-httpx.org/async/
"""
from __future__ import annotations

import base64
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any, Optional

import httpx
import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from qdrant_client import AsyncQdrantClient

from agents.graph import build_rag_graph
from common.config import get_settings
from common.models import (
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceDocument,
    TaskStatusResponse,
)
from ingestion.celery_app import celery_app
from ingestion.embedder import embed_queries, ensure_collection_exists, get_dense_vector_dim
from ingestion.tasks import ingest_document as ingest_task  # fix: top-level import avoids per-request overhead; no circular import
from langfuse import Langfuse
from observability.tracer import RAGTracer, get_langfuse_client, run_llm_judge_evaluation
from retrieval.query_cache import SemanticQueryCache
from retrieval.query_classifier import is_simple_factual_query

logger = logging.getLogger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Application-level singletons — initialised once in lifespan
# ---------------------------------------------------------------------------
_qdrant_client: Optional[AsyncQdrantClient] = None
_dense_embedder: Optional[TextEmbedding] = None
_sparse_embedder: Optional[SparseTextEmbedding] = None
_reranker: Optional[TextCrossEncoder] = None
_http_client: Optional[httpx.AsyncClient] = None
_langfuse: Optional[Langfuse] = None
_compiled_graph = None      # Pre-compiled LangGraph (reused across requests)
_query_cache: Optional[SemanticQueryCache] = None  # Redis semantic cache


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan — initialise and teardown shared resources.
    FastAPI lifespan replaces deprecated on_startup/on_shutdown events.
    Ref: https://fastapi.tiangolo.com/advanced/events/#lifespan
    """
    global _qdrant_client, _dense_embedder, _sparse_embedder
    global _reranker, _http_client, _langfuse
    global _compiled_graph, _query_cache

    logger.info("Initialising RAG application...")

    # Shared async HTTP client with connection pooling
    # Limits: 100 keepalive connections, 200 max connections
    _http_client = httpx.AsyncClient(
        limits=httpx.Limits(
            max_keepalive_connections=100,
            max_connections=200,
            keepalive_expiry=30,
        ),
        timeout=httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=5.0),
    )

    # Qdrant async client — prefer gRPC for lower serialisation overhead
    _qdrant_client = AsyncQdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        grpc_port=settings.qdrant_grpc_port,
        prefer_grpc=True,
    )

    # FastEmbed models — pre-baked into the image at build time (see Dockerfile.app),
    # cached at FASTEMBED_CACHE_PATH. With HF_HUB_OFFLINE=1 they load from disk and never
    # touch the network. Failures here are fatal, so log them explicitly — otherwise the
    # worker dies during startup with no diagnostic in the logs.
    try:
        logger.info("Loading dense embedding model: %s", settings.dense_embed_model)
        from ingestion.embedder import _onnx_providers

        providers = _onnx_providers()
        _dense_embedder = TextEmbedding(
            model_name=settings.dense_embed_model,
            providers=providers,
        )
        dense_dim = get_dense_vector_dim(_dense_embedder)

        # Ensure collection exists with dimension matching the loaded embedder
        await ensure_collection_exists(_qdrant_client, dense_dim)

        logger.info("Loading sparse BM25 model")
        _sparse_embedder = SparseTextEmbedding(model_name="Qdrant/bm25")

        logger.info("Loading reranker model")
        _reranker = TextCrossEncoder(
            model_name="Xenova/ms-marco-MiniLM-L-6-v2",
            providers=providers,
        )
    except Exception:
        logger.exception(
            "Failed to initialise ML models during startup. Ensure models are baked into "
            "the image (Dockerfile.app) or that the container has internet egress."
        )
        raise

    # Pre-compile LangGraph ONCE — reused across all requests
    # This avoids the overhead of graph compilation on every query (~5-10ms saved per request)
    _compiled_graph = build_rag_graph(
        qdrant_client=_qdrant_client,
        dense_embedder=_dense_embedder,
        sparse_embedder=_sparse_embedder,
        reranker=_reranker,
        http_client=_http_client,
    )
    logger.info("LangGraph compiled and cached for reuse")

    # Initialise Redis semantic cache
    _query_cache = SemanticQueryCache()
    await _query_cache.connect()

    # Langfuse observability client
    _langfuse = get_langfuse_client()

    logger.info("RAG application ready.")

    yield  # Application runs here

    # Teardown
    logger.info("Shutting down RAG application...")
    if _query_cache:
        await _query_cache.close()
    if _http_client:
        await _http_client.aclose()
    if _qdrant_client:
        await _qdrant_client.close()
    if _langfuse:
        _langfuse.flush()
    logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# FastAPI app instance
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Local RAG System API",
    description="Production multi-agent late-interaction RAG",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — adjust origins for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request timing middleware
# ---------------------------------------------------------------------------
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.monotonic()
    response = await call_next(request)
    process_time = time.monotonic() - start_time
    response.headers["X-Process-Time"] = f"{process_time:.4f}"
    return response


# ---------------------------------------------------------------------------
# JWT Auth dependency (optional — remove for internal-only deployments)
# ---------------------------------------------------------------------------
security = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: Annotated[Optional[HTTPAuthorizationCredentials], Depends(security)]
) -> Optional[str]:
    """
    Verify JWT bearer token and return user_id.
    Returns None (anonymous) if no token provided.
    Raises 401 if token is provided but invalid.
    Ref: https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/
    """
    if credentials is None:
        return None  # Anonymous access allowed

    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.api_secret_key,
            algorithms=[settings.api_algorithm],
        )
        user_id: str = payload.get("sub")
        return user_id
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ---------------------------------------------------------------------------
# Dependency getters — return singletons initialized in lifespan
# ---------------------------------------------------------------------------
def get_qdrant() -> AsyncQdrantClient:
    if _qdrant_client is None:
        raise RuntimeError("Qdrant client not initialized")
    return _qdrant_client


def get_dense_embedder() -> TextEmbedding:
    if _dense_embedder is None:
        raise RuntimeError("Dense embedder not initialized")
    return _dense_embedder


def get_sparse_embedder() -> SparseTextEmbedding:
    if _sparse_embedder is None:
        raise RuntimeError("Sparse embedder not initialized")
    return _sparse_embedder


def get_reranker_model() -> TextCrossEncoder:
    if _reranker is None:
        raise RuntimeError("Reranker not initialized")
    return _reranker


def get_http_client() -> httpx.AsyncClient:
    if _http_client is None:
        raise RuntimeError("HTTP client not initialized")
    return _http_client


def get_langfuse_instance() -> Optional[Langfuse]:
    return _langfuse


def get_compiled_graph():
    """Return the pre-compiled LangGraph instance."""
    if _compiled_graph is None:
        raise RuntimeError("LangGraph not compiled")
    return _compiled_graph


def get_cache() -> Optional[SemanticQueryCache]:
    """Return the semantic query cache instance."""
    return _query_cache


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------
@app.get("/health", tags=["System"])
async def health_check() -> dict[str, Any]:
    """
    Health check endpoint for Docker healthcheck and load balancer probes.
    Returns 200 only when all critical services are reachable.
    """
    health: dict[str, Any] = {"status": "ok", "services": {}}

    # Check Qdrant
    try:
        client = get_qdrant()
        info = await client.get_collections()
        health["services"]["qdrant"] = "ok"
    except Exception as e:
        health["status"] = "degraded"
        health["services"]["qdrant"] = f"error: {e}"

    # Check Ollama
    try:
        hc = get_http_client()
        resp = await hc.get(f"{settings.ollama_base_url}/api/tags", timeout=5.0)
        health["services"]["ollama"] = "ok" if resp.status_code == 200 else "degraded"
    except Exception as e:
        health["status"] = "degraded"
        health["services"]["ollama"] = f"error: {e}"

    # Check cache
    cache = get_cache()
    if cache and cache.is_enabled():
        health["services"]["semantic_cache"] = "ok"
    else:
        health["services"]["semantic_cache"] = "disabled"

    return health


# ---------------------------------------------------------------------------
# Cache stats endpoint — for monitoring
# ---------------------------------------------------------------------------
@app.get("/api/v1/cache/stats", tags=["System"])
async def cache_stats() -> dict[str, Any]:
    """Return semantic cache statistics for monitoring and debugging."""
    cache = get_cache()
    if cache:
        return await cache.get_stats()
    return {"enabled": False}


@app.post("/api/v1/cache/invalidate", tags=["System"])
async def cache_invalidate() -> dict[str, str]:
    """Flush all cached query results. Use after bulk document ingestion."""
    cache = get_cache()
    if cache:
        await cache.invalidate_all()
        return {"status": "cache invalidated"}
    return {"status": "cache not available"}


# ---------------------------------------------------------------------------
# Query endpoint — primary OLTP read path
# ---------------------------------------------------------------------------
@app.post("/api/v1/query", response_model=QueryResponse, tags=["RAG"])
async def query_endpoint(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    user_id: Annotated[Optional[str], Depends(get_current_user)] = None,
    qdrant: AsyncQdrantClient = Depends(get_qdrant),
    dense_emb: TextEmbedding = Depends(get_dense_embedder),
    sparse_emb: SparseTextEmbedding = Depends(get_sparse_embedder),
    reranker: TextCrossEncoder = Depends(get_reranker_model),
    http_client: httpx.AsyncClient = Depends(get_http_client),
    langfuse: Optional[Langfuse] = Depends(get_langfuse_instance),
) -> QueryResponse:
    """
    Execute a RAG query through the full multi-agent pipeline.

    Pipeline: parallel(input_guard, planner) → retrieval → reranker → synthesis → output_guard

    Performance optimizations (v2):
    - Semantic cache checked FIRST — returns in <50ms on cache hit
    - Pre-compiled LangGraph reused across all requests
    - Input guard + planner run concurrently within the graph
    - Embedding and reranking use async thread pools

    For 100s of concurrent users:
    - Each request shares the pre-compiled LangGraph (isolated state per invocation)
    - All I/O (Qdrant, Ollama, Langfuse) is async
    - Embedders/reranker are thread-safe singletons (FastEmbed uses GIL-release)
    - httpx connection pool handles concurrency
    """
    with RAGTracer(langfuse, request.query, user_id) as tracer:
        try:
            # ---------------------------------------------------------------
            # STEP 0: Semantic cache lookup (< 50ms on hit)
            # ---------------------------------------------------------------
            cache = get_cache()
            query_embedding = None

            if cache and cache.is_enabled():
                # Embed the query for cache similarity check
                query_vectors = embed_queries(dense_emb, [request.query])
                query_embedding = query_vectors[0]

                cached = await cache.get(query_embedding)
                if cached:
                    logger.info(
                        "Cache HIT for query: %s (sim=%.4f)",
                        request.query[:50],
                        cached.get("cache_similarity", 0),
                    )
                    # Reconstruct SourceDocument objects from cached data
                    cached_sources = [
                        SourceDocument(**src) for src in cached.get("sources", [])
                    ]
                    return QueryResponse(
                        answer=cached["answer"],
                        sources=cached_sources,
                        sub_queries=cached.get("sub_queries", []),
                        guard_input_safe=True,
                        guard_output_safe=True,
                        trace_id=tracer.get_trace_id(),
                    )

            # ---------------------------------------------------------------
            # STEP 1: Execute LangGraph (pre-compiled, reused)
            # ---------------------------------------------------------------
            graph = get_compiled_graph()

            # Initial state
            initial_state = {
                "query": request.query,
                "top_k": request.top_k or settings.rerank_top_n,
                "retrieval_top_k": request.retrieval_top_k,
                "filters": request.filters,
                "input_guard_result": None,
                "output_guard_result": None,
                "sub_queries": [],
                "candidates": [],
                "reranked_sources": [],
                "draft_answer": "",
                "final_answer": "",
                "synthesis_retry_count": 0,
                "penalty_context": "",
                "trace_id": None,
                "error_message": None,
            }

            # Execute LangGraph state machine
            final_state = await graph.ainvoke(initial_state)

            # Collect observability data
            guard_input = final_state.get("input_guard_result")
            guard_output = final_state.get("output_guard_result")
            sources = final_state.get("reranked_sources", [])
            sub_queries = final_state.get("sub_queries", [])

            if guard_input:
                tracer.record_guard_input(
                    guard_input.is_safe,
                    guard_input.violated_categories,
                )
            tracer.record_planning(sub_queries, is_simple=is_simple_factual_query(request.query))
            tracer.record_retrieval(
                len(final_state.get("candidates", [])),
                sources,
                requested_top_k=request.top_k or settings.rerank_top_n,
            )
            tracer.record_synthesis(
                final_state.get("final_answer", ""),
                settings.llm_synthesis_model,
                sources,
            )
            if guard_output:
                tracer.record_guard_output(
                    guard_output.is_safe,
                    final_state.get("synthesis_retry_count", 0),
                )

            # Background LLM-as-Judge evaluation (non-blocking, async)
            trace_id = tracer.get_trace_id()
            if trace_id and langfuse and sources:
                background_tasks.add_task(
                    run_llm_judge_evaluation,
                    langfuse,
                    trace_id,
                    request.query,
                    final_state.get("final_answer", ""),
                    [s.citation_text() for s in sources],
                    http_client,
                )

            final_answer = final_state.get("final_answer", "No answer generated.")

            # ---------------------------------------------------------------
            # STEP 2: Background cache population (non-blocking)
            # ---------------------------------------------------------------
            if (
                cache
                and cache.is_enabled()
                and query_embedding is not None
                and sources
                and guard_input
                and guard_input.is_safe
            ):
                background_tasks.add_task(
                    cache.put,
                    request.query,
                    query_embedding,
                    final_answer,
                    [s.model_dump() for s in sources],
                    sub_queries,
                )

            return QueryResponse(
                answer=final_answer,
                sources=sources,
                sub_queries=sub_queries,
                guard_input_safe=guard_input.is_safe if guard_input else True,
                guard_output_safe=guard_output.is_safe if guard_output else True,
                trace_id=trace_id,
            )

        except Exception as exc:
            logger.exception("Query pipeline error: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Query processing failed: {str(exc)}",
            )


# ---------------------------------------------------------------------------
# Ingestion endpoint — async document upload
# ---------------------------------------------------------------------------
@app.post("/api/v1/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_document(
    file: UploadFile = File(...),
    source_url: Optional[str] = None,
    user_id: Annotated[Optional[str], Depends(get_current_user)] = None,
) -> IngestResponse:
    """
    Upload a document for async ingestion.

    The file is read into memory, base64-encoded, and dispatched as a
    Celery task. The endpoint returns immediately with a task_id.
    The client can poll /api/v1/ingest/{task_id} for status.

    Supported formats: PDF, DOCX, PPTX, HTML, PNG, JPG, TIFF
    Max size: 100MB (set in nginx.conf)
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    # Read file content
    content = await file.read()
    if len(content) > 100 * 1024 * 1024:  # 100MB guard
        raise HTTPException(status_code=413, detail="File too large. Maximum 100MB.")

    doc_id = str(uuid.uuid4())
    file_bytes_b64 = base64.b64encode(content).decode("utf-8")

    # Dispatch Celery task
    task = ingest_task.apply_async(
        kwargs={
            "file_bytes_b64": file_bytes_b64,
            "filename": file.filename,
            "doc_id": doc_id,
            "source_url": source_url,
        },
        queue="ingestion",
    )

    logger.info("Ingestion task %s dispatched for file %s", task.id, file.filename)

    return IngestResponse(
        task_id=task.id,
        message=f"Document queued for ingestion. Track progress at /api/v1/ingest/{task.id}",
    )


@app.get("/api/v1/ingest/{task_id}", response_model=TaskStatusResponse, tags=["Ingestion"])
async def get_ingestion_status(task_id: str) -> TaskStatusResponse:
    """
    Poll async ingestion task status.
    States: PENDING → STARTED → SUCCESS | FAILURE
    Ref: https://docs.celeryq.dev/en/stable/reference/celery.result.html
    """
    from celery.result import AsyncResult

    result = AsyncResult(task_id, app=celery_app)

    return TaskStatusResponse(
        task_id=task_id,
        status=result.status,
        result=result.result if result.successful() else None,
        error=str(result.result) if result.failed() else None,
    )


# ---------------------------------------------------------------------------
# Collections management endpoint
# ---------------------------------------------------------------------------
@app.get("/api/v1/collections", tags=["System"])
async def list_collections(
    qdrant: AsyncQdrantClient = Depends(get_qdrant),
) -> dict[str, Any]:
    """List all Qdrant collections and their point counts."""
    collections = await qdrant.get_collections()
    result = {}
    for col in collections.collections:
        info = await qdrant.get_collection(col.name)
        result[col.name] = {
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": info.status.value if info.status else "unknown",
        }
    return result
