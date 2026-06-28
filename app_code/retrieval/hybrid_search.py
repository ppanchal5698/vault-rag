"""
Hybrid Search — RRF Fusion of Dense + Sparse Retrieval
========================================================
Implements Reciprocal Rank Fusion (RRF) of dense semantic search
and sparse BM25 keyword search within Qdrant's Query API.

Mathematical formulation (from blueprint Layer 3):
  RRF_Score(d) = sum_{m in M} 1 / (k + r_m(d))
  where k=60 (standard smoothing constant), M={dense, sparse}

Performance optimizations (v2):
  - Dense + sparse embeddings computed concurrently via thread pool
  - Multi-query batch embedding: all sub-queries embedded in a single
    batch call instead of N separate embedding calls
  - Qdrant searches for all sub-queries run concurrently

Sources:
  - Qdrant Hybrid Search: https://qdrant.tech/documentation/search/hybrid-queries/
  - RRF algorithm: Cormack et al., 2009 — "Reciprocal Rank Fusion outperforms 
    Condorcet and individual Rank Learning Methods"
  - Qdrant Query API: https://qdrant.tech/articles/hybrid-search/
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.models import (
    FusionQuery,
    NearestQuery,
    Prefetch,
    SparseVector,
)

from common.config import get_settings
from common.models import SourceDocument
from ingestion.embedder import embed_queries

logger = logging.getLogger(__name__)
settings = get_settings()

# Shared thread pool for CPU-bound embedding work.
# FastEmbed uses ONNX Runtime which releases the GIL, so true parallelism
# is achieved even with a small pool. 2 threads avoids GPU contention while
# allowing dense + sparse to run concurrently.
_embed_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="embed")


async def _embed_dense_async(
    dense_embedder: TextEmbedding,
    texts: list[str],
) -> list:
    """Run dense embedding in a thread pool to avoid blocking the event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _embed_pool,
        embed_queries,
        dense_embedder,
        texts,
    )


async def _embed_sparse_async(
    sparse_embedder: SparseTextEmbedding,
    texts: list[str],
) -> list:
    """Run sparse embedding in a thread pool to avoid blocking the event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _embed_pool,
        lambda: list(sparse_embedder.embed(texts)),
    )


async def hybrid_search(
    client: AsyncQdrantClient,
    query_text: str,
    dense_embedder: TextEmbedding,
    sparse_embedder: SparseTextEmbedding,
    top_k: int | None = None,
    filters: Optional[models.Filter] = None,
    # Pre-computed embeddings (used by batch multi-query path)
    _precomputed_dense=None,
    _precomputed_sparse=None,
) -> list[dict[str, Any]]:
    """
    Execute hybrid dense + sparse search with RRF fusion.

    The Qdrant Query API handles RRF fusion natively in a single round-trip:
    1. Prefetch top-k candidates via dense cosine similarity search
    2. Prefetch top-k candidates via sparse BM25 keyword search
    3. Fuse both result sets using RRF (k=60 smoothing constant)
    4. Return final ranked list

    This is more efficient than client-side fusion because Qdrant performs
    the fusion in Rust memory without serialising intermediate results.

    Optimizations (v2):
    - Dense + sparse embeddings are computed concurrently (thread pool)
    - Pre-computed embeddings can be passed in from batch path

    Ref: https://qdrant.tech/documentation/search/hybrid-queries/#reciprocal-rank-fusion

    Args:
        client: Async Qdrant client.
        query_text: Raw user query string.
        dense_embedder: FastEmbed dense embedding model.
        sparse_embedder: FastEmbed sparse BM25 model.
        top_k: Number of candidates to retrieve (default: retrieval_top_k_candidates).
        filters: Optional Qdrant payload filter.
        _precomputed_dense: Pre-computed dense embedding vector (skip embedding).
        _precomputed_sparse: Pre-computed sparse embedding vector (skip embedding).

    Returns:
        List of result dicts with score, chunk_id, and payload.
    """
    if top_k is None:
        top_k = settings.retrieval_top_k_candidates

    collection_name = settings.qdrant_collection_name

    if _precomputed_dense is not None and _precomputed_sparse is not None:
        # Use pre-computed embeddings from batch path
        dense_query_vec = _precomputed_dense
        sparse_query_vec = _precomputed_sparse
    else:
        # Embed dense + sparse CONCURRENTLY (thread pool)
        # This saves ~30-50ms by parallelizing independent compute
        dense_task = _embed_dense_async(dense_embedder, [query_text])
        sparse_task = _embed_sparse_async(sparse_embedder, [query_text])
        dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task)

        dense_query_vec = dense_results[0].tolist()
        sparse_query_vec = sparse_results[0]

    # Build Qdrant Query API request with RRF fusion
    # Ref: https://qdrant.tech/documentation/search/hybrid-queries/
    results = await client.query_points(
        collection_name=collection_name,
        prefetch=[
            # Dense semantic search branch
            Prefetch(
                query=NearestQuery(nearest=dense_query_vec),
                using="dense",
                limit=top_k,
                filter=filters,
            ),
            # Sparse BM25 keyword search branch
            Prefetch(
                query=NearestQuery(
                    nearest=SparseVector(
                        indices=sparse_query_vec.indices.tolist()
                        if hasattr(sparse_query_vec, "indices")
                        else sparse_query_vec["indices"],
                        values=sparse_query_vec.values.tolist()
                        if hasattr(sparse_query_vec, "values")
                        else sparse_query_vec["values"],
                    )
                ),
                using="sparse",
                limit=top_k,
                filter=filters,
            ),
        ],
        # RRF fusion combines both branches
        # k=60 is the standard smoothing constant from the original RRF paper
        query=FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
        with_vectors=False,  # Vectors not needed after retrieval
    )

    return [
        {
            "score": r.score,
            "chunk_id": r.payload.get("chunk_id", ""),
            "payload": r.payload,
        }
        for r in results.points
    ]


async def multi_query_hybrid_search(
    client: AsyncQdrantClient,
    sub_queries: list[str],
    dense_embedder: TextEmbedding,
    sparse_embedder: SparseTextEmbedding,
    top_k: int | None = None,
    filters: Optional[models.Filter] = None,
) -> list[dict[str, Any]]:
    """
    Execute hybrid search for multiple sub-queries concurrently
    and deduplicate results by chunk_id, keeping the highest score.

    Optimizations (v2):
    - All sub-queries are batch-embedded in a SINGLE call (not N separate calls)
    - Dense + sparse batch embedding runs concurrently
    - All Qdrant searches run concurrently with pre-computed embeddings

    Used by the multi-agent planner: the Planner decomposes the user query
    into N sub-queries, each executed concurrently via this function.

    Args:
        client: Async Qdrant client.
        sub_queries: List of planner-generated query variants.
        dense_embedder: FastEmbed dense model.
        sparse_embedder: FastEmbed sparse BM25 model.
        top_k: Candidates per sub-query.
        filters: Optional payload filter.

    Returns:
        Deduplicated, score-merged list of candidate chunks.
    """
    if top_k is None:
        top_k = settings.retrieval_top_k_candidates

    # BATCH embed ALL sub-queries at once (instead of N separate calls)
    # This is dramatically faster: 1 batch call vs N sequential calls
    # Dense + sparse batches run concurrently via thread pool
    dense_task = _embed_dense_async(dense_embedder, sub_queries)
    sparse_task = _embed_sparse_async(sparse_embedder, sub_queries)
    dense_vectors, sparse_vectors = await asyncio.gather(dense_task, sparse_task)

    # Execute all sub-query Qdrant searches concurrently with pre-computed embeddings
    tasks = [
        hybrid_search(
            client,
            q,
            dense_embedder,
            sparse_embedder,
            top_k,
            filters,
            _precomputed_dense=dense_vectors[i].tolist(),
            _precomputed_sparse=sparse_vectors[i],
        )
        for i, q in enumerate(sub_queries)
    ]
    all_results = await asyncio.gather(*tasks)

    # Deduplicate by chunk_id — keep highest score across queries
    seen: dict[str, dict[str, Any]] = {}
    for result_list in all_results:
        for result in result_list:
            cid = result["chunk_id"]
            if cid not in seen or result["score"] > seen[cid]["score"]:
                seen[cid] = result

    # Return sorted by score descending
    return sorted(seen.values(), key=lambda x: x["score"], reverse=True)
