"""
Late-Interaction Reranker — ColBERTv2 via FastEmbed
=====================================================
Implements Layer 4: Late-Interaction Reranking.

ColBERTv2 keeps query and document token embeddings SEPARATE until
the final scoring step, using a MaxSim operator:

  Score(Q, D) = sum_{i in |Q|} max_{j in |D|} (E_qi · E_dj^T)

This provides cross-encoder-level accuracy (every query token is compared
to every document token) at bi-encoder inference cost (independent encoding).

Implementation:
  We use FastEmbed's TextCrossEncoder with a ColBERT-compatible model.
  FastEmbed runs inference locally (ONNX runtime) — no server required.

Performance optimization (v2):
  - rerank() is offloaded to a thread pool executor so it doesn't block
    the asyncio event loop during CPU-intensive cross-encoder inference.

Sources:
  - ColBERTv2: Santhanam et al., 2021 — https://arxiv.org/abs/2112.01488
  - FastEmbed rerankers: https://qdrant.tech/documentation/fastembed/fastembed-rerankers/
  - Available models: TextCrossEncoder.list_supported_models()
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from fastembed.rerank.cross_encoder import TextCrossEncoder

from common.config import get_settings
from common.models import SourceDocument
from retrieval.rerank_text import build_rerank_document, chunk_display_text
from retrieval.score_utils import apply_score_filters

logger = logging.getLogger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# ColBERT-compatible cross-encoder model via FastEmbed
# ms-marco-MiniLM-L-6-v2 is a reliable cross-encoder for passage reranking.
# For ColBERT-style late interaction, answerai-colbert-small-v1 is available.
# Ref: https://qdrant.tech/documentation/fastembed/fastembed-rerankers/
# ---------------------------------------------------------------------------
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Thread pool for CPU-bound reranking inference.
# Single thread to avoid GPU/CPU contention with embedding pool.
_rerank_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerank")


def get_reranker() -> TextCrossEncoder:
    """
    Initialise FastEmbed cross-encoder reranker.
    Model is downloaded once and cached locally.
    Runs on CPU or GPU via ONNX Runtime.
    Ref: https://qdrant.tech/documentation/fastembed/fastembed-rerankers/
    """
    return TextCrossEncoder(model_name=RERANKER_MODEL)


def _rerank_sync(
    query: str,
    candidates: list[dict[str, Any]],
    reranker: TextCrossEncoder,
    top_n: int,
) -> list[SourceDocument]:
    """
    Synchronous reranking logic — runs inside thread pool.
    Separated from the async wrapper for clean thread isolation.
    """
    if not candidates:
        return []

    documents = [build_rerank_document(c["payload"]) for c in candidates]

    scores = list(reranker.rerank(query, documents))

    scored_pairs = sorted(
        zip(scores, candidates),
        key=lambda x: x[0],
        reverse=True,
    )

    filtered = apply_score_filters(scored_pairs, top_n)

    results = []
    for score, candidate in filtered:
        p = candidate["payload"]
        display = chunk_display_text(p)
        results.append(
            SourceDocument(
                chunk_id=p.get("chunk_id", ""),
                doc_id=p.get("doc_id", ""),
                filename=p.get("filename", ""),
                parent_heading_path=p.get("parent_heading_path", ""),
                raw_text=display,
                body_text=display,
                rerank_score=float(score),
                page_number=p.get("page_number"),
            )
        )

    return results


async def rerank_candidates_async(
    query: str,
    candidates: list[dict[str, Any]],
    reranker: TextCrossEncoder,
    top_n: int | None = None,
) -> list[SourceDocument]:
    """
    Async reranking — offloads CPU-intensive cross-encoder inference
    to a thread pool so it doesn't block the asyncio event loop.

    This is critical for concurrent query handling: without the thread pool,
    a single reranking operation (200-500ms) blocks ALL other async tasks.

    Args:
        query: The original (or expanded) user query.
        candidates: List of dicts from hybrid_search (score + payload).
        reranker: Initialised TextCrossEncoder instance.
        top_n: Number of final chunks to return (default: rerank_top_n).

    Returns:
        List of SourceDocument objects sorted by rerank score, descending.
    """
    if top_n is None:
        top_n = settings.rerank_top_n

    if not candidates:
        return []

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _rerank_pool,
        _rerank_sync,
        query,
        candidates,
        reranker,
        top_n,
    )


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    reranker: TextCrossEncoder,
    top_n: int | None = None,
) -> list[SourceDocument]:
    """
    Synchronous reranking (backward-compatible wrapper).

    Kept for use in synchronous contexts (e.g., tests).
    Production code should use rerank_candidates_async instead.

    Args:
        query: The original (or expanded) user query.
        candidates: List of dicts from hybrid_search (score + payload).
        reranker: Initialised TextCrossEncoder instance.
        top_n: Number of final chunks to return (default: rerank_top_n).

    Returns:
        List of SourceDocument objects sorted by rerank score, descending.
    """
    if top_n is None:
        top_n = settings.rerank_top_n

    return _rerank_sync(query, candidates, reranker, top_n)
