"""
LangGraph Multi-Agent State Machine — Production RAG Orchestrator
==================================================================
Implements Layer 5: Deterministic cyclic state machine via LangGraph.

Graph topology:
  parallel(input_guard, planner) → retrieval_executor → reranker
              → synthesis → output_guard → [DONE or retry_synthesis]

Performance optimizations (v2):
  1. Input guard + planner run CONCURRENTLY (saves ~2-8s per query)
  2. Graph is pre-compiled once and reused across all requests
  3. Reranker uses async thread pool (non-blocking)

The graph enforces deterministic execution order with cycle support
for the hallucination retry loop (output_guard → synthesis, max 2 cycles).

Sources:
  - LangGraph: https://langchain-ai.github.io/langgraph/
  - LangGraph state machines: https://langchain-ai.github.io/langgraph/concepts/
  - deepseek-r1 via Ollama: https://ollama.com/library/deepseek-r1
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Optional, TypedDict

import httpx
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from langgraph.graph import END, START, StateGraph
from qdrant_client import AsyncQdrantClient
from tenacity import retry, stop_after_attempt, wait_exponential

from common.config import get_settings
from common.models import GuardResult, SourceDocument
from retrieval.hybrid_search import multi_query_hybrid_search
from retrieval.query_classifier import (
    expand_simple_factual_query,
    is_entity_query,
    is_simple_factual_query,
)
from retrieval.reranker import rerank_candidates_async
from security.guard import check_input_safety, check_output_grounding

logger = logging.getLogger(__name__)
settings = get_settings()

# ---------------------------------------------------------------------------
# Maximum retry cycles for hallucination-detected responses
# After MAX_SYNTHESIS_RETRIES, return best available answer with a caveat
# ---------------------------------------------------------------------------
MAX_SYNTHESIS_RETRIES = 2


# ---------------------------------------------------------------------------
# LangGraph State — shared mutable state across all nodes
# Ref: https://langchain-ai.github.io/langgraph/concepts/low_level/#state
# ---------------------------------------------------------------------------
class RAGState(TypedDict):
    # Input
    query: str
    top_k: int
    retrieval_top_k: Optional[int]
    filters: Optional[dict[str, Any]]

    # Security
    input_guard_result: Optional[GuardResult]
    output_guard_result: Optional[GuardResult]

    # Planning
    sub_queries: list[str]

    # Retrieval
    candidates: list[dict[str, Any]]
    reranked_sources: list[SourceDocument]

    # Synthesis
    draft_answer: str
    final_answer: str
    synthesis_retry_count: int

    # Penalty accumulation for hallucination retry
    penalty_context: str

    # Observability
    trace_id: Optional[str]
    error_message: Optional[str]


# ---------------------------------------------------------------------------
# Ollama LLM caller — direct HTTP (no LangChain LLM wrapper needed)
# Using LangChain LLM wrappers adds unnecessary abstraction;
# direct HTTP calls to Ollama are explicit and debuggable.
# Ref: https://github.com/ollama/ollama/blob/main/docs/api.md
# ---------------------------------------------------------------------------
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    reraise=True,
)
async def _call_ollama_chat(
    model: str,
    messages: list[dict[str, str]],
    http_client: httpx.AsyncClient,
    temperature: float = 0.0,
    num_predict: int = 2048,
) -> str:
    """
    Non-streaming chat completion via local Ollama.
    temperature=0.0 for planner/synthesis (deterministic reasoning).
    Ref: https://github.com/ollama/ollama/blob/main/docs/api.md#chat-request
    """
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    resp = await http_client.post(
        f"{settings.ollama_base_url}/api/chat",
        json=payload,
        timeout=180.0,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


# ---------------------------------------------------------------------------
# Node functions — each takes state, returns partial state update
# Ref: https://langchain-ai.github.io/langgraph/concepts/low_level/#nodes
# ---------------------------------------------------------------------------

async def node_guard_and_plan(
    state: RAGState,
    http_client: httpx.AsyncClient,
) -> dict[str, Any]:
    """
    CONCURRENT Gate 1 + Planner: Run input guard and query planner in parallel.

    This is the key latency optimization — instead of running sequentially
    (guard ~2s + planner ~5s = 7s), both run concurrently and complete in
    max(guard, planner) ≈ 5s, saving ~2s per query.

    If the guard blocks the query, the planner result is discarded.
    """
    query = state["query"]

    # Create both tasks
    guard_task = asyncio.create_task(
        check_input_safety(query, http_client)
    )
    planner_task = asyncio.create_task(
        _plan_sub_queries(query, http_client)
    )

    # Await both concurrently
    guard_result, sub_queries = await asyncio.gather(
        guard_task, planner_task
    )

    return {
        "input_guard_result": guard_result,
        "sub_queries": sub_queries,
    }


async def _plan_sub_queries(
    query: str,
    http_client: httpx.AsyncClient,
) -> list[str]:
    """
    Planner logic: decomposes the user query into targeted sub-queries.

    Simple factual / entity queries use lightweight heuristic expansion instead of
    an LLM call. Complex queries use deepseek-r1 decomposition.
    """
    if is_simple_factual_query(query):
        sub_queries = expand_simple_factual_query(query)
        logger.info("Simple factual query — using %d heuristic sub-queries", len(sub_queries))
        return sub_queries

    planner_prompt = f"""You are a search query decomposition specialist. Your task is to break down a complex user query into 3-5 targeted search queries that will retrieve all necessary information from a document database.

Rules:
1. Each sub-query should target a DIFFERENT aspect of the user's question
2. Sub-queries should use varied vocabulary (synonyms, related terms) to improve recall
3. Include both conceptual queries (for dense search) and specific keyword queries (for sparse search)
4. For ownership/source questions, include sub-queries like "letterhead company name", "employer legal name", "document issuer"
5. Return ONLY a JSON array of strings, no other text

User query: "{query}"

Return format: ["sub-query 1", "sub-query 2", "sub-query 3"]"""

    try:
        raw = await _call_ollama_chat(
            model=settings.llm_planner_model,
            messages=[{"role": "user", "content": planner_prompt}],
            http_client=http_client,
            temperature=0.0,
            num_predict=512,
        )

        # Parse JSON array from response
        match = re.search(r"\[.*?\]", raw, re.DOTALL)
        if match:
            sub_queries = json.loads(match.group())
            if isinstance(sub_queries, list) and len(sub_queries) >= 1:
                # Always include the original query
                if query not in sub_queries:
                    sub_queries.insert(0, query)
                return sub_queries[:5]

    except Exception as exc:
        logger.warning("Planner failed, falling back to original query: %s", exc)

    # Fallback: use original query only
    return [query]


async def node_retrieval_executor(
    state: RAGState,
    qdrant_client: AsyncQdrantClient,
    dense_embedder: TextEmbedding,
    sparse_embedder: SparseTextEmbedding,
) -> dict[str, Any]:
    """
    Retrieval Executor Node: executes all sub-queries concurrently
    via Qdrant hybrid search, deduplicates by chunk_id.
    """
    from qdrant_client import models as qdrant_models

    qdrant_filter = None
    if state.get("filters"):
        qdrant_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key=k,
                    match=qdrant_models.MatchValue(value=v),
                )
                for k, v in state["filters"].items()
            ]
        )

    candidates = await multi_query_hybrid_search(
        client=qdrant_client,
        sub_queries=state["sub_queries"],
        dense_embedder=dense_embedder,
        sparse_embedder=sparse_embedder,
        top_k=state.get("retrieval_top_k") or settings.retrieval_top_k_candidates,
        filters=qdrant_filter,
    )
    return {"candidates": candidates}


async def node_reranker(
    state: RAGState,
    reranker: TextCrossEncoder,
) -> dict[str, Any]:
    """
    Reranker Node: ColBERT-style cross-encoder reranking.
    Narrows top-100 candidates to top-5 high-precision chunks.

    Now async — offloads CPU-intensive inference to thread pool
    so the event loop stays responsive for other requests.
    """
    reranked = await rerank_candidates_async(
        query=state["query"],
        candidates=state["candidates"],
        reranker=reranker,
        top_n=state.get("top_k", settings.rerank_top_n),
    )
    return {"reranked_sources": reranked}


async def node_synthesis(
    state: RAGState,
    http_client: httpx.AsyncClient,
) -> dict[str, Any]:
    """
    Synthesis Node: consolidates retrieved contexts into a grounded answer.

    Includes penalty token in retry scenarios (hallucination detected).
    Abstains when no sources pass rerank confidence thresholds.
    """
    sources = state["reranked_sources"]
    if not sources:
        return {
            "draft_answer": "I could not find relevant information in the knowledge base to answer your question.",
            "final_answer": "I could not find relevant information in the knowledge base to answer your question.",
            "synthesis_retry_count": state.get("synthesis_retry_count", 0),
        }

    top_score = sources[0].rerank_score
    if top_score < settings.rerank_min_score:
        msg = "I could not find relevant information in the knowledge base to answer your question."
        return {
            "draft_answer": msg,
            "final_answer": msg,
            "synthesis_retry_count": state.get("synthesis_retry_count", 0),
        }

    # Build context from reranked sources
    context_parts = []
    for i, src in enumerate(sources, 1):
        page_info = f", page {src.page_number}" if src.page_number else ""
        context_parts.append(
            f"[Source {i}: {src.filename}{page_info}, {src.parent_heading_path}]\n{src.citation_text()}"
        )
    context = "\n\n---\n\n".join(context_parts)

    # Add penalty token if this is a retry after hallucination detection
    penalty = ""
    if state.get("penalty_context"):
        penalty = f"""

IMPORTANT CONSTRAINT — PREVIOUS RESPONSE WAS FLAGGED:
{state["penalty_context"]}
You MUST only state facts that are EXPLICITLY present in the provided context.
If uncertain, say "The provided documents do not contain information about X."
"""

    entity_guidance = ""
    if is_entity_query(state["query"]):
        entity_guidance = """

For company or person names, quote the exact phrase from the context.
Prefer letterhead, signature block, and opening paragraphs over boilerplate policy sections.
Keep the answer concise.
"""

    synthesis_prompt = f"""You are a precise document question-answering assistant. Answer the user's question using ONLY the information in the provided context. Do not add external knowledge.

If the context does not contain enough information, explicitly state what is missing.
Cite your sources using [Source N] notation.{entity_guidance}{penalty}

CONTEXT:
{context}

USER QUESTION: {state["query"]}

Provide a comprehensive, accurate answer based solely on the context above:"""

    try:
        answer = await _call_ollama_chat(
            model=settings.llm_synthesis_model,
            messages=[{"role": "user", "content": synthesis_prompt}],
            http_client=http_client,
            temperature=0.0,
            num_predict=2048,
        )
        return {
            "draft_answer": answer,
            "synthesis_retry_count": state.get("synthesis_retry_count", 0),
        }
    except Exception as exc:
        logger.error("Synthesis failed: %s", exc)
        return {
            "draft_answer": f"Synthesis error: {exc}",
            "synthesis_retry_count": state.get("synthesis_retry_count", 0),
        }


async def node_output_guard(
    state: RAGState,
    http_client: httpx.AsyncClient,
) -> dict[str, Any]:
    """
    Gate 2: Verify draft answer is grounded in retrieved sources.
    If hallucination detected and retries not exhausted, trigger retry.
    """
    context_texts = [src.citation_text() for src in state["reranked_sources"]]
    result = await check_output_grounding(
        query=state["query"],
        response=state["draft_answer"],
        context_texts=context_texts,
        http_client=http_client,
    )

    updates: dict[str, Any] = {"output_guard_result": result}

    if result.is_safe:
        updates["final_answer"] = state["draft_answer"]
    else:
        # Build penalty context for synthesis retry
        updates["penalty_context"] = (
            f"Previous answer was flagged: {result.violated_categories}. "
            f"Flagged answer: {state['draft_answer'][:500]}"
        )
        updates["synthesis_retry_count"] = state.get("synthesis_retry_count", 0) + 1

        # If retries exhausted, accept best answer with disclaimer
        if updates["synthesis_retry_count"] >= MAX_SYNTHESIS_RETRIES:
            updates["final_answer"] = (
                "[Note: This answer could not be fully verified against sources.] \n\n"
                + state["draft_answer"]
            )

    return updates


def node_error(state: RAGState) -> dict[str, Any]:
    """
    Error node: called when input guard blocks the query.
    Returns a safe, informative refusal message.
    """
    guard_result = state.get("input_guard_result")
    categories = getattr(guard_result, "violated_categories", []) if guard_result else []
    return {
        "final_answer": (
            "I cannot process this request as it violates content safety policies. "
            f"Flagged categories: {', '.join(categories) if categories else 'policy violation'}."
        ),
        "sub_queries": [],
        "candidates": [],
        "reranked_sources": [],
    }


# ---------------------------------------------------------------------------
# Conditional edge routing functions
# Ref: https://langchain-ai.github.io/langgraph/concepts/low_level/#edges
# ---------------------------------------------------------------------------

def route_after_guard_and_plan(state: RAGState) -> str:
    """Route to retrieval if safe, else error node."""
    guard_result = state.get("input_guard_result")
    if guard_result and not guard_result.is_safe:
        return "error"
    return "retrieval_executor"


def route_after_output_guard(state: RAGState) -> str:
    """Route to END if safe or retries exhausted, else retry synthesis."""
    guard_result = state.get("output_guard_result")
    retry_count = state.get("synthesis_retry_count", 0)

    if guard_result and not guard_result.is_safe and retry_count < MAX_SYNTHESIS_RETRIES:
        return "synthesis"  # Retry with penalty token

    return END


# ---------------------------------------------------------------------------
# Graph factory — wires all nodes with dependency injection
# ---------------------------------------------------------------------------

def build_rag_graph(
    qdrant_client: AsyncQdrantClient,
    dense_embedder: TextEmbedding,
    sparse_embedder: SparseTextEmbedding,
    reranker: TextCrossEncoder,
    http_client: httpx.AsyncClient,
):
    """
    Construct and compile the LangGraph state machine.

    All external dependencies are injected via closures — this makes the
    graph stateless and safe for concurrent requests.

    Performance optimization (v2):
      The graph is compiled once and reused across all requests.
      Input guard + planner run as a single CONCURRENT node.

    Ref: https://langchain-ai.github.io/langgraph/how-tos/
    """
    # Wrap async node functions with injected dependencies
    async def _guard_and_plan(state: RAGState) -> dict:
        return await node_guard_and_plan(state, http_client)

    async def _retrieval_executor(state: RAGState) -> dict:
        return await node_retrieval_executor(state, qdrant_client, dense_embedder, sparse_embedder)

    async def _reranker_node(state: RAGState) -> dict:
        return await node_reranker(state, reranker)

    async def _synthesis(state: RAGState) -> dict:
        return await node_synthesis(state, http_client)

    async def _output_guard(state: RAGState) -> dict:
        return await node_output_guard(state, http_client)

    def _error(state: RAGState) -> dict:
        return node_error(state)

    # Build graph — optimized topology
    graph = StateGraph(RAGState)

    # Add nodes
    # NOTE: input_guard + planner are merged into a single concurrent node
    graph.add_node("guard_and_plan", _guard_and_plan)
    graph.add_node("retrieval_executor", _retrieval_executor)
    graph.add_node("reranker", _reranker_node)
    graph.add_node("synthesis", _synthesis)
    graph.add_node("output_guard", _output_guard)
    graph.add_node("error", _error)

    # Add edges — optimized flow
    # START → concurrent(guard + plan) → conditional → retrieval or error
    graph.add_edge(START, "guard_and_plan")
    graph.add_conditional_edges(
        "guard_and_plan",
        route_after_guard_and_plan,
        {"retrieval_executor": "retrieval_executor", "error": "error"},
    )
    graph.add_edge("retrieval_executor", "reranker")
    graph.add_edge("reranker", "synthesis")
    graph.add_edge("synthesis", "output_guard")
    graph.add_conditional_edges(
        "output_guard",
        route_after_output_guard,
        {"synthesis": "synthesis", END: END},
    )
    graph.add_edge("error", END)

    return graph.compile()
