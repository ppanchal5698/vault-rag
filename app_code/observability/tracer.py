"""
Langfuse Observability — Async Trace & Evaluation Engine
=========================================================
Implements Layer 7: high-throughput observability via Langfuse.

Langfuse uses an async worker architecture backed by ClickHouse for
analytical data storage, providing:
  - Per-node latency traces (Time-to-First-Token, execution time per node)
  - Context recall/precision via LLM-as-Judge evaluations
  - Token usage and cost tracking
  - VRAM strain inference from model invocation patterns

Source: https://langfuse.com/docs/sdk/python/sdk-v3
        https://langfuse.com/docs/scores/model-based-evals
ClickHouse acquisition: https://clickhouse.com/blog/langfuse-and-clickhouse-a-new-data-stack
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from langfuse import Langfuse

from common.config import get_settings
from common.models import SourceDocument

logger = logging.getLogger(__name__)
settings = get_settings()


def get_langfuse_client() -> Optional[Langfuse]:
    """
    Initialise and return a Langfuse client instance.
    Returns None if Langfuse credentials are not configured.
    This allows graceful degradation when observability is disabled.
    Ref: https://langfuse.com/docs/sdk/python/sdk-v3
    """
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        logger.warning("Langfuse credentials not configured — observability disabled")
        return None

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
        flush_at=10,        # Batch size before flushing to ClickHouse
        flush_interval=0.5, # Max seconds between flushes
    )


class RAGTracer:
    """
    Context manager for tracing a complete RAG request through Langfuse.

    Tracks:
    - Total request latency
    - Per-node execution times (guard, planner, retrieval, reranker, synthesis)
    - Input/output token counts
    - Retrieval quality metrics (source count, rerank scores)
    - Guard decisions (safe/unsafe)

    Usage:
        async with RAGTracer(langfuse_client, query) as tracer:
            ...
            tracer.record_planning(sub_queries)
            tracer.record_retrieval(candidates_count)
            tracer.record_synthesis(answer, sources)
    """

    def __init__(
        self,
        langfuse: Optional[Langfuse],
        query: str,
        user_id: Optional[str] = None,
    ) -> None:
        self.langfuse = langfuse
        self.query = query
        self.user_id = user_id
        self.trace = None
        self.start_time = time.monotonic()
        self.node_timings: dict[str, float] = {}

    def __enter__(self):
        if self.langfuse:
            self.trace = self.langfuse.trace(
                name="rag_query",
                input={"query": self.query},
                user_id=self.user_id,
                metadata={"system": "local_rag_v1"},
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.trace:
            total_latency = time.monotonic() - self.start_time
            self.trace.update(
                metadata={
                    "total_latency_ms": round(total_latency * 1000, 2),
                    "node_timings_ms": {
                        k: round(v * 1000, 2)
                        for k, v in self.node_timings.items()
                    },
                }
            )
            # Non-blocking flush — Langfuse SDK handles async dispatch internally
            self.langfuse.flush()

    def record_guard_input(self, is_safe: bool, categories: list[str]) -> None:
        if self.trace:
            self.trace.span(
                name="guard_input",
                input={"query_length": len(self.query)},
                output={"is_safe": is_safe, "categories": categories},
                level="DEFAULT" if is_safe else "WARNING",
            )

    def record_planning(self, sub_queries: list[str], is_simple: bool = False) -> None:
        if self.trace:
            self.trace.generation(
                name="planner",
                model=settings.llm_planner_model,
                input=self.query,
                output=sub_queries,
                metadata={
                    "sub_query_count": len(sub_queries),
                    "simple_factual_routing": is_simple,
                    "quality_warning": len(sub_queries) > 3 and is_simple,
                },
            )

    def record_retrieval(
        self,
        candidates_count: int,
        reranked_sources: list[SourceDocument],
        requested_top_k: int = 5,
    ) -> None:
        if self.trace:
            top_score = reranked_sources[0].rerank_score if reranked_sources else 0.0
            self.trace.span(
                name="hybrid_retrieval",
                input={"candidates_requested": settings.retrieval_top_k_candidates},
                output={
                    "candidates_retrieved": candidates_count,
                    "after_rerank": len(reranked_sources),
                    "requested_top_k": requested_top_k,
                    "top_rerank_score": top_score,
                    "low_confidence": top_score < settings.rerank_min_score,
                    "partial_results": len(reranked_sources) < requested_top_k,
                },
                level="WARNING" if top_score < settings.rerank_min_score else "DEFAULT",
            )

    def record_synthesis(
        self,
        answer: str,
        model: str,
        sources: list[SourceDocument],
    ) -> None:
        if self.trace:
            self.trace.generation(
                name="synthesis",
                model=model,
                input={"sources_count": len(sources)},
                output=answer,
                usage={
                    # Approximate token counts — exact counts require Ollama response headers
                    "input": sum(len(s.raw_text.split()) for s in sources),
                    "output": len(answer.split()),
                },
            )

    def record_guard_output(self, is_safe: bool, retry_count: int) -> None:
        if self.trace:
            self.trace.span(
                name="guard_output",
                output={"is_safe": is_safe, "retry_count": retry_count},
                level="DEFAULT" if is_safe else "WARNING",
            )

    def get_trace_id(self) -> Optional[str]:
        return self.trace.id if self.trace else None


async def run_llm_judge_evaluation(
    langfuse: Optional[Langfuse],
    trace_id: str,
    query: str,
    answer: str,
    contexts: list[str],
    http_client,
) -> None:
    """
    LLM-as-Judge context recall/precision evaluation using qwen2.5:14b.
    Runs asynchronously and posts scores to Langfuse.

    Metrics:
      - Context Recall: Does the answer cover all relevant info in contexts?
      - Faithfulness: Is every claim in the answer supported by contexts?

    Source: RAGAS evaluation framework concepts
    Ref: https://langfuse.com/docs/scores/model-based-evals
    """
    if not langfuse or not trace_id:
        return

    import json

    judge_prompt = f"""Rate the quality of this RAG response on two dimensions:

CONTEXT: {" ".join(contexts)[:2000]}

QUESTION: {query}

ANSWER: {answer}

Rate each dimension from 0.0 to 1.0:
1. faithfulness: Are all claims in the answer supported by the context? (1.0 = fully supported)
2. context_recall: Does the answer cover all relevant information from the context? (1.0 = complete coverage)

Respond with ONLY valid JSON:
{{"faithfulness": 0.0-1.0, "context_recall": 0.0-1.0}}"""

    try:
        response = await http_client.post(
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": settings.llm_judge_model,
                "messages": [{"role": "user", "content": judge_prompt}],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 128},
            },
            timeout=60.0,
        )
        response.raise_for_status()
        raw = response.json()["message"]["content"]

        # Parse scores
        import re
        match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if match:
            scores = json.loads(match.group())
            for metric_name, score_value in scores.items():
                if isinstance(score_value, (int, float)):
                    langfuse.score(
                        trace_id=trace_id,
                        name=metric_name,
                        value=float(score_value),
                        data_type="NUMERIC",
                        comment="LLM-as-Judge evaluation",
                    )
    except Exception as exc:
        logger.warning("LLM judge evaluation failed: %s", exc)
