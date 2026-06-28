"""
Celery Ingestion Tasks
=======================
Async document ingestion pipeline tasks.
Each task corresponds to a stage in the OLAP write path:
  1. parse_document  — call Docling service, get structured Markdown
  2. chunk_document  — semantic chunking by AST structure
  3. enrich_chunks   — LLM metadata enrichment (questions + summary)
  4. embed_and_store — dense + sparse embedding, upsert to Qdrant

Tasks are chained via Celery's chord/chain primitives.
Ref: https://docs.celeryq.dev/en/stable/userguide/canvas.html
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import uuid
from typing import Any

import httpx
import nest_asyncio  # fix: allow running coroutines if a loop is already active in the worker
from celery import chain, chord
from qdrant_client import AsyncQdrantClient

from common.config import get_settings
from common.models import ChunkPayload, DocumentStatus
from ingestion.celery_app import celery_app
from ingestion.chunker import RawChunk, chunk_markdown
from ingestion.embedder import (
    ensure_collection_exists,
    get_dense_embedder,
    get_dense_vector_dim,
    get_sparse_embedder,
    upsert_chunks,
)
from ingestion.enricher import enrich_chunk
from ingestion.text_normalize import normalize_parsed_text

logger = logging.getLogger(__name__)
settings = get_settings()


def _run_async(coro):
    """
    Run an async coroutine from a synchronous Celery task.
    Uses a new event loop per call to avoid loop-reuse issues in workers.
    Ref: https://docs.celeryq.dev/en/stable/userguide/tasks.html#synchronous-subtasks
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()
    nest_asyncio.apply(loop)  # fix: avoid "loop already running" when worker pool runs async
    return loop.run_until_complete(coro)


@celery_app.task(
    bind=True,
    name="ingestion.tasks.ingest_document",
    acks_late=True,
    soft_time_limit=7200,
    time_limit=7500,
)
def ingest_document(
    self,
    file_bytes_b64: str,
    filename: str,
    doc_id: str | None = None,
    source_url: str | None = None,
) -> dict[str, Any]:
    """
    Full ingestion pipeline for a single document.
    Replaces itself with a Celery Chord to process batches in parallel.
    """
    import base64

    if doc_id is None:
        doc_id = str(uuid.uuid4())

    logger.info("Starting ingestion for doc_id=%s filename=%s", doc_id, filename)

    # --- Stage 1: Parse document via Docling ---
    file_bytes = base64.b64decode(file_bytes_b64)
    markdown_text = _parse_via_docling(file_bytes, filename)
    markdown_text = normalize_parsed_text(markdown_text)
    logger.info("Docling parsed %s: %d chars", filename, len(markdown_text))

    # --- Stage 2: Semantic chunking ---
    raw_chunks: list[RawChunk] = chunk_markdown(markdown_text)
    total_chunks = len(raw_chunks)
    logger.info("Chunked %s into %d chunks", filename, total_chunks)

    if total_chunks == 0:
        return {
            "doc_id": doc_id,
            "filename": filename,
            "chunk_count": 0,
            "status": DocumentStatus.COMPLETED.value,
        }

    # --- Stage 3: Split into batches and dispatch Chord ---
    batch_size = 64
    batches = []
    for i in range(0, total_chunks, batch_size):
        batch = raw_chunks[i : i + batch_size]
        # Serialize dataclasses to dicts for Celery transport
        batches.append([dataclasses.asdict(c) for c in batch])

    header = [
        process_batch_task.s(batch, doc_id, filename, source_url, total_chunks)
        for batch in batches
    ]
    
    # Replace this task with the chord workflow. The API polling the task_id
    # will ultimately receive the result of finalize_ingestion_task.
    raise self.replace(chord(header, finalize_ingestion_task.s(doc_id, filename)))


def _parse_via_docling(file_bytes: bytes, filename: str) -> str:
    """
    POST file to Docling service and return Markdown.
    Synchronous wrapper around the async HTTP call.
    """
    logger.info(
        "Calling Docling for %s (read timeout=%ss)",
        filename,
        settings.docling_parse_timeout_seconds,
    )

    async def _call():
        timeout = httpx.Timeout(
            connect=30.0,
            read=float(settings.docling_parse_timeout_seconds),
            write=120.0,
            pool=30.0,
        )
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{settings.docling_url}/parse",
                files={"file": (filename, file_bytes)},
            )
            response.raise_for_status()
            return response.json()["markdown"]

    return _run_async(_call())


@celery_app.task(
    bind=True,
    name="ingestion.tasks.process_batch",
    acks_late=True,
    soft_time_limit=1800,
    time_limit=1900,
)
def process_batch_task(
    self,
    raw_chunks_dicts: list[dict],
    doc_id: str,
    filename: str,
    source_url: str | None,
    total_chunks: int,
) -> int:
    """Process a single batch: enrich, embed, and upsert."""
    return _run_async(
        _process_batch_async(raw_chunks_dicts, doc_id, filename, source_url, total_chunks)
    )


async def _process_batch_async(
    raw_chunks_dicts: list[dict],
    doc_id: str,
    filename: str,
    source_url: str | None,
    total_chunks: int,
) -> int:
    """Async implementation of batch processing."""
    raw_chunks = [RawChunk(**d) for d in raw_chunks_dicts]
    
    # 1. Enrich chunks concurrently via Ollama
    semaphore = asyncio.Semaphore(settings.enrich_concurrency)
    
    async with httpx.AsyncClient(timeout=120.0) as http_client:
        async def enrich_one(chunk: RawChunk) -> ChunkPayload:
            async with semaphore:
                enrichment = await enrich_chunk(chunk, http_client)
                return ChunkPayload(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=doc_id,
                    filename=filename,
                    parent_heading_path=chunk.parent_heading_path,
                    raw_text=chunk.body_text,
                    body_text=chunk.body_text,
                    conceptual_summary=enrichment.summary,
                    hypothetical_questions=enrichment.questions,
                    document_type=enrichment.document_type,
                    organizations=enrichment.organizations,
                    people=enrichment.people,
                    enrichment_status=enrichment.status,
                    chunk_index=chunk.chunk_index,
                    total_chunks=total_chunks,
                    page_number=chunk.page_number,
                    source_url=source_url,
                )

        tasks = [enrich_one(c) for c in raw_chunks]
        payloads = await asyncio.gather(*tasks)

    # 2. Embed and Store
    client = AsyncQdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        grpc_port=settings.qdrant_grpc_port,
        prefer_grpc=True,
    )
    dense_embedder = get_dense_embedder()
    sparse_embedder = get_sparse_embedder()
    dense_dim = get_dense_vector_dim(dense_embedder)

    await ensure_collection_exists(client, dense_dim)
    # Upsert the whole batch at once
    await upsert_chunks(client, payloads, dense_embedder, sparse_embedder, batch_size=len(payloads))
    await client.close()

    return len(payloads)


@celery_app.task(
    bind=True,
    name="ingestion.tasks.finalize_ingestion",
    acks_late=True,
)
def finalize_ingestion_task(
    self,
    batch_results: list[int],
    doc_id: str,
    filename: str,
) -> dict[str, Any]:
    """Chord callback: runs when all batch tasks complete."""
    total_chunks = sum(batch_results)
    logger.info("Successfully ingested %d chunks for doc_id=%s", total_chunks, doc_id)
    return {
        "doc_id": doc_id,
        "filename": filename,
        "chunk_count": total_chunks,
        "status": DocumentStatus.COMPLETED.value,
    }
