"""
Vector Embedder & Qdrant Upserter
===================================
Handles:
  1. Dense embeddings via FastEmbed (BGE-M3 or configured model)
  2. Sparse BM25 embeddings via Qdrant's native sparse tokenizer
  3. Collection initialisation with both dense + sparse vector configs
  4. Batch upsert to Qdrant

Sources:
  - FastEmbed: https://github.com/qdrant/fastembed
  - Qdrant hybrid search: https://qdrant.tech/documentation/search/hybrid-queries/
  - BGE-M3: https://huggingface.co/BAAI/bge-m3
"""
from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from typing import Iterable

from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)

from common.config import get_settings
from common.models import ChunkPayload

logger = logging.getLogger(__name__)
settings = get_settings()

SPARSE_MODEL_NAME = "Qdrant/bm25"


def _onnx_providers() -> list[str]:
    """Prefer GPU ONNX runtime when enabled; fall back to CPU."""
    if settings.fastembed_use_gpu:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


@lru_cache(maxsize=1)
def get_dense_embedder() -> TextEmbedding:
    """
    Cached FastEmbed dense model — loaded once per worker process.
    Uses passage_embed / query_embed at call sites for correct task prefixes.
    """
    providers = _onnx_providers()
    logger.info(
        "Loading dense embedder %s (providers=%s)",
        settings.dense_embed_model,
        providers,
    )
    return TextEmbedding(
        model_name=settings.dense_embed_model,
        cache_dir=None,
        providers=providers,
    )


@lru_cache(maxsize=1)
def get_sparse_embedder() -> SparseTextEmbedding:
    """Cached BM25 sparse embedder — loaded once per worker process."""
    logger.info("Loading sparse embedder %s", SPARSE_MODEL_NAME)
    return SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)


def get_dense_vector_dim(embedder: TextEmbedding | None = None) -> int:
    """Return the dense embedding dimension for the loaded model."""
    embedder = embedder or get_dense_embedder()
    return len(next(embedder.passage_embed(["."])))


def embed_passages(embedder: TextEmbedding, texts: Iterable[str]) -> list:
    """Embed document passages with the model's passage/document convention."""
    return list(embedder.passage_embed(texts))


def embed_queries(embedder: TextEmbedding, texts: Iterable[str]) -> list:
    """Embed search queries with the model's query convention."""
    return list(embedder.query_embed(texts))


async def ensure_collection_exists(client: AsyncQdrantClient, dense_dim: int) -> None:
    """
    Create the Qdrant collection with both dense and sparse vector configs.
    Idempotent — safe to call on every startup.
    """
    collection_name = settings.qdrant_collection_name
    collections = await client.get_collections()
    existing_names = {c.name for c in collections.collections}

    if collection_name in existing_names:
        info = await client.get_collection(collection_name)
        existing_dim = info.config.params.vectors["dense"].size
        if existing_dim != dense_dim:
            raise RuntimeError(
                f"Qdrant collection '{collection_name}' expects dense dim {existing_dim}, "
                f"but DENSE_EMBED_MODEL={settings.dense_embed_model!r} produces {dense_dim}. "
                "Change DENSE_EMBED_MODEL to match the collection, or delete and recreate "
                f"the collection (e.g. via Qdrant dashboard)."
            )
        logger.info("Collection %s already exists (dense dim=%d)", collection_name, dense_dim)
        return

    logger.info("Creating collection %s (dense dim=%d) with scalar quantization", collection_name, dense_dim)
    await client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(
                size=dense_dim,
                distance=Distance.COSINE,
                on_disk=True,
                # Scalar quantization: compress float32 → int8 (4× memory reduction).
                # Quantized vectors stay in RAM for fast distance computation.
                # Original full-precision vectors stay on disk for rescoring.
                # Ref: https://qdrant.tech/documentation/guides/quantization/
                quantization_config=models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        # Quantile 0.99: clips extreme 1% of values for better int8 usage
                        quantile=0.99,
                        # Keep quantized vectors in RAM (fast), originals on disk (fallback)
                        always_ram=True,
                    ),
                ),
            ),
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                modifier=models.Modifier.IDF,
                index=SparseIndexParams(on_disk=True),
            ),
        },
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=20000,
            memmap_threshold=50000,
        ),
        hnsw_config=models.HnswConfigDiff(
            m=16,
            ef_construct=128,  # Higher = better index quality (was 100)
            full_scan_threshold=10000,
        ),
    )

    for field_name in ["doc_id", "filename", "chunk_index", "document_type"]:
        await client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    await client.create_payload_index(
        collection_name=collection_name,
        field_name="page_number",
        field_schema=models.PayloadSchemaType.INTEGER,
    )

    logger.info("Collection %s created with dense (quantized Int8) + sparse vectors", collection_name)


def _embed_body(payload: ChunkPayload) -> str:
    """Clean body text with optional legacy [Context:] stripping."""
    body = payload.body_text.strip() if payload.body_text else payload.raw_text
    if body.startswith("[Context:"):
        parts = body.split("\n\n", 1)
        return parts[1] if len(parts) > 1 else body
    return body


def _dense_embed_text(payload: ChunkPayload) -> str:
    """Dense vector input — heading + summary + context prefix + body."""
    body = _embed_body(payload)
    return (
        f"{payload.parent_heading_path}\n"
        f"{payload.conceptual_summary}\n"
        f"[Context: {payload.parent_heading_path}]\n\n{body}"
    )


def _sparse_embed_text(payload: ChunkPayload) -> str:
    """Sparse BM25 input — questions, entities, and body text."""
    org_text = " ".join(payload.organizations)
    people_text = " ".join(payload.people)
    doc_type = payload.document_type or ""
    questions = " ".join(payload.hypothetical_questions)
    body = _embed_body(payload)
    return f"{questions} {doc_type} {org_text} {people_text} {body}".strip()


async def upsert_chunks(
    client: AsyncQdrantClient,
    payloads: list[ChunkPayload],
    dense_embedder: TextEmbedding,
    sparse_embedder: SparseTextEmbedding,
    batch_size: int = 64,
) -> None:
    """Embed and upsert chunks into Qdrant in batches."""
    collection_name = settings.qdrant_collection_name

    for i in range(0, len(payloads), batch_size):
        batch = payloads[i : i + batch_size]

        dense_texts = [_dense_embed_text(p) for p in batch]
        sparse_texts = [_sparse_embed_text(p) for p in batch]

        dense_vectors = embed_passages(dense_embedder, dense_texts)
        sparse_vectors = list(sparse_embedder.embed(sparse_texts))

        points = []
        for payload, d_vec, s_vec in zip(batch, dense_vectors, sparse_vectors):
            point = PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, payload.chunk_id)),
                vector={
                    "dense": d_vec.tolist(),
                    "sparse": models.SparseVector(
                        indices=s_vec.indices.tolist(),
                        values=s_vec.values.tolist(),
                    ),
                },
                payload=payload.model_dump(),
            )
            points.append(point)

        await client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True,
        )
        logger.info("Upserted batch %d-%d / %d", i, i + len(batch), len(payloads))
