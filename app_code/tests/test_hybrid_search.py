"""
Integration tests for hybrid search.
These tests require a running Qdrant instance and are skipped in CI
without the QDRANT_AVAILABLE environment variable set.
"""
import os
import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("QDRANT_AVAILABLE") != "1",
    reason="Requires running Qdrant — set QDRANT_AVAILABLE=1"
)


@pytest.mark.asyncio
async def test_ensure_collection_creates_collection():
    from qdrant_client import AsyncQdrantClient
    from ingestion.embedder import (
        ensure_collection_exists,
        get_dense_embedder,
        get_dense_vector_dim,
    )
    from common.config import get_settings

    settings = get_settings()
    client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    dense_embedder = get_dense_embedder()
    dense_dim = get_dense_vector_dim(dense_embedder)
    await ensure_collection_exists(client, dense_dim)

    collections = await client.get_collections()
    names = {c.name for c in collections.collections}
    assert settings.qdrant_collection_name in names
    await client.close()
