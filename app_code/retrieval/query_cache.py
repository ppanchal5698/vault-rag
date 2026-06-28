"""
Semantic Query Cache — Redis-Backed Embedding Similarity Cache
================================================================
Caches complete RAG pipeline results (answer + sources) keyed by
query embedding similarity. On cache hit (cosine sim > threshold),
returns the cached answer in <50ms instead of 6-28 seconds.

Architecture:
  1. Incoming query is embedded with the dense embedder (already loaded)
  2. Query embedding is compared against cached embeddings via brute-force
     cosine similarity (fast for <10K entries, no ANN index needed)
  3. If similarity > threshold: return cached result (cache HIT)
  4. If no match: execute full pipeline, cache the result (cache MISS)

Cache storage (Redis):
  - Hash  `cache:entry:{id}` → query, answer, sources_json, embedding_b64
  - SortedSet `cache:lru` → member=id, score=timestamp (for LRU eviction)
  - String `cache:count` → current entry count

Cache invalidation:
  - TTL-based: each entry expires after cache_ttl_seconds
  - LRU eviction: when cache exceeds max_entries, oldest entries are evicted
  - Manual: FLUSHDB on the cache Redis DB (DB 1) clears everything

Sources:
  - Redis hash commands: https://redis.io/docs/latest/commands/?group=hash
  - Semantic caching concept: GPTCache (https://github.com/zilliztech/GPTCache)
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import time
from typing import Any, Optional

import numpy as np
import redis.asyncio as aioredis

from common.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Redis key prefixes
_ENTRY_PREFIX = "cache:entry:"
_LRU_KEY = "cache:lru"
_COUNT_KEY = "cache:count"


class SemanticQueryCache:
    """
    Async Redis-backed semantic cache for RAG query results.

    Usage:
        cache = SemanticQueryCache()
        await cache.connect()

        # Check cache before pipeline
        hit = await cache.get(query_embedding)
        if hit:
            return hit  # <50ms

        # After pipeline, store result
        await cache.put(query_text, query_embedding, answer, sources_json)
    """

    def __init__(self) -> None:
        self._redis: Optional[aioredis.Redis] = None
        self._enabled = settings.cache_enabled
        self._ttl = settings.cache_ttl_seconds
        self._threshold = settings.cache_similarity_threshold
        self._max_entries = settings.cache_max_entries

    async def connect(self) -> None:
        """Initialise async Redis connection for the cache DB."""
        if not self._enabled:
            logger.info("Semantic query cache disabled")
            return

        self._redis = aioredis.from_url(
            settings.redis_cache_url,
            decode_responses=False,  # We store binary embedding data
            socket_connect_timeout=5,
            socket_keepalive=True,
            retry_on_timeout=True,
        )
        # Verify connectivity
        try:
            await self._redis.ping()
            count = await self._redis.get(_COUNT_KEY)
            logger.info(
                "Semantic query cache connected (entries=%s, threshold=%.2f, ttl=%ds)",
                int(count) if count else 0,
                self._threshold,
                self._ttl,
            )
        except Exception as exc:
            logger.warning("Cache Redis connection failed — caching disabled: %s", exc)
            self._enabled = False
            self._redis = None

    async def close(self) -> None:
        """Close the Redis connection."""
        if self._redis:
            await self._redis.aclose()

    def is_enabled(self) -> bool:
        """Check if the cache is active and connected."""
        return self._enabled and self._redis is not None

    async def get(
        self,
        query_embedding: np.ndarray,
    ) -> Optional[dict[str, Any]]:
        """
        Look up the cache for a semantically similar query.

        Performs brute-force cosine similarity against all cached embeddings.
        This is efficient for <10K entries (typical cache size) and avoids
        the complexity of maintaining a separate ANN index.

        Args:
            query_embedding: Dense embedding of the incoming query (1D float array).

        Returns:
            Cached result dict with 'answer' and 'sources' keys, or None on miss.
        """
        if not self.is_enabled():
            return None

        try:
            # Get all active cache entry IDs from the LRU sorted set
            now = time.time()
            entry_ids = await self._redis.zrangebyscore(
                _LRU_KEY,
                min=now - self._ttl,  # Only entries within TTL
                max="+inf",
            )

            if not entry_ids:
                return None

            # Normalize query embedding for cosine similarity
            query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)

            best_score = -1.0
            best_entry_id = None

            # Batch fetch embeddings via pipeline for minimal round-trips
            pipe = self._redis.pipeline(transaction=False)
            for eid in entry_ids:
                pipe.hget(_ENTRY_PREFIX + eid.decode(), b"embedding")
            embeddings_raw = await pipe.execute()

            for eid, emb_raw in zip(entry_ids, embeddings_raw):
                if emb_raw is None:
                    continue

                cached_emb = np.frombuffer(
                    base64.b64decode(emb_raw), dtype=np.float32
                )
                # Cosine similarity (both vectors should be same dimension)
                if cached_emb.shape != query_norm.shape:
                    continue

                cached_norm = cached_emb / (np.linalg.norm(cached_emb) + 1e-10)
                sim = float(np.dot(query_norm, cached_norm))

                if sim > best_score:
                    best_score = sim
                    best_entry_id = eid

            if best_score >= self._threshold and best_entry_id is not None:
                # Cache HIT — fetch the full entry
                entry_data = await self._redis.hgetall(
                    _ENTRY_PREFIX + best_entry_id.decode()
                )
                if not entry_data:
                    return None

                # Update LRU timestamp (touch)
                await self._redis.zadd(
                    _LRU_KEY,
                    {best_entry_id: time.time()},
                )

                logger.info(
                    "Cache HIT (sim=%.4f, threshold=%.2f, entry=%s)",
                    best_score,
                    self._threshold,
                    best_entry_id.decode()[:8],
                )

                return {
                    "answer": entry_data[b"answer"].decode(),
                    "sources": json.loads(entry_data[b"sources"].decode()),
                    "sub_queries": json.loads(entry_data.get(b"sub_queries", b"[]").decode()),
                    "cached": True,
                    "cache_similarity": best_score,
                }

            logger.debug(
                "Cache MISS (best_sim=%.4f, threshold=%.2f, entries_checked=%d)",
                best_score,
                self._threshold,
                len(entry_ids),
            )
            return None

        except Exception as exc:
            logger.warning("Cache lookup failed (non-fatal): %s", exc)
            return None

    async def put(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        answer: str,
        sources: list[dict[str, Any]],
        sub_queries: list[str],
    ) -> None:
        """
        Store a query-answer pair in the cache.

        Args:
            query_text: Original query string (for debugging/inspection).
            query_embedding: Dense embedding of the query.
            answer: Final synthesized answer.
            sources: List of SourceDocument dicts.
            sub_queries: Planner-generated sub-queries.
        """
        if not self.is_enabled():
            return

        try:
            # Generate deterministic ID from query text
            entry_id = hashlib.sha256(query_text.encode()).hexdigest()[:16]
            entry_key = _ENTRY_PREFIX + entry_id

            # Serialize embedding as base64 for compact storage
            emb_b64 = base64.b64encode(
                query_embedding.astype(np.float32).tobytes()
            ).decode()

            # Store as Redis hash
            await self._redis.hset(
                entry_key,
                mapping={
                    "query": query_text,
                    "answer": answer,
                    "sources": json.dumps(sources, default=str),
                    "sub_queries": json.dumps(sub_queries),
                    "embedding": emb_b64,
                    "timestamp": str(time.time()),
                },
            )
            # Set TTL on the hash
            await self._redis.expire(entry_key, self._ttl)

            # Add to LRU sorted set
            await self._redis.zadd(_LRU_KEY, {entry_id: time.time()})

            # Update count
            await self._redis.incr(_COUNT_KEY)

            # Evict oldest entries if over capacity
            await self._evict_if_needed()

            logger.debug("Cache PUT entry=%s query=%s", entry_id[:8], query_text[:50])

        except Exception as exc:
            logger.warning("Cache store failed (non-fatal): %s", exc)

    async def invalidate_all(self) -> None:
        """Flush all cache entries (e.g., after new document ingestion)."""
        if not self.is_enabled():
            return
        try:
            await self._redis.flushdb()
            logger.info("Cache invalidated — all entries flushed")
        except Exception as exc:
            logger.warning("Cache invalidation failed: %s", exc)

    async def _evict_if_needed(self) -> None:
        """Evict oldest entries when cache exceeds max_entries (LRU policy)."""
        try:
            count_raw = await self._redis.get(_COUNT_KEY)
            count = int(count_raw) if count_raw else 0

            if count <= self._max_entries:
                return

            # Remove oldest 10% of entries
            evict_count = max(1, self._max_entries // 10)
            oldest = await self._redis.zrange(_LRU_KEY, 0, evict_count - 1)

            if oldest:
                pipe = self._redis.pipeline(transaction=False)
                for eid in oldest:
                    pipe.delete(_ENTRY_PREFIX + eid.decode())
                    pipe.zrem(_LRU_KEY, eid)
                pipe.decrby(_COUNT_KEY, len(oldest))
                await pipe.execute()
                logger.info("Cache evicted %d oldest entries", len(oldest))

        except Exception as exc:
            logger.warning("Cache eviction error (non-fatal): %s", exc)

    async def get_stats(self) -> dict[str, Any]:
        """Return cache statistics for monitoring."""
        if not self.is_enabled():
            return {"enabled": False}

        try:
            count_raw = await self._redis.get(_COUNT_KEY)
            lru_count = await self._redis.zcard(_LRU_KEY)
            return {
                "enabled": True,
                "entries": int(count_raw) if count_raw else 0,
                "lru_tracked": lru_count,
                "ttl_seconds": self._ttl,
                "similarity_threshold": self._threshold,
                "max_entries": self._max_entries,
            }
        except Exception as exc:
            return {"enabled": True, "error": str(exc)}
