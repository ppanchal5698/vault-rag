"""
Central Configuration Module
=============================
All settings are loaded from environment variables via pydantic-settings.
Ref: https://docs.pydantic.dev/latest/concepts/pydantic_settings/

Never hardcode secrets — always source from .env or container environment.
"""
from functools import lru_cache
from typing import Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Centralised settings object. All values sourced from environment/.env.
    Using pydantic-settings provides automatic type coercion and validation.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Qdrant ---
    qdrant_host: str = "qdrant"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_collection_name: str = "rag_documents"

    # --- Ollama (host machine GPU inference) ---
    # Ref: https://ollama.com/blog/ollama-is-now-available-as-an-official-docker-image
    # Note: Ollama runs on the HOST, not inside Docker.
    # host.docker.internal resolves to the Docker host on Linux with --add-host
    ollama_base_url: str = "http://host.docker.internal:11434"

    # --- Models ---
    llm_planner_model: str = "deepseek-r1:32b"
    llm_synthesis_model: str = "deepseek-r1:32b"
    llm_metadata_model: str = "qwen3:8b-q4_k_m"
    llm_guard_model: str = "llama-guard3:8b"
    llm_judge_model: str = "qwen2.5:14b"

    # --- Dense embedding (FastEmbed — GPU-accelerated in container) ---
    # BGE large v1.5: 1024-dim (BGE-M3 not yet in FastEmbed; this is closest supported upgrade)
    dense_embed_model: str = "BAAI/bge-large-en-v1.5"
    fastembed_use_gpu: bool = True

    # --- Docling ---
    docling_url: str = "http://docling:5001"
    docling_parse_timeout_seconds: int = 1800  # 30 min; large PDFs can exceed 300s
    docling_device: str = "cuda"  # cuda | cpu

    # --- Redis / Celery ---
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str = ""

    # --- Langfuse Observability ---
    langfuse_host: str = "http://langfuse:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # --- API Security ---
    api_secret_key: str = "change_me_in_production"
    api_algorithm: str = "HS256"
    api_access_token_expire_minutes: int = 60

    # --- RAG Retrieval Parameters ---
    ingestion_chunk_size: int = 512
    ingestion_chunk_overlap: int = 64
    ingestion_min_merge_tokens: int = 32
    enrich_concurrency: int = 10
    retrieval_top_k_candidates: int = 100   # Qdrant hybrid search candidates
    rerank_top_n: int = 5                    # ColBERT reranker output count
    rerank_min_score: float = -2.0           # Drop chunks below this MS MARCO logit
    rerank_score_gap: float = 3.0            # Stop early if score drops sharply vs next rank

    # --- Semantic Query Cache (Redis-backed) ---
    # Caches full pipeline results keyed by query embedding similarity.
    # Cache hits skip the entire LLM pipeline and return in <50ms.
    cache_enabled: bool = True               # Enable/disable semantic cache
    cache_ttl_seconds: int = 3600            # Cache entry time-to-live (1 hour)
    cache_similarity_threshold: float = 0.95 # Cosine similarity for cache match (0.95 = near-exact)
    cache_max_entries: int = 10000           # Max cached query-answer pairs
    cache_redis_db: int = 1                  # Separate Redis DB for cache (Celery uses DB 0)

    # --- Performance ---
    max_concurrent_queries: int = 50

    # --- Postgres (Langfuse) ---
    postgres_user: str = "rag_user"
    postgres_password: str = ""
    postgres_db: str = "langfuse"

    @field_validator("api_secret_key")
    @classmethod
    def validate_secret_key(cls, v: str) -> str:
        if v == "change_me_in_production" or len(v) < 32:
            import warnings
            warnings.warn(
                "API_SECRET_KEY is insecure. Set a random 32+ char string in .env",
                UserWarning,
                stacklevel=2,
            )
        return v

    @property
    def redis_url(self) -> str:
        if self.redis_password:
            return f"redis://:{self.redis_password}@{self.redis_host}:{self.redis_port}/{self.redis_db}"
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    @property
    def qdrant_url(self) -> str:
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def redis_cache_url(self) -> str:
        """Redis URL for the semantic query cache (separate DB from Celery)."""
        if self.redis_password:
            return f"redis://:{self.redis_password}@{self.redis_host}:{self.redis_port}/{self.cache_redis_db}"
        return f"redis://{self.redis_host}:{self.redis_port}/{self.cache_redis_db}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached singleton Settings instance.
    lru_cache ensures the .env file is read only once.
    """
    return Settings()
