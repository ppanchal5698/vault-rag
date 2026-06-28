"""
Shared Pydantic Data Models
============================
Defines all request/response schemas and internal data structures
used across the ingestion, retrieval, and API layers.
"""
from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ChunkPayload(BaseModel):
    """
    Metadata payload stored alongside each vector in Qdrant.
    Every field is searchable via Qdrant payload filters.
    """
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doc_id: str
    filename: str
    parent_heading_path: str    # e.g. "Section 2 > 2.1 Fiscal Exceptions"
    raw_text: str               # Chunk text (body_text for new ingests; legacy may include [Context:])
    body_text: str = ""         # Clean section text for citations (no context prefix)
    conceptual_summary: str     # LLM-generated one-sentence abstract
    hypothetical_questions: list[str]  # LLM-generated questions this chunk answers
    document_type: str = ""     # e.g. offer_letter, contract, invoice
    organizations: list[str] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    enrichment_status: str = "ok"  # "ok" | "failed"
    chunk_index: int            # Position in document
    total_chunks: int           # Total chunks in document
    page_number: Optional[int] = None
    source_url: Optional[str] = None


class IngestRequest(BaseModel):
    """Request body for document ingestion API."""
    filename: str
    source_url: Optional[str] = None


class IngestResponse(BaseModel):
    """Returned immediately; actual processing is async via Celery."""
    task_id: str
    status: DocumentStatus = DocumentStatus.PENDING
    message: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class QueryRequest(BaseModel):
    """User query request to the retrieval pipeline."""
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=5, ge=1, le=20)
    retrieval_top_k: Optional[int] = Field(default=None, ge=10, le=200)
    filters: Optional[dict[str, Any]] = None


class SourceDocument(BaseModel):
    """A retrieved source chunk with relevance metadata."""
    chunk_id: str
    doc_id: str
    filename: str
    parent_heading_path: str
    raw_text: str
    body_text: str = ""
    rerank_score: float
    page_number: Optional[int] = None

    def citation_text(self) -> str:
        """Prefer clean body_text for display; fall back to raw_text."""
        return self.body_text.strip() or self.raw_text


class QueryResponse(BaseModel):
    """Final structured response from the RAG pipeline."""
    answer: str
    sources: list[SourceDocument]
    sub_queries: list[str]           # Planner-generated decomposed queries
    guard_input_safe: bool
    guard_output_safe: bool
    trace_id: Optional[str] = None   # Langfuse trace ID for observability


class GuardResult(BaseModel):
    """Result from Llama-Guard-3 safety check."""
    is_safe: bool
    violated_categories: list[str] = Field(default_factory=list)
    raw_response: str
