"""Helpers for building rerank document strings (no ML dependencies)."""
from __future__ import annotations

from typing import Any


def chunk_display_text(payload: dict[str, Any]) -> str:
    """Text shown in citations — prefer clean body_text when available."""
    body = payload.get("body_text") or ""
    if body.strip():
        return body
    raw = payload.get("raw_text") or ""
    if raw.startswith("[Context:"):
        parts = raw.split("\n\n", 1)
        return parts[1] if len(parts) > 1 else raw
    return raw


def build_rerank_document(payload: dict[str, Any]) -> str:
    """
    Build rerank input aligned with dense embedding fields in embedder.py:
    filename + heading + summary + text + entities.
    """
    filename = payload.get("filename", "")
    heading = payload.get("parent_heading_path", "")
    summary = payload.get("conceptual_summary", "")
    text = chunk_display_text(payload)
    orgs = payload.get("organizations") or []
    doc_type = payload.get("document_type") or ""

    parts = [p for p in [filename, heading, doc_type, summary] if p]
    if orgs:
        parts.append("Organizations: " + ", ".join(orgs))
    parts.append(text)
    return "\n".join(parts)
