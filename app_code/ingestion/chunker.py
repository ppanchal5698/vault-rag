"""
Semantic Chunker — Structural Document Chunking
=================================================
Splits Docling-output Markdown by AST structural boundaries (headings),
NOT by arbitrary token counts. Each chunk inherits its parent heading path
to prevent context isolation during retrieval.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import tiktoken

from common.config import get_settings

settings = get_settings()

_PAGE_MARKER_RE = re.compile(r"<!--\s*page:(\d+)\s*-->", re.I)


@dataclass
class RawChunk:
    """A single semantic chunk before LLM enrichment."""
    body_text: str
    parent_heading_path: str
    chunk_index: int
    page_number: Optional[int] = None

    @property
    def text(self) -> str:
        """Embed-oriented text with context prefix (used by enricher input)."""
        return f"[Context: {self.parent_heading_path}]\n\n{self.body_text}"


@lru_cache(maxsize=1)
def _token_encoder() -> tiktoken.Encoding:
    """Shared tokenizer for chunk sizing (cl100k_base approximates BGE/nomic tokenization)."""
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Return token count for chunk size decisions."""
    if not text.strip():
        return 0
    return len(_token_encoder().encode(text))


def _extract_heading_level(line: str) -> Optional[int]:
    """Return heading depth (1-6) if line is a Markdown heading, else None."""
    match = re.match(r"^(#{1,6})\s+", line)
    if match:
        return len(match.group(1))
    return None


def _build_heading_path(heading_stack: list[str]) -> str:
    """Join heading stack into a human-readable context path."""
    return " > ".join(heading_stack) if heading_stack else "Document Root"


def _parse_page_marker(line: str) -> Optional[int]:
    match = _PAGE_MARKER_RE.match(line.strip())
    if match:
        return int(match.group(1))
    return None


def _merge_tiny_chunks(chunks: list[RawChunk], min_tokens: int) -> list[RawChunk]:
    """Merge chunks below min_tokens into the preceding chunk."""
    if not chunks or min_tokens <= 0:
        return chunks

    merged: list[RawChunk] = []
    for chunk in chunks:
        if merged and count_tokens(chunk.body_text) < min_tokens:
            prev = merged[-1]
            merged[-1] = RawChunk(
                body_text=f"{prev.body_text}\n\n{chunk.body_text}".strip(),
                parent_heading_path=prev.parent_heading_path,
                chunk_index=prev.chunk_index,
                page_number=prev.page_number if prev.page_number is not None else chunk.page_number,
            )
        else:
            merged.append(chunk)

    return [
        RawChunk(
            body_text=c.body_text,
            parent_heading_path=c.parent_heading_path,
            chunk_index=i,
            page_number=c.page_number,
        )
        for i, c in enumerate(merged)
    ]


def chunk_markdown(
    markdown_text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    min_merge_tokens: int | None = None,
) -> list[RawChunk]:
    """
    Split a Docling-generated Markdown document into semantic chunks.

    Algorithm:
    1. Split document by Markdown headings (structural boundaries from AST).
    2. Track heading hierarchy to build parent context paths.
    3. Track <!-- page:N --> markers for page_number assignment.
    4. If a section body exceeds chunk_size tokens, further split by paragraphs.
    5. Merge trailing tiny chunks into neighbors.
    """
    if chunk_size is None:
        chunk_size = settings.ingestion_chunk_size
    if chunk_overlap is None:
        chunk_overlap = settings.ingestion_chunk_overlap
    if min_merge_tokens is None:
        min_merge_tokens = settings.ingestion_min_merge_tokens

    lines = markdown_text.split("\n")
    chunks: list[RawChunk] = []
    heading_stack: list[str] = []
    heading_level_stack: list[int] = []
    current_section_lines: list[str] = []
    current_page: Optional[int] = None
    section_page: Optional[int] = None
    chunk_index = 0

    def _append_chunk(body: str, path: str, page: Optional[int]) -> None:
        nonlocal chunk_index
        body = body.strip()
        if not body:
            return
        chunks.append(
            RawChunk(
                body_text=body,
                parent_heading_path=path,
                chunk_index=chunk_index,
                page_number=page,
            )
        )
        chunk_index += 1

    def flush_section() -> None:
        section_text = "\n".join(current_section_lines).strip()
        if not section_text:
            return

        path = _build_heading_path(heading_stack)
        page = section_page if section_page is not None else current_page

        section_tokens = count_tokens(section_text)
        if section_tokens <= chunk_size:
            _append_chunk(section_text, path, page)
        else:
            paragraphs = re.split(r"\n\n+", section_text)
            current_window: list[str] = []
            current_tokens = 0

            for para in paragraphs:
                para_tokens = count_tokens(para)
                if current_tokens + para_tokens > chunk_size and current_window:
                    _append_chunk("\n\n".join(current_window), path, page)

                    overlap_tokens = 0
                    overlap_window: list[str] = []
                    for p in reversed(current_window):
                        p_tok = count_tokens(p)
                        if overlap_tokens + p_tok <= chunk_overlap:
                            overlap_window.insert(0, p)
                            overlap_tokens += p_tok
                        else:
                            break
                    current_window = overlap_window
                    current_tokens = overlap_tokens

                current_window.append(para)
                current_tokens += para_tokens

            if current_window:
                _append_chunk("\n\n".join(current_window), path, page)

    for line in lines:
        page_no = _parse_page_marker(line)
        if page_no is not None:
            current_page = page_no
            if not current_section_lines and not heading_stack:
                section_page = page_no
            continue

        level = _extract_heading_level(line)
        if level is not None:
            flush_section()
            current_section_lines = []
            section_page = current_page

            while heading_level_stack and heading_level_stack[-1] >= level:
                heading_stack.pop()
                heading_level_stack.pop()

            heading_text = line.lstrip("#").strip()
            heading_stack.append(heading_text)
            heading_level_stack.append(level)
        else:
            current_section_lines.append(line)

    flush_section()
    return _merge_tiny_chunks(chunks, min_merge_tokens)
