"""
Unit tests for the semantic chunker.
Tests verify structural chunking, heading path inheritance,
and chunk size limits without any external service dependencies.
"""
import pytest
from ingestion.chunker import (
    chunk_markdown,
    count_tokens,
    _build_heading_path,
    _extract_heading_level,
)


def test_extract_heading_level():
    assert _extract_heading_level("# Title") == 1
    assert _extract_heading_level("## Section") == 2
    assert _extract_heading_level("### Sub") == 3
    assert _extract_heading_level("Normal text") is None
    assert _extract_heading_level("######  Deep") == 6


def test_build_heading_path():
    assert _build_heading_path([]) == "Document Root"
    assert _build_heading_path(["A"]) == "A"
    assert _build_heading_path(["A", "B", "C"]) == "A > B > C"


def test_chunk_markdown_basic():
    md = """# Introduction
This is the introduction text.

## Section 1
Content of section one.

## Section 2
Content of section two.
"""
    chunks = chunk_markdown(md, chunk_size=100, chunk_overlap=10, min_merge_tokens=0)
    assert len(chunks) >= 2
    # Each chunk must contain its context path
    for chunk in chunks:
        assert "[Context:" in chunk.text


def test_chunk_inherits_parent_path():
    md = """# Chapter 1
## Section 1.1
Some text here.
"""
    chunks = chunk_markdown(md, chunk_size=100, chunk_overlap=10)
    assert any("Chapter 1" in c.parent_heading_path for c in chunks)


def test_large_section_split():
    # Create a section that exceeds chunk_size (multiple paragraphs)
    big_para = "word " * 300
    md = f"# Big Section\n\n{big_para}\n\n{big_para}"
    chunks = chunk_markdown(md, chunk_size=200, chunk_overlap=20)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert "Big Section" in chunk.parent_heading_path


def test_empty_document():
    chunks = chunk_markdown("", chunk_size=100, chunk_overlap=10)
    assert chunks == []


def test_chunk_indices_sequential():
    md = """# A
Text.
# B
More text.
"""
    chunks = chunk_markdown(md, chunk_size=100, chunk_overlap=10)
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks)))


def test_page_markers_assign_page_number():
    md = """<!-- page:1 -->
# Introduction
Page one content.

<!-- page:2 -->
## Details
Page two content.
"""
    chunks = chunk_markdown(md, chunk_size=200, chunk_overlap=10)
    pages = [c.page_number for c in chunks if c.page_number is not None]
    assert 1 in pages
    assert any(c.body_text and "Page one" in c.body_text for c in chunks)


def test_body_text_has_no_context_prefix():
    md = """# Section
Some content here.
"""
    chunks = chunk_markdown(md, chunk_size=100, chunk_overlap=10)
    for chunk in chunks:
        assert "[Context:" not in chunk.body_text
        assert "[Context:" in chunk.text


def test_count_tokens_uses_tiktoken():
    assert count_tokens("") == 0
    assert count_tokens("hello world") >= 2


def test_merge_tiny_chunks():
    md = """# A
Short.

# B
Also short but standalone section with enough tokens to remain separate after merge policy.
"""
    chunks = chunk_markdown(md, chunk_size=500, chunk_overlap=10, min_merge_tokens=50)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.body_text.strip()
