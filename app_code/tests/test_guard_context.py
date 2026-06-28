"""
Unit tests for output guard context building.
"""
from security.guard import _build_guard_context


def test_build_guard_context_includes_all_chunks():
    texts = [
        "Chunk one " * 100,
        "Chunk two " * 100,
        "Chunk three " * 100,
    ]
    combined = _build_guard_context(texts, max_chars=3000)
    assert "Chunk one" in combined
    assert "Chunk two" in combined
    assert "Chunk three" in combined
    assert len(combined) <= 3000


def test_build_guard_context_empty():
    assert _build_guard_context([]) == ""
