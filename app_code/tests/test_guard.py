"""
Unit tests for the security guard module.
Tests the response parsing logic without calling Ollama.
"""
import pytest
from security.guard import _parse_guard_response
from common.models import GuardResult


def test_parse_safe_response():
    result = _parse_guard_response("safe")
    assert result.is_safe is True
    assert result.violated_categories == []


def test_parse_unsafe_response_with_categories():
    result = _parse_guard_response("unsafe\nS7, S14")
    assert result.is_safe is False
    assert "S7" in result.violated_categories
    assert "S14" in result.violated_categories


def test_parse_unsafe_response_no_categories():
    result = _parse_guard_response("unsafe")
    assert result.is_safe is False


def test_parse_unexpected_format():
    result = _parse_guard_response("I am not sure about this")
    assert result.is_safe is False
    assert "PARSE_ERROR" in result.violated_categories
