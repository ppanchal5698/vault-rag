"""
Unit tests for query-type classification and simple factual routing.
"""
from retrieval.query_classifier import (
    expand_simple_factual_query,
    is_entity_query,
    is_simple_factual_query,
)


def test_simple_factual_company_query():
    query = "The offer letter of Parth Panchal is from which company?"
    assert is_simple_factual_query(query) is True
    assert is_entity_query(query) is True


def test_complex_query_not_simple_factual():
    query = (
        "Compare the relocation bonus terms and PTO policy across all offer letters "
        "and explain how they differ for remote vs on-site roles in detail."
    )
    assert is_simple_factual_query(query) is False


def test_expand_simple_factual_query_limits_count():
    query = "The offer letter of Parth Panchal is from which company?"
    subs = expand_simple_factual_query(query)
    assert subs[0] == query
    assert len(subs) <= 3
    assert any("employer" in s.lower() or "letterhead" in s.lower() for s in subs[1:])


def test_who_is_simple_factual():
    assert is_simple_factual_query("Who is the hiring manager?") is True


def test_long_query_not_simple():
    words = " ".join(["word"] * 20)
    assert is_simple_factual_query(f"Which company {words}") is False
