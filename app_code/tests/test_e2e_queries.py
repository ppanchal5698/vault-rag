"""
Regression tests for factual entity query expectations.

Uses the Parth Panchal offer letter benchmark from the improvement plan.
These are unit-level assertions on pipeline components (no live Qdrant/Ollama).
"""
from common.models import SourceDocument
from retrieval.query_classifier import expand_simple_factual_query, is_simple_factual_query
from retrieval.score_utils import apply_score_filters

OFFER_LETTER_QUERY = "The offer letter of Parth Panchal is from which company?"
EXPECTED_ENTITY = "Treetech"


def test_offer_letter_query_routed_as_simple_factual():
    assert is_simple_factual_query(OFFER_LETTER_QUERY) is True
    sub_queries = expand_simple_factual_query(OFFER_LETTER_QUERY)
    assert len(sub_queries) <= 3


def test_offer_letter_noise_chunk_filtered_by_rerank_floor():
    """Source 4 from benchmark (score -11.36) must not pass rerank filter."""
    scored_pairs = [
        (2.863593816757202, {"payload": {"chunk_id": "1"}}),
        (1.6141417026519775, {"payload": {"chunk_id": "2"}}),
        (0.7389497756958008, {"payload": {"chunk_id": "3"}}),
        (-11.359033584594727, {"payload": {"chunk_id": "4"}}),
    ]
    filtered = apply_score_filters(scored_pairs, top_n=5)
    assert len(filtered) == 3
    assert all(score > 0 for score, _ in filtered)


def test_source_document_citation_text_prefers_body():
    src = SourceDocument(
        chunk_id="abc",
        doc_id="doc",
        filename="Offer letter TT.pdf",
        parent_heading_path="Hello Parth Panchal",
        raw_text="[Context: Hello Parth Panchal]\n\nWe are thrilled at joining Treetech Solution LLC.",
        body_text="We are thrilled at joining Treetech Solution LLC.",
        rerank_score=2.8,
    )
    assert EXPECTED_ENTITY.lower() in src.citation_text().lower()
    assert "[Context:" not in src.citation_text()
