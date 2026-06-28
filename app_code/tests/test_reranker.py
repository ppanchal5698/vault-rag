"""
Unit tests for rerank score filtering and document text building.
"""
from retrieval.rerank_text import build_rerank_document, chunk_display_text
from retrieval.score_utils import apply_score_filters


def test_chunk_display_text_prefers_body_text():
    payload = {
        "body_text": "Clean offer letter body.",
        "raw_text": "[Context: Root]\n\nLegacy text.",
    }
    assert chunk_display_text(payload) == "Clean offer letter body."


def test_chunk_display_text_strips_context_prefix_from_legacy():
    payload = {
        "body_text": "",
        "raw_text": "[Context: Hello Parth]\n\nOffer details here.",
    }
    assert chunk_display_text(payload) == "Offer details here."


def test_build_rerank_document_includes_metadata():
    payload = {
        "filename": "Offer letter TT.pdf",
        "parent_heading_path": "Hello Parth",
        "conceptual_summary": "Employment offer from Treetech.",
        "body_text": "We are thrilled at the prospect of you joining Treetech Solution LLC.",
        "raw_text": "We are thrilled at the prospect of you joining Treetech Solution LLC.",
        "document_type": "offer_letter",
        "organizations": ["Treetech Solution LLC"],
    }
    doc = build_rerank_document(payload)
    assert "Offer letter TT.pdf" in doc
    assert "Treetech Solution LLC" in doc
    assert "offer_letter" in doc


def test_apply_score_filters_drops_below_min():
    pairs = [
        (2.8, {"payload": {}}),
        (1.6, {"payload": {}}),
        (-11.3, {"payload": {}}),
    ]
    filtered = apply_score_filters(pairs, top_n=5)
    scores = [s for s, _ in filtered]
    assert -11.3 not in scores
    assert len(filtered) == 2


def test_apply_score_filters_stops_on_score_gap():
    pairs = [
        (5.0, {"payload": {}}),
        (4.5, {"payload": {}}),
        (0.5, {"payload": {}}),
        (0.4, {"payload": {}}),
    ]
    filtered = apply_score_filters(pairs, top_n=5)
    assert len(filtered) == 2
    assert filtered[-1][0] == 4.5
