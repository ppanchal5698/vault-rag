"""
Unit tests for post-Docling text normalization.
"""
from ingestion.text_normalize import normalize_parsed_text


def test_html_entity_decoding():
    text = "make commerce smarter &amp; more rewarding"
    assert normalize_parsed_text(text) == "make commerce smarter & more rewarding"


def test_image_comment_removed():
    text = "Hello\n\n<!-- image -->\n\nWorld"
    assert "<!-- image -->" not in normalize_parsed_text(text)
    assert "Hello" in normalize_parsed_text(text)
    assert "World" in normalize_parsed_text(text)


def test_collapses_excessive_newlines():
    text = "Line one\n\n\n\nLine two"
    assert normalize_parsed_text(text) == "Line one\n\nLine two"
