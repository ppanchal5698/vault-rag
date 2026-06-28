"""
Unit tests for enricher metadata parsing.
"""
from ingestion.enricher import _parse_metadata_response


def test_parse_metadata_response_full():
    raw = """{
  "questions": ["Who is the employer?", "What company issued this?", "Which organization?"],
  "summary": "Offer letter from Treetech Solution LLC.",
  "document_type": "offer_letter",
  "organizations": ["Treetech Solution LLC"],
  "people": ["Parth Panchal"]
}"""
    result = _parse_metadata_response(raw)
    assert result.status == "ok"
    assert result.document_type == "offer_letter"
    assert "Treetech Solution LLC" in result.organizations
    assert "Parth Panchal" in result.people
    assert len(result.questions) == 3


def test_parse_metadata_response_fallback_on_invalid_json():
    result = _parse_metadata_response("not json")
    assert result.status == "failed"
    assert result.questions == []


def test_parse_metadata_response_empty_string():
    result = _parse_metadata_response("")
    assert result.status == "failed"
    assert result.questions == []
    assert result.summary == ""
