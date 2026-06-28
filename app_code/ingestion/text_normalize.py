"""
Post-Docling text normalization for ingestion.
"""
from __future__ import annotations

import html
import re

_IMAGE_COMMENT_RE = re.compile(r"<!--\s*image\s*-->", re.I)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def normalize_parsed_text(text: str) -> str:
    """
    Clean Docling-exported markdown before chunking.

    - Decode HTML entities (&amp; -> &)
    - Remove image placeholder comments
    - Collapse excessive whitespace
    """
    if not text:
        return text

    cleaned = html.unescape(text)
    cleaned = _IMAGE_COMMENT_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()
