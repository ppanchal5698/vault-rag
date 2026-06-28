"""
Lightweight query-type classification for retrieval routing.

Simple factual / entity queries skip heavy LLM planner decomposition.
"""
from __future__ import annotations

import re

# Patterns indicating a single-fact lookup (company name, person, date, etc.)
_SIMPLE_FACTUAL_PATTERNS = [
    re.compile(r"\bwhich\s+(company|organization|organisation|employer|firm)\b", re.I),
    re.compile(r"\bwho\s+is\b", re.I),
    re.compile(r"\bwhat\s+is\s+the\s+name\s+of\b", re.I),
    re.compile(r"\bfrom\s+which\s+(company|organization|organisation|employer)\b", re.I),
    re.compile(r"\bwhat\s+company\b", re.I),
    re.compile(r"\bemployer\s+name\b", re.I),
]

_ENTITY_KEYWORDS = re.compile(
    r"\b(company|organization|organisation|employer|letterhead|issuer|signed\s+by)\b",
    re.I,
)


def is_simple_factual_query(query: str) -> bool:
    """Return True when the query asks for a single extractable fact."""
    normalized = query.strip()
    if not normalized:
        return False

    word_count = len(normalized.split())
    if word_count > 15:
        return False

    return any(p.search(normalized) for p in _SIMPLE_FACTUAL_PATTERNS)


def is_entity_query(query: str) -> bool:
    """Return True when the query seeks a named entity (company, person, etc.)."""
    normalized = query.strip()
    if is_simple_factual_query(normalized):
        return True
    return bool(_ENTITY_KEYWORDS.search(normalized))


def expand_simple_factual_query(query: str) -> list[str]:
    """
    Build a small set of targeted sub-queries for simple factual lookups.
    Always includes the original query first.
    """
    sub_queries = [query.strip()]

    lower = query.lower()
    if any(kw in lower for kw in ("company", "organization", "organisation", "employer")):
        sub_queries.append("employer company name offer letter letterhead")
        sub_queries.append("organization issuer legal name signature block")
    elif "who is" in lower:
        sub_queries.append("person name role title document")
    else:
        sub_queries.append(f"{query} exact name from document")

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for q in sub_queries:
        key = q.lower()
        if key not in seen:
            seen.add(key)
            unique.append(q)

    return unique[:3]
