"""Rerank score filtering utilities (no heavy ML dependencies)."""
from __future__ import annotations

from typing import Any

from common.config import get_settings

settings = get_settings()


def apply_score_filters(
    scored_pairs: list[tuple[float, dict[str, Any]]],
    top_n: int,
) -> list[tuple[float, dict[str, Any]]]:
    """Filter by minimum score and stop early on large score gaps."""
    min_score = settings.rerank_min_score
    gap_threshold = settings.rerank_score_gap

    passing = [(s, c) for s, c in scored_pairs if s >= min_score]
    if not passing:
        return []

    selected: list[tuple[float, dict[str, Any]]] = [passing[0]]
    for i in range(1, min(len(passing), top_n)):
        prev_score = passing[i - 1][0]
        curr_score = passing[i][0]
        if prev_score - curr_score > gap_threshold:
            break
        selected.append(passing[i])

    return selected
