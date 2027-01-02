"""Latency-aware route selection. The caller supplies candidates in rising cost order."""

import math
from collections.abc import Sequence

from echomind.lexicon import concepts, knowledge_requirements, lexical_terms, query_terms

# The full route has a reference score of 1.0. These are compatibility scores,
# not calibrated likelihoods. See docs/RAG_ROUTING.md for the calibration sweep.
DIRECT_MARGIN = 0.35


def cheapest_within(scores: Sequence[float], margin: float) -> int:
    """RAGRouter §4.3. Return the first candidate close enough to the best score."""
    if not scores or not math.isfinite(margin) or margin < 0:
        raise ValueError("Require scores and a finite nonnegative margin")
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Nonfinite route score")
    threshold = max(scores) - margin
    return next(i for i, score in enumerate(scores) if score >= threshold)


def original_support(query: str, hits: Sequence[dict]) -> float:
    """Estimate whether an unexpanded query already identifies a useful passage.

    Expects filtered results ordered by confidence fusion, before any LLM rerank.
    A heading or a known domain concept can anchor a short query. Otherwise require
    two overlapping terms. Every requested operation must occur in the same passage.
    """
    if not hits:
        return 0.0
    first = hits[0]
    title, body = first.get("title"), first.get("content")
    if not isinstance(title, str) or not isinstance(body, str) or not body.strip():
        return 0.0
    text = title + " " + body
    terms = query_terms(query)
    matches = terms & lexical_terms(text)
    if not matches:
        return 0.0
    if len(matches) < 2 and not (terms & lexical_terms(title) or concepts(query) & concepts(text)):
        return 0.0
    if not all(any(t in text for t in group) for group in knowledge_requirements(query)):
        return 0.0
    best = first.get("score")
    second = hits[1].get("score") if len(hits) > 1 else 0
    if not all(type(s) in (int, float) and 0 <= s <= 1.15 for s in (best, second)):
        return 0.0
    # An isolated but weak hit, or two near-tied hits, is insufficient.
    if best <= 0 or second >= 0.8 * best:
        return 0.0
    gap = 1.0 - second / best
    return min(best, 1.0) * (1.0 + gap) / 2


def prefer_original(query: str, hits: Sequence[dict]) -> bool:
    return cheapest_within((original_support(query, hits), 1.0), DIRECT_MARGIN) == 0
