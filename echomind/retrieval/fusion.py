"""Query-wise fusion of ranked, higher-is-better retrieval scores.

Margin weighting follows QuDAR-confidence (ACL 2026, section 4.4). EchoMind
compares its two existing channels in one pass, without expanding the query
with a second language model. A score is for sorting, not a probability.
"""

import math
from collections.abc import Mapping, Sequence

Scores = Mapping[str, float]


def normalized(scores: Scores) -> dict[str, float]:
    """Min-max normalize. A singleton or a constant list cannot establish a gap."""
    if not scores:
        return {}
    low = min(scores.values())
    span = max(scores.values()) - low
    return {key: (value - low) / (span + 1e-12) for key, value in scores.items()}


def margin_weights(channels: Sequence[Scores], tau: float = 2.0) -> list[float]:
    """Use the gap between the first two results of each sorted, normalized list."""
    if not channels or not math.isfinite(tau) or tau <= 0:
        raise ValueError("need channels and a finite positive temperature")
    margins = []
    for channel in channels:
        values = iter(channel.values())
        margins.append(max(0.0, next(values, 0.0) - next(values, 0.0)))
    best = max(margins)
    weights = [math.exp((gap - best) / tau) for gap in margins]
    total = sum(weights)
    return [w / total for w in weights]


def combine(channels: Sequence[Scores], weights: Sequence[float]) -> dict[str, float]:
    combined = {}
    for channel, weight in zip(channels, weights, strict=True):
        for key, score in channel.items():
            combined[key] = combined.get(key, 0.0) + weight * score
    return combined


def rrf(lexical: Scores, dense: Scores) -> dict[str, float]:
    """Use a document ID tie break before turning equal scores into distinct ranks."""

    def reciprocal(channel):
        ordered = sorted(channel, key=lambda k: (-channel[k], k))
        return {key: 1.0 / (10 + rank) for rank, key in enumerate(ordered, 1)}

    return combine([reciprocal(lexical), reciprocal(dense)], [0.65, 0.35])


def confidence(
    lexical: Scores, dense: Scores, *, adaptive: bool = True, lexical_prior: float = 0.65
) -> dict[str, float]:
    """Use a corpus-level lexical prior, then adjust it using both per-query margins."""
    if not 0 < lexical_prior < 1:
        raise ValueError("lexical prior must be between 0 and 1")
    channels = [normalized(lexical), normalized(dense)]
    weights = margin_weights(channels) if adaptive else [0.5, 0.5]
    # A flat list has no margin but is still evidence of a hit. Otherwise the
    # only matching title/body would score the same as a document absent from it.
    for channel in channels:
        if channel and not any(channel.values()):
            channel.update(dict.fromkeys(channel, 1.0))
    weighted = [weights[0] * lexical_prior, weights[1] * (1 - lexical_prior)]
    total = sum(weighted)
    return combine(channels, [w / total for w in weighted])
