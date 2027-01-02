"""Recover split product identifiers even when a generic category already has results."""

from __future__ import annotations

import re
import unicodedata

from echomind.retrieval.catalog.products import ProductKnowledgeBase
from echomind.retrieval.catalog.recall import catalog_query, compact_results, matches, product_key


def mixed_key(query: str):
    if len(query) > 48:
        return None
    text = unicodedata.normalize("NFKC", query).casefold().strip()
    if not re.fullmatch(r"[a-z0-9\u4e00-\u9fff ./_+-]+", text):
        return None
    runs = re.findall(r"[a-z0-9]+(?:[./_+-][a-z0-9]+)*", text)
    if len(runs) != 1:
        return None
    key = product_key(runs[0])
    category = re.sub(r"[a-z0-9./_+-]+", " ", text)
    if not key or not catalog_query(text):
        return None
    # Require a complete descriptor. A shared bigram like 手机 cannot turn
    # a handset into a match for 手机壳.
    words = set(re.findall(r"[\u4e00-\u9fff]{2,}", category))
    return (key, words) if words else None


def exact(item, spec):
    key, words = spec
    title, body = item["title"], item["content"]
    return (matches(key, title) or matches(key, body)) and all(
        word in title or word in body for word in words
    )


class CatalogIdentifiers(ProductKnowledgeBase):
    """Only probe the existing FTS vocabulary for a missing brand/category conjunction."""

    def _recall(self, query, top_k):
        hits, parents = super()._recall(query, top_k)
        spec = mixed_key(query) if self.fusion == "catalog" else None
        if not spec or any(exact(hit, spec) for hit in hits):
            return hits, parents
        recovered, sources = compact_results(self, spec[0], 32)
        extra = [h for h in recovered if exact(h, spec)][:4]
        parents.update({h["id"]: sources[h["id"]] for h in extra})
        return (extra + hits)[: self.rank_depth(top_k)], parents

    def _rank(self, query, hits, sources, k):
        spec = mixed_key(query) if self.fusion == "catalog" else None
        if not spec:
            return super()._rank(query, hits, sources, k)
        # Only protect an unambiguous literal match. Two products from the same
        # brand still need the ordinary model to distinguish their attributes.
        named = [hit["id"] for hit in hits if exact(hit, spec)]
        if len(named) != 1:
            return super()._rank(query, hits, sources, k)
        ranked = super()._rank(query, hits, sources, len(hits))
        ranked.sort(key=lambda hit: hit["id"] != named[0])
        return ranked[:k]
