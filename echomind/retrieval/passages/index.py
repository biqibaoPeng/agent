"""Source-aware cross-encoding over bounded windows from existing passage indexes."""

from __future__ import annotations

from echomind.lexicon import knowledge_requirements
from echomind.retrieval.encoders.reranker import cross_rank, select_sources
from echomind.retrieval.knowledge_base import KnowledgeBase

# The first two chunks can supply the paragraph that a 500-character split broke.
# Late matches use their own text rather than an introduction from another topic.
WINDOW = 2
MAX_SOURCES = 24


def contexts(collection, anchors, sources):
    """Return only verified, contiguous neighbors. Neither titles nor ranks establish parentage."""
    legacy, stored = [], []
    wanted = {}
    for item in anchors:
        key = item["id"]
        parent = sources.get(key)
        index = item.get("chunk")
        if not parent or parent == key or type(index) is not int or not 0 <= index < WINDOW:
            continue
        wanted[parent] = item
        if key == f"{parent}:{index}":
            legacy.extend(f"{parent}:{i}" for i in range(WINDOW))
        else:
            stored.append(parent)
    if not wanted:
        return {}

    batches = []
    if legacy:
        batches.append(collection.get(ids=legacy, include=["documents", "metadatas"]))
    if stored:
        batches.append(
            collection.get(
                where={"$and": [{"source_id": {"$in": stored}}, {"chunk_index": {"$lt": WINDOW}}]},
                limit=len(stored) * WINDOW,
                include=["documents", "metadatas"],
            )
        )

    fragments = {}
    ambiguous = set()
    for batch in batches:
        for key, text, meta in zip(
            batch["ids"], batch["documents"], batch["metadatas"], strict=True
        ):
            meta = meta or {}
            parent = KnowledgeBase._source_id(key, meta)
            hit = wanted.get(parent)
            if hit is None:
                continue
            i = meta.get("chunk_index")
            total = meta.get("total_chunks")
            if (
                type(i) is not int
                or not 0 <= i < WINDOW
                or type(total) is not int
                or total <= i
                or not isinstance(text, str)
                or not 0 < len(text) <= 500
                or meta.get("title", "") != hit["title"]
                or (parent, i) in fragments
            ):
                ambiguous.add(parent)
                continue
            fragments[parent, i] = (key, text, total)

    merged = {}
    for parent, hit in wanted.items():
        first = fragments.get((parent, 0))
        anchor = fragments.get((parent, hit["chunk"]))
        if (
            parent in ambiguous
            or first is None
            or anchor is None
            or anchor[:2] != (hit["id"], hit["content"])
            or first[2] < 2
        ):
            continue
        parts = [fragments.get((parent, i)) for i in range(min(WINDOW, first[2]))]
        if all(part and part[2] == first[2] for part in parts):
            text = "".join(part[1] for part in parts)
            # Limit displacement of a non-Latin anchor by a long prefix.
            if hit["chunk"] and len(first[1].encode("utf8")) > 900:
                continue
            merged[parent] = text
    return merged


class PassageKnowledgeBase(KnowledgeBase):
    """Use one cross-encoder input per selected source and retain original chunk citations."""

    def _rank(self, query, hits, sources, k):
        if self.fusion != "passage" or knowledge_requirements(query):
            return super()._rank(query, hits, sources, k)
        selected = {}
        pool = []
        for hit in hits:
            parent = sources.get(hit["id"], hit["id"])
            if parent not in selected:
                if len(selected) >= min(MAX_SOURCES, max(10, 3 * k)):
                    continue
                selected[parent] = hit
            pool.append(hit)
        if len(selected) < k:
            return super()._rank(query, hits, sources, k)
        expanded = contexts(self._collection, selected.values(), sources)
        inputs = [
            {**hit, "content": expanded[p]} if p in expanded else hit for p, hit in selected.items()
        ]
        logits = dict(zip(selected, self.reranker.score(query, inputs), strict=True))
        # Preserve the source corroboration prior and the per-chunk first-stage score.
        # Extra text is local model input only. Never emit a different body under a chunk ID.
        ranked = cross_rank(
            pool,
            [logits[sources.get(h["id"], h["id"])] for h in pool],
            prior=self.rank_prior(),
            sources=sources,
        )
        return select_sources(query, ranked, sources, k)
