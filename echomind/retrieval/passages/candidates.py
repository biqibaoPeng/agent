"""Query-side retrieval for large English Q&A collections on the V2 E5 layout."""

from __future__ import annotations

import re
import threading

import numpy as np

from echomind.lexicon import content_terms, knowledge_requirements, query_terms
from echomind.retrieval.encoders.e5 import INSTRUCTION
from echomind.retrieval.encoders.reranker import cross_rank
from echomind.retrieval.passages.layout import WindowKnowledgeBase
from echomind.retrieval.passages.ranking import SLATE

ANSWER_INSTRUCTION = (
    "Given the title of a question, retrieve forum answers that directly respond "
    "to the specific problem and circumstances described by the user"
)
MIN_DOCUMENTS = 512
SAMPLE = 1024


def question_like(query: str) -> bool:
    # No relaxation for policies, short literal lookups, product codes or non-English text.
    return (
        8 <= len(query) <= 1500
        and not re.search(r"[\u3400-\u9fff]|https?://|\b[a-zA-Z]*\d{6,}\b", query)
        and len(re.findall(r"\b[a-zA-Z]{2,}\b", query)) >= 3
        and len(content_terms(query_terms(query))) >= 2
        and not knowledge_requirements(query)
    )


def query_vector(encoder, text, center):
    inputs = [f"Instruct: {p}\nQuery: {text.strip()}" for p in (INSTRUCTION, ANSWER_INSTRUCTION)]
    ordinary, specific = encoder(inputs)
    vector = (ordinary + specific) * 0.5 - 0.2 * center
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("Invalid question embedding")
    return vector / norm


def answer_scores(pool, documents, tokens):
    """Preserve cosine margins. Only rescue near neighbours behind an anchored result."""
    if not pool.documents or not pool.dense:
        return []
    best = max(pool.dense.values())
    floor = min(pool.dense.values()) - 0.01
    bm25 = max(pool.lexical.values(), default=1.0) or 1.0
    # Chroma cosine distance is 1 - cosine. The baseline stores negative distances.
    if len(tokens) >= 3 and pool.documents.keys() & pool.dense.keys():
        for key, value in pool.dense.items():
            if key in pool.documents or value < max(-0.195, best - 0.060):
                continue
            body, meta = documents[key]
            meta = meta or {}
            pool.documents[key] = {
                "id": key,
                "content": body,
                "title": meta.get("title", ""),
                "chunk": meta.get("chunk_index", 0),
            }
            pool.sources[key] = WindowKnowledgeBase._source_id(key, meta)

    # One slot per source. Repeated chunks otherwise consume the budget for independent answers.
    by_source = {}
    for key, hit in pool.documents.items():
        similarity = 1.0 + pool.dense.get(key, floor)
        similarity += 0.005 * pool.lexical.get(key, 0.0) / bm25
        if key in pool.title_hits:
            similarity += 0.015
        if not np.isfinite(similarity):
            raise ValueError("Invalid answer relevance")
        score = round(min(1.0, max(0.0, 0.5 + 5.0 * (similarity - 0.85))), 6)
        parent = pool.sources.get(key, key)
        if parent not in by_source or (-score, key) < (
            -by_source[parent]["score"],
            by_source[parent]["id"],
        ):
            by_source[parent] = {**hit, "score": score}
    return sorted(by_source.values(), key=lambda h: (-h["score"], h["id"]))


class AnswerPassages(WindowKnowledgeBase):
    """Leave the original index, document encoder and short lookup path unchanged."""

    def __init__(self, *args, answer_ranking, **kwargs):
        self.answer_ranking = answer_ranking
        self._center_lock = threading.Lock()
        self._center = None
        super().__init__(*args, **kwargs)

    def answer_mode(self, query):
        if (
            self.quality
            and self.fusion == "passage"
            and self.ranking_enabled()
            and self._keywords.size >= MIN_DOCUMENTS
            and question_like(query)
        ):
            return self.answer_ranking
        return "off"

    def _corpus_center(self):
        # Chunks are immutable and append-only. Once the sample is full it is stable.
        with self._center_lock:
            count = min(self._keywords.size, SAMPLE)
            if self._center is None or self._center[0] != count:
                batch = self._collection.get(limit=count, include=["embeddings"])
                vectors = np.asarray(batch["embeddings"], dtype=np.float32)
                if vectors.ndim != 2 or len(vectors) != count or not np.isfinite(vectors).all():
                    raise ValueError("Invalid knowledge sample")
                self._center = count, vectors.mean(axis=0)
            return self._center[1]

    def _answer_candidates(self, query, top_k):
        tokens = content_terms(query_terms(query))
        vector = query_vector(self.encoder, query, self._corpus_center())
        depth = self.recall_depth(max(10, top_k))
        result = self._collection.query(query_embeddings=[vector], n_results=depth)
        ids = result["ids"][0]
        dense = {key: -float(d) for key, d in zip(ids, result["distances"][0], strict=True)}
        documents = {
            key: (body, meta)
            for key, body, meta in zip(
                ids, result["documents"][0], result["metadatas"][0], strict=True
            )
        }
        pool = self._join_candidates(tokens, depth, [], dense, documents)
        return answer_scores(pool, documents, tokens), pool.sources

    def _recall(self, query, top_k):
        mode = self.answer_mode(query)
        if mode == "off":
            return super()._recall(query, top_k)
        hits, sources = self._answer_candidates(query, top_k)
        limit = SLATE if mode == "live" else self.rank_depth(top_k)
        return hits[:limit], sources

    def _rank(self, query, hits, sources, k):
        if self.answer_mode(query) == "off":
            return super()._rank(query, hits, sources, k)
        # Only a small prefix pays the cross-encoder cost, even in Live mode.
        short = hits[: max(k, min(16, self.rank_depth(k)))]
        return cross_rank(short, self.reranker.score(query, short), prior=33.0)[:k]
