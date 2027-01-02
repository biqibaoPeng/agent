"""Exclusive, disposable, read-only index for an already authorized public corpus."""

from contextlib import contextmanager
from hashlib import sha256
from threading import Lock
from uuid import uuid4

import chromadb

from benchmarks.grounding.related_sources import RelatedSources, _check_budget
from echomind.lexicon import query_terms
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.retrieval.storage import chroma_settings


class _Library(KnowledgeBase):
    """No default policy import and no public write path."""

    def _load_default_docs(self):
        pass

    def add_documents(self, documents):
        raise RuntimeError("Read-only public snapshot")


def _chunks(library):
    """Read the actual source once. RelatedSources verifies each content identity."""
    size = 1024
    for offset in range(0, library.doc_count, size):
        docs = library._collection.get(
            limit=size, offset=offset, include=["documents", "metadatas"]
        )
        for key, meta, body in zip(docs["ids"], docs["metadatas"], docs["documents"], strict=True):
            yield dict(id=key, title=meta["title"], chunk=meta["chunk_index"], content=body)


class _View:
    def __init__(self, library, index):
        self._library = library
        self._index = index
        self._lock = Lock()

    def search(self, question, top_k=5):
        _check_budget(top_k)
        query = question.strip()
        # Serialize release against in-flight queries on this process-local view.
        with self._lock:
            kb = self._library
            if kb is None:
                raise RuntimeError("Closed public snapshot")
            if kb.doc_count != len(self._index.chunks) or kb.fusion != "confidence":
                raise ValueError("Unexpected public snapshot change")
            (pool,) = kb.candidate_sets(query, top_k, [query_terms(query)])
            return self._index.select(query, pool.rank(len(pool.documents)), top_k)

    def _release(self):
        with self._lock:
            self._library = None
            self._index = None


@contextmanager
def public_snapshot(articles, groups=(), *, local=False):
    """Build an isolated public search view. To change articles, build a new view.

    Never accept a mutable library from another owner or a caller-supplied Chroma
    client. Only this context creates, populates and releases its database.
    """
    docs = [dict(title=a["title"].strip(), content=a["text"].strip()) for a in articles]
    if not docs or any(not d["title"] or not d["content"] for d in docs):
        raise ValueError("Expected non-empty public articles")
    if len({d["title"] for d in docs}) != len(docs):
        raise ValueError("Duplicate public title")
    docs.sort(key=lambda d: sha256(d["title"].encode()).digest())
    settings = chroma_settings()
    settings.is_persistent = False
    admin = chromadb.AdminClient(settings=settings)
    name = "public_" + uuid4().hex
    admin.create_database(name)
    try:
        client = chromadb.EphemeralClient(settings=settings, database=name)
        kb = _Library(client=client, local=local)
        try:
            if kb.doc_count:
                raise ValueError("Expected empty public collection")
            expected = 0
            for offset in range(0, len(docs), 512):
                expected += KnowledgeBase.add_documents(kb, docs[offset : offset + 512])
            index = RelatedSources(_chunks(kb), groups)
            if (
                len(index.chunks) != expected
                or expected != kb.doc_count
                or index.articles.keys() != {d["title"] for d in docs}
            ):
                raise ValueError("Incomplete public snapshot")
            view = _View(kb, index)
            try:
                yield view
            finally:
                view._release()
        finally:
            kb.close()
    finally:
        admin.delete_database(name)
