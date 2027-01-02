"""Maintain the SQLite keyword index and the optional in-memory postings."""

import logging
import sqlite3
import threading

from echomind.lexicon import concepts, lexical_terms
from echomind.retrieval.keyword_postings import MAX_ROWS, PassagePostings

logger = logging.getLogger(__name__)


class KeywordIndex:
    """A disposable per-worker FTS5 index. Chroma remains the source of truth."""

    def __init__(self):
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(
            "CREATE VIRTUAL TABLE chunks USING fts5(id UNINDEXED, title, body, concepts)"
        )
        self._lock = threading.Lock()
        self.size = 0
        self._postings = None
        self._passages = False

    def close(self):
        with self._lock:
            self._postings = None
            self._db.close()

    def prepare_passages(self):
        """Opt in after startup loading. Small indexes can cross the limit on import."""
        with self._lock:
            self._passages = True
            self._refresh_postings([])

    def _refresh_postings(self, records):
        if not self._passages or self.size < 4096:
            return
        # Publish only after the SQL commit and a successful incremental update.
        # An oversized import permanently selects ordinary FTS for this worker.
        current, self._postings = self._postings, None
        if self.size <= MAX_ROWS:
            try:
                if current is None:
                    self._postings = PassagePostings.build(
                        self._db.execute(
                            "SELECT id, title, body, concepts FROM chunks ORDER BY rowid"
                        )
                    )
                elif current.extend(records):
                    self._postings = current
            except (MemoryError, OverflowError):
                logger.warning("Passage postings unavailable, using FTS5")
        if self._postings is None:
            self._passages = False

    def add(self, rows):
        records = [
            (
                key,
                " ".join(sorted(lexical_terms(title))),
                " ".join(sorted(lexical_terms(body))),
                " ".join(sorted(concepts(title + " " + body))),
            )
            for key, title, body in rows
        ]
        with self._lock:
            with self._db:
                self._db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)", records)
            self.size += len(records)
            self._refresh_postings(records)

    def search(self, tokens, limit, *, fast=True) -> dict[str, float]:
        if not tokens or limit <= 0:
            return {}
        # Tokens contain only ASCII alphanumerics or CJK characters. Limit FTS work.
        words = sorted(tokens)[:64]
        with self._lock:
            if fast and self._postings is not None:
                return self._postings.search(words, limit)
            expression = " OR ".join(f'"{token}"' for token in words)
            rows = self._db.execute(
                "SELECT id, bm25(chunks, 0, 2, 1, 4) AS distance FROM chunks "
                "WHERE chunks MATCH ? ORDER BY distance, id LIMIT ?",
                (expression, limit),
            ).fetchall()
        # SQLite FTS5 returns better matches as smaller (negative) values.
        return {key: -distance for key, distance in rows}
