"""Packed BM25 postings for long passages in the in-memory knowledge index.

The source FTS rows contain distinct, space-separated tokens in each of three
fields. Store one posting per token and row. Its low three bits encode the
presence of body (1), title (2) and concept (4), matching the FTS weights.
Queries and document contents are never cached here.
"""

from __future__ import annotations

import math
import re
from array import array
from collections import defaultdict
from heapq import nsmallest

import numpy as np

# Avoid a second unbounded index on unexpected imports. SQL remains available.
MAX_ROWS = 250_000
MAX_TERMS = 200_000
MAX_POSTINGS = 12_000_000
_VOCAB = re.compile(r"[a-z0-9\u4e00-\u9fff ]*")


class PassagePostings:
    def __init__(self):
        self._names = []
        self._postings = defaultdict(lambda: array("I"))
        self._lengths = array("I")
        self._total = 0
        self._offset = None

    @classmethod
    def build(cls, records):
        index = cls()
        return index if index.extend(records) else None

    def extend(self, records):
        """Called under the FTS lock. A rejected update discards the whole accelerator."""
        postings = self._postings
        for key, title, body, concepts in records:
            row = len(self._names)
            fields = title + " " + body + " " + concepts
            # Fall back on input outside the tokenizer contract. This also
            # rules out tokens subject to the SQLite token length limit.
            if row >= MAX_ROWS or len(fields) > 8192 or not _VOCAB.fullmatch(fields):
                return False
            self._names.append(key)
            title_words, body_words, topics = title.split(), body.split(), concepts.split()
            self._lengths.append(len(title_words) + len(body_words) + len(topics))
            if not title_words and not topics:
                for word in body_words:
                    postings[word].append((row << 3) | 1)
                self._total += len(body_words)
            else:
                flags = dict.fromkeys(body_words, 1)
                for word in title_words:
                    flags[word] = flags.get(word, 0) | 2
                for word in topics:
                    flags[word] = flags.get(word, 0) | 4
                for word, frequency in flags.items():
                    postings[word].append((row << 3) | frequency)
                self._total += len(flags)
            if self._total > MAX_POSTINGS or len(postings) > MAX_TERMS:
                return False
        if not self._total:
            return False
        # Only the length normalization vector must be refreshed for older rows.
        # IDF is computed at query time from current posting lengths.
        lengths = np.frombuffer(self._lengths, dtype=np.uint32)
        self._offset = 1.2 * (0.25 + 0.75 * lengths / np.mean(lengths))
        return True

    def search(self, words, limit):
        n = len(self._names)
        scores = np.zeros(n, dtype=np.float64)
        for word in words:
            posting = self._postings.get(word)
            if not posting:
                continue
            values = np.frombuffer(posting, dtype=np.uint32)
            indices = values >> 3
            weight = (values & 7).astype(np.float64)
            df = len(indices)
            idf = math.log((n - df + 0.5) / (df + 0.5))
            if idf <= 0:
                idf = 1e-6
            scores[indices] += idf * ((weight * 2.2) / (weight + self._offset[indices]))
        matches = np.flatnonzero(scores)
        if len(matches) > limit:
            # Keep every tie crossing the cutoff. Choosing an arbitrary subset
            # with argpartition can change which document reaches the reranker.
            cutoff = np.partition(scores[matches], -limit)[-limit]
            matches = matches[scores[matches] >= cutoff]
        best = nsmallest(limit, matches, key=lambda i: (-scores[i], self._names[i]))
        return {self._names[i]: float(scores[i]) for i in best}
