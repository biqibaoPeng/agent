"""Create Chroma clients, embedding functions and typed collections."""

import hashlib
import logging
import math
import os

import chromadb
import numpy as np

from echomind.lexicon import terms
from echomind.retrieval.encoders.compact_minilm import compact_minilm

logger = logging.getLogger(__name__)


class LocalEmbedding:
    """Normalized Chinese bigram/ASCII token vectors. No external model download."""

    def __call__(self, input):
        vectors = []
        for text in input:
            vec = [0.0] * 1024
            for token in terms(text) or {text}:
                h = hashlib.sha256(token.encode()).digest()
                vec[int.from_bytes(h[:2], "big") % len(vec)] += 1 if h[2] & 1 else -1
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            vectors.append(np.asarray(vec, dtype=np.float32) / norm)
        return vectors


def chroma_settings():
    # Disable local buffering too. The stock product telemetry client can race on reads.
    return chromadb.Settings(
        anonymized_telemetry=False,
        chroma_product_telemetry_impl="echomind.observability.chroma_telemetry.DisabledTelemetry",
    )


def connect_chroma(host, port, path):
    settings = chroma_settings()
    if host:
        return chromadb.HttpClient(host=host, port=port, settings=settings)
    return chromadb.PersistentClient(path=_storage_path(path), settings=settings)


def _storage_path(path):
    """Avoid losing HNSW files under a non-ASCII Windows project directory."""
    path = str(path)
    if os.name == "nt" and not path.isascii():
        try:
            relative = os.path.relpath(path)
        except ValueError:  # On a different drive.
            relative = path
        if relative.isascii():
            return relative
        logger.warning("Use an ASCII Chroma path on Windows to ensure HNSW persistence")
    return path


def collection(client, name, local):
    if local:
        return client.get_or_create_collection(
            name=name + "_ngram_v1",
            embedding_function=LocalEmbedding(),
            metadata={"hnsw:space": "cosine"},
        )
    return client.get_or_create_collection(name=name, embedding_function=compact_minilm())
