"""Exact nearest neighbours for a small owner partition when filtered HNSW fails."""

import numpy as np

from echomind.memory.episode_links import MAX_MATCHES
from echomind.memory.episode_ranking import POOL, Episode


def unfilled_neighbors(error: RuntimeError) -> bool:
    # Chroma 0.6 forwards hnswlib's diagnostic verbatim, including this typo.
    return str(error).startswith(
        (
            "Cannot return the results in a contigious 2D array",
            "Cannot return the results in a contiguous 2D array",
        )
    )


def exact_owner_neighbors(collection, owner: str, query: str) -> list[Episode]:
    """Rank the complete owner partition. Never rank a truncated or mixed result."""
    if not owner or owner.startswith("guest:"):
        raise ValueError("Authenticated owner required")
    rows = collection.get(
        where={"user_id": owner},
        limit=MAX_MATCHES + 1,
        include=["documents", "metadatas", "embeddings"],
    )
    docs = rows["documents"]
    if not 0 < len(docs) <= MAX_MATCHES:
        raise ValueError("Cannot verify a complete owner partition")
    episodes = []
    for doc, meta in zip(docs, rows["metadatas"], strict=True):
        if not isinstance(doc, str) or not isinstance(meta, dict) or meta.get("user_id") != owner:
            raise ValueError("Invalid owner partition")
        episodes.append(Episode.from_record(doc, meta))

    # Reuse the encoder bound to this collection. Never mix demo and neural indexes.
    # Chroma 0.6 has no public accessor. A missing encoder must fail closed.
    encoder = getattr(collection, "_embedding_function", None)
    if not callable(encoder):
        raise ValueError("Collection encoder unavailable")
    vectors = np.asarray(rows["embeddings"], dtype=np.float32)
    needle = np.asarray(encoder(input=[query]), dtype=np.float32)
    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(episodes)
        or not vectors.shape[1]
        or needle.shape != (1, vectors.shape[1])
        or not np.isfinite(vectors).all()
        or not np.isfinite(needle).all()
    ):
        raise ValueError("Invalid owner vectors")

    space = (collection.metadata or {}).get("hnsw:space", "l2")
    if space == "l2":
        distances = ((vectors - needle) ** 2).sum(axis=1)
    elif space == "cosine":
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(needle)
        if not (norms > 0).all():
            raise ValueError("Empty cosine vector")
        distances = 1 - (vectors @ needle[0]) / norms
    else:
        raise ValueError("Unsupported memory distance")
    if not np.isfinite(distances).all():
        raise ValueError("Invalid memory distance")
    indices = np.argsort(distances, kind="stable")[:POOL]
    return [episodes[i] for i in indices]
