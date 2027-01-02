"""Versioned E5 passage layout. A settings change never converts an existing collection."""

from __future__ import annotations

from copy import copy

from echomind.retrieval.encoders.e5 import FILES
from echomind.retrieval.knowledge_base import KnowledgeBase

_MODEL = FILES["model.safetensors"][:20]
LAYOUT = f"knowledge_e5_v2_{_MODEL}"


def layout_encoder(encoder):
    """Share weights and inference lock while leaving the V1 encoder untouched."""
    adapted = copy(encoder)
    adapted.collection_name = LAYOUT
    return adapted


def split_passage(text: str):
    # Longer windows work for ordinary prose. Preserve the narrow layout for
    # multibyte-heavy documents to limit truncation by the model tokenizers.
    limit = 1500 if len(text.encode("utf-8")) * 4 <= len(text) * 5 else 500
    return KnowledgeBase._chunk_text(text, limit)


class WindowKnowledgeBase(KnowledgeBase):
    """Rank fewer, longer passages without changing the committed chunk IDs on rollback."""

    def __init__(self, *args, quality=True, **kwargs):
        self.quality = quality
        super().__init__(*args, **kwargs)

    _chunk_text = staticmethod(split_passage)

    def rank_depth(self, top_k):
        if not self.quality:
            return super().rank_depth(top_k)
        return min(20, max(12, top_k * 3))

    def rank_prior(self):
        return 6.0 if self.quality else super().rank_prior()
