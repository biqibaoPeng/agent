"""Versioned E5 passage layout. A settings change never converts an existing collection."""

from __future__ import annotations

from copy import copy

from mcp.knowledge_base import KnowledgeBase, connect_chroma
from mcp.knowledge_e5 import FILES
from mcp.knowledge_encoder import is_knowledge
from mcp.passage_knowledge import PassageKnowledgeBase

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


def open_passages(
    chroma_host="",
    chroma_port=8000,
    chroma_path="./data/chroma",
    *,
    client=None,
    encoder,
    quality,
    answer_ranking="off",
    **kwargs,
):
    """Use the deployed layout on restart, including when switching ranking off."""
    if getattr(encoder, "collection_name", None) != f"knowledge_e5_v1_{_MODEL}":
        raise ValueError("The passage layout requires the verified E5 encoder")
    client = client or connect_chroma(chroma_host, chroma_port, chroma_path)
    existing = {str(name) for name in client.list_collections() if is_knowledge(str(name))}
    if LAYOUT in existing or (quality and not existing):
        if quality and answer_ranking in {"local", "live"}:
            from mcp.answer_retrieval import AnswerPassages

            return AnswerPassages(
                client=client,
                encoder=layout_encoder(encoder),
                quality=quality,
                answer_ranking=answer_ranking,
                **kwargs,
            )
        return WindowKnowledgeBase(
            client=client, encoder=layout_encoder(encoder), quality=quality, **kwargs
        )
    implementation = PassageKnowledgeBase if quality else KnowledgeBase
    return implementation(client=client, encoder=encoder, **kwargs)
