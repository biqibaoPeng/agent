"""Choose an index implementation without mutating an existing collection."""

from echomind.retrieval.encoders.bge import is_knowledge
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.retrieval.passages.candidates import AnswerPassages
from echomind.retrieval.passages.index import PassageKnowledgeBase
from echomind.retrieval.passages.layout import _MODEL, LAYOUT, WindowKnowledgeBase, layout_encoder
from echomind.retrieval.storage import connect_chroma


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
