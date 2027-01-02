"""Create a knowledge store for the selected corpus and ranking configuration."""

import asyncio

from echomind.retrieval.knowledge_base import KnowledgeBase


async def open_knowledge(settings, root, *, chroma_client=None):
    """Load optional models off the event loop and construct the selected index."""
    demo = settings.mode == "demo"
    encoder = None
    reranker = None
    if settings.knowledge_catalog_dir is not None:
        from echomind.retrieval.catalog.models import (
            ENCODER,
            RERANKER,
            CatalogEncoder,
            CatalogReranker,
        )

        encoder = await asyncio.to_thread(
            CatalogEncoder,
            settings.knowledge_catalog_dir / ENCODER,
            device=settings.knowledge_encoder_device,
        )
        reranker = await asyncio.to_thread(
            CatalogReranker,
            settings.knowledge_catalog_dir / RERANKER,
            device=settings.knowledge_reranker_device,
        )
    elif settings.knowledge_e5_dir is not None:
        from echomind.retrieval.encoders.e5 import E5Encoder

        encoder = await asyncio.to_thread(
            E5Encoder, settings.knowledge_e5_dir, device=settings.knowledge_encoder_device
        )
    elif settings.knowledge_bge_dir is not None:
        from echomind.retrieval.encoders.bge import BgeEncoder

        encoder = await asyncio.to_thread(BgeEncoder, settings.knowledge_bge_dir)
    if settings.knowledge_reranker_dir is not None:
        from echomind.retrieval.encoders.reranker import BgeReranker

        reranker = await asyncio.to_thread(
            BgeReranker,
            settings.knowledge_reranker_dir,
            device=settings.knowledge_reranker_device,
        )
    if reranker is not None:
        reranker.fast_search = settings.knowledge_fast_search
    knowledge_class = KnowledgeBase
    if settings.knowledge_domain_quality and settings.knowledge_fusion == "catalog":
        from echomind.retrieval.catalog.identifiers import CatalogIdentifiers

        knowledge_class = CatalogIdentifiers
    elif settings.knowledge_fusion == "passage":
        from functools import partial

        from echomind.retrieval.passages.factory import open_passages

        knowledge_class = partial(
            open_passages,
            quality=settings.knowledge_domain_quality,
            answer_ranking=settings.knowledge_answer_ranking,
        )
    return await asyncio.to_thread(
        knowledge_class,
        settings.chroma_host,
        settings.chroma_port,
        settings.chroma_path or root / "chroma",
        client=chroma_client,
        local=demo,
        fusion=settings.knowledge_fusion,
        encoder=encoder,
        reranker=reranker,
        fast_search=settings.knowledge_fast_search,
    )
