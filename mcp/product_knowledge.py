"""Catalog profile. Keep generic knowledge, policy retrieval and storage unchanged."""

from mcp import catalog_recall
from mcp.knowledge_base import KnowledgeBase


class ProductKnowledgeBase(KnowledgeBase):
    """Preserve the two recall paths. Recover punctuation-only differences on a miss."""

    @property
    def catalog_probe(self):
        return self.fusion == "catalog"

    def _recall(self, query, top_k):
        hits, sources = super()._recall(query, top_k)
        if hits or self.fusion != "catalog":
            return hits, sources
        return catalog_recall.compact_results(self, query, self.rank_depth(top_k))

    def rank_prior(self):
        return 2.0 if self.fusion == "catalog" else super().rank_prior()
