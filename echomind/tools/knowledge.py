"""Adapt the knowledge store to a validated read-only search tool."""

from echomind.lexicon import knowledge_requirements, supports_operation
from echomind.tools.contracts import Tool


def knowledge_tool(kb, *, require_calibration=False):
    return Tool(
        name="knowledge_search",
        description="检索知识库",
        handler=kb.search_handler,
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": 4000},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        cache_ttl=300,
        timeout_s=5,
        supports_rerank=True,
        local_ranker=kb if getattr(kb, "reranker", None) is not None else None,
        routing_ready=kb.calibrated_corpus if require_calibration else None,
        confirmed_gap=kb.confirmed_policy_gap if require_calibration else None,
        # Keep policy constraints from the original query through model rewrites.
        accept_result=lambda query, item: supports_operation(
            knowledge_requirements(query), item.get("title", "") + " " + item["content"]
        ),
    )
