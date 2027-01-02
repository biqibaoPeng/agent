"""An empty result is final only if every immutable article fails the operation check."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager


async def test_complete_seed_miss_saves_rewrites_but_an_import_reenables_them():
    with isolated_chroma() as db:
        kb = KnowledgeBase(client=db, local=True)
        try:
            question = "可以邮寄到境外吗"
            assert kb.confirmed_policy_gap(question)
            assert not kb.confirmed_policy_gap("发货后能申请退款吗")
            assert not kb.confirmed_policy_gap("不问发票，只想查订单。")
            tools = ToolManager("", client=object())
            tools.register(knowledge_tool(kb, require_calibration=True))
            tools.rewrite_query = AsyncMock(return_value=[question, "海外配送"])
            tools._rerank = AsyncMock(wraps=tools._rerank)
            for _ in range(2):
                result = await tools.search_with_rewrite(
                    "knowledge_search", question, 3, probe_original=True
                )
                assert (
                    result.success
                    and result.data == []
                    and result.confirmed_gap
                    and not result.direct
                )
            tools.rewrite_query.assert_not_called()
            tools._rerank.assert_not_called()
            assert tools.get_stats()["knowledge_search"]["cache_hits"] == 1
            kb.add_documents([{"title": "海外配送", "content": "提供境外配送，请先核实收件地区。"}])
            tools.invalidate()
            assert not kb.confirmed_policy_gap(question)
            result = await tools.search_with_rewrite(
                "knowledge_search", question, 3, probe_original=True
            )
            assert (
                result.success
                and result.data[0]["title"] == "海外配送"
                and not result.confirmed_gap
            )
            tools.rewrite_query.assert_awaited_once()
        finally:
            kb.close()


def test_changed_document_under_same_chunk_id_disables_calibrated_shortcuts():
    with isolated_chroma() as db:
        kb = KnowledgeBase(client=db, local=True)
        try:
            item = kb._collection.get(limit=1)
            kb._collection.update(ids=item["ids"], documents=["新的开票须知。"])
        finally:
            kb.close()
        changed = KnowledgeBase(client=db, local=True)
        try:
            assert not changed.calibrated_corpus()
            assert not changed.confirmed_policy_gap("开票收费吗")
        finally:
            changed.close()


@pytest.mark.parametrize(
    "signal", ["error", "timeout", "filtered", "replaced", "unauthorized", "not_calibrated"]
)
async def test_no_policy_shortcut_on_failure_invalidation_filter_or_access_denial(signal):
    tools = ToolManager("", client=object())
    question = "可以开票吗"

    async def answer(params, context):
        if signal == "error":
            raise ValueError("broken")
        if signal == "timeout":
            raise TimeoutError
        if signal == "filtered":
            return [{"content": "会员权益", "title": "其他内容"}]
        if signal == "replaced":
            tools.invalidate()
        return []

    kb = SimpleNamespace(
        search_handler=AsyncMock(side_effect=answer),
        calibrated_corpus=lambda: signal != "not_calibrated",
        confirmed_policy_gap=lambda _: True,
    )
    tool = knowledge_tool(kb, require_calibration=True)
    if signal == "unauthorized":
        tool.allowed_roles = frozenset({"admin"})
    tools.register(tool)
    tools.rewrite_query = AsyncMock(return_value=[question, "申请发票"])
    result = await tools.search_with_rewrite("knowledge_search", question, 3, probe_original=True)
    assert not result.confirmed_gap
    if signal == "unauthorized":
        assert not result.success
        kb.search_handler.assert_not_called()
        tools.rewrite_query.assert_not_called()
    else:
        tools.rewrite_query.assert_awaited_once()
        if signal in ("error", "timeout"):
            assert not result.success
