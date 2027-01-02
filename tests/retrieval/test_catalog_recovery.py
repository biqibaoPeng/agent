"""Catalog miss recovery must preserve model boundaries, roles and the original evidence."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from echomind.retrieval.catalog import recall as cr
from echomind.retrieval.catalog.products import ProductKnowledgeBase
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager


@pytest.mark.parametrize(
    ("query", "item", "hit"),
    [
        ("Xd880Max", "新款 ＸＤ-880 Max 黑", True),
        ("xd880max", "新款-XD/880+Max", True),
        ("xd880max", "XD 8800 MAX", False),
        ("Xd880max", "XD-880-MaxA", False),
        ("xd880max", "XXD 880 Max", False),
        ("xd880max", "XD 880 新款 Max", False),
        ("xd880max", "XD 880.                  MAX", False),
        ("x-d88", "免费", False),
    ],
)
def test_canonical_segments(query, item, hit):
    assert cr.matches(cr.product_key(query), item) is hit


@pytest.mark.parametrize(
    "text",
    [
        "",
        "15",
        "98391270930",
        "AB1234567",
        "如何退款",
        "订单地址",
        "complaint",
        "support",
        "支付密码",
        "退货流程",
        "new smartphone brand in city",
        "a" * 60,
        "<tool>",
    ],
)
def test_no_probe(text):
    assert not cr.product_probe(text)


def store():
    kb = object.__new__(ProductKnowledgeBase)
    kb.fusion = "catalog"
    kb.reranker = Mock()
    kb._collection = Mock()
    kb._keywords = Mock()
    return kb


def test_compact_only_on_empty_catalog(monkeypatch):
    kb = store()
    parent = Mock(return_value=([], {}))
    monkeypatch.setattr(KnowledgeBase, "_recall", parent)
    kb._keywords.search.return_value = {"a": 3, "b": 1, "c": 0.2}
    kb._collection.get.return_value = {
        "ids": ["c", "b", "a"],
        "documents": ["XJ 500-pro", "文本", "XJ 500 Pro2"],
        "metadatas": [None, {"title": "XJ-500 pro", "source_id": "abc"}, None],
    }
    hits, sources = kb._recall("XJ500pro", 5)
    assert [h["id"] for h in hits] == ["b", "c"]
    assert sources == {"c": "c", "b": "abc"}
    terms, limit = kb._keywords.search.call_args.args
    assert {"xj500", "pro", "500pro"} <= terms
    assert limit == 128
    parent.return_value = ([{"id": "z"}], {"z": "doc"})
    assert kb._recall("XJ500pro", 5) == parent.return_value
    parent.return_value = ([], {})
    kb.fusion = "passage"
    assert not kb.catalog_probe
    assert kb._recall("XJ500pro", 5) == ([], {})
    kb._collection.get.assert_called_once()


def provider(reply):
    return SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(content=[reply])))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    [
        "{}",
        "malformed",
        '["a1","b1","c1","d1"]',
        '["<tool>"]',
        '["跑鞋"]',
        '["RX 200-7"]',
        '["新款 1.00"]',
        "[3]",
        '["  "]',
        '["Rx100"]',
    ],
)
async def test_unsafe_aliases_fail_closed(reply):
    assert await cr.aliases(provider(reply), "model", "rx100") == []


@pytest.mark.parametrize(
    ("alias", "text", "expected"),
    [
        ("黄蜂 712", "新款黄蜂 ７１２黑色", True),
        ("黄蜂 712", "黄蜂 7120", False),
        ("黄蜂 712", "黄蜂 712Pro", False),
        ("712 黄蜂", "X712 黄蜂", False),
        ("712 黄蜂", "0712 黄蜂", False),
        ("712 黄蜂", "机型 712 黄蜂国内版", True),
        ("蓝鸟 DX", "蓝鸟 DXMAX", False),
        ("蓝鸟 DX", "蓝鸟 DXMAX，另有蓝鸟 dx", True),
        ("蓝鸟", "新款蓝鸟黑色", True),
        ("X.1 黄蜂", "XA1 黄蜂", False),
    ],
)
def test_chinese_alias_keeps_complete_model_boundaries(alias, text, expected):
    assert cr.alias_match({"content": text}, [alias]) is expected
    assert cr.alias_match({"content": "", "title": text}, [alias]) is expected


def setup_manager(reply, items):
    kb = store()
    kb.ranking_enabled = Mock(return_value=True)
    kb.candidate_handler = AsyncMock(side_effect=lambda params, _: items.get(params["query"], []))
    kb.rank_merged = Mock(side_effect=lambda q, h, k: h[:k])
    client = provider(reply)
    mgr = ToolManager("", model="model", client=client)
    mgr.register(knowledge_tool(kb))
    return mgr, kb, client


@pytest.mark.asyncio
async def test_one_original_no_generation_even_with_candidates():
    doc = {"id": "a", "content": "RX-700", "title": "Wireless"}
    mgr, kb, client = setup_manager('["XR 700"]', {"rx700": [doc]})
    result = await mgr.search_with_rewrite("knowledge_search", "rx700", 5)
    assert result.success and result.data == [doc]
    kb.candidate_handler.assert_awaited_once()
    client.messages.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_rewrite_requires_literal_evidence_after_merge():
    docs = [
        {"id": "1", "content": "优质手机"},
        {"id": "2", "content": "黄蜂 712"},
        {"id": "3", "content": "蓝色", "title": "黄蜂 712"},
        {"id": "4", "content": "黄蜂 712Pro"},
        {"id": "5", "content": "黄蜂 7120"},
    ]
    mgr, kb, client = setup_manager('["黄蜂 712","黄蜂 712"]', {"黄蜂 712": docs})
    result = await mgr.search_with_rewrite("knowledge_search", "wasp712")
    assert result.success and result.reranked
    assert [d["id"] for d in result.data] == ["2", "3"]
    assert [c.args[0]["query"] for c in kb.candidate_handler.await_args_list] == [
        "wasp712",
        "黄蜂 712",
    ]
    client.messages.create.assert_awaited_once()
    kb.rank_merged.assert_called_once_with("wasp712 黄蜂 712", docs[1:3], 5)


@pytest.mark.asyncio
async def test_roles_generation_and_error_boundaries():
    mgr, kb, client = setup_manager('["黄蜂"]', {})
    assert (
        await mgr.search_with_rewrite("knowledge_search", "wasp", allow_generation=False)
    ).data == []
    kb.candidate_handler.side_effect = RuntimeError("query error")
    assert not (await mgr.search_with_rewrite("knowledge_search", "wasp100")).success
    mgr._tools["knowledge_search"].allowed_roles = {"ops"}
    assert not (await mgr.search_with_rewrite("knowledge_search", "wasp")).success
    assert kb.candidate_handler.await_count == 2
    client.messages.create.assert_not_awaited()
