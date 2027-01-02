"""A split product identifier must match the requested category as well as the code."""

from unittest.mock import Mock

import pytest

from echomind.retrieval.catalog import identifiers as catalog
from echomind.retrieval.catalog.products import ProductKnowledgeBase


@pytest.mark.parametrize(
    "text",
    [
        "未指定型号",
        "usb风扇",
        "abcde",
        "AB0000000风扇",
        "T5700工单地址",
        "X1200发票",
        "请问X1200多少",
        "X1200售后退款",
        "order手机",
        "AB1000 CD2000耳机",
        "AB12_3456<手机>",
        "x" * 52 + "风扇",
    ],
)
def test_skip_support_and_ambiguous_models(text):
    assert catalog.mixed_key(text) is None


def item(key, content):
    return {"id": key, "title": "", "chunk": 0, "content": content, "score": 0.8}


def test_match_needs_whole_code_and_category():
    spec = catalog.mixed_key("ＡＢ１２３Ｃ手机壳")
    assert catalog.exact(item("ok", "适用 AB-123 C 透明手机壳"), spec)
    assert not catalog.exact(item("a", "AB-123C 手机"), spec)
    assert not catalog.exact(item("b", "AB-123CD 手机壳"), spec)
    assert not catalog.exact(item("c", "CAB-123C 手机壳"), spec)
    assert not catalog.exact(item("d", "AB-1230C 手机壳"), spec)


def test_generic_hit_does_not_suppress_unique_split_model(monkeypatch):
    store = object.__new__(catalog.CatalogIdentifiers)
    store.fusion = "catalog"
    old = [item("a", "电动工具"), item("b", "绝缘工具")]
    new = [item("c", "XT-300 工具套装"), item("d", "XT-300 充电器")]
    primary = Mock(return_value=(old, {}))
    alternate = Mock(return_value=(new, {"c": "source", "d": "other"}))
    monkeypatch.setattr(ProductKnowledgeBase, "_recall", primary)
    monkeypatch.setattr(catalog, "compact_results", alternate)
    query = "xt300工具"
    hits, parents = store._recall(query, 10)
    alternate.assert_called_once_with(store, "xt300", 32)
    assert [h["id"] for h in hits] == ["c", "a", "b"] and parents == {"c": "source"}
    store.reranker = Mock()
    store.reranker.score.return_value = [-1, 1, 0]
    selected = store._rank(query, hits, parents, 2)
    assert [h["id"] for h in selected] == ["c", "a"]
    assert selected[0]["content"] == new[0]["content"]
    primary.return_value = (hits, parents)
    assert store._recall(query, 10) == (hits, parents)
    alternate.assert_called_once()
    hits[1] = item("e", "XT300 工具袋")
    assert store._rank(query, hits, parents, 1)[0]["id"] == "e"
    store.fusion = "confidence"
    assert store._recall(query, 10) == (hits, parents)
    alternate.assert_called_once()
