import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from benchmarks.retrieval.hybrid_benchmark import compare
from echomind.config import Settings
from echomind.lexicon import lexical_terms, query_terms, terms
from echomind.retrieval import storage as knowledge
from echomind.retrieval.fusion import combine, confidence, margin_weights, normalized, rrf
from echomind.retrieval.keyword import KeywordIndex
from echomind.retrieval.knowledge_base import Candidates, KnowledgeBase


def test_score_margin_uses_normalized_sorted_lists_and_temperature():
    sparse = normalized({"doc1": 8.0, "doc2": 5.0, "doc3": 4.0})
    dense = normalized({"doc2": -0.1, "doc1": -0.1, "doc4": -0.5})
    assert sparse == pytest.approx({"doc1": 1, "doc2": 0.25, "doc3": 0})
    assert dense == pytest.approx({"doc2": 1, "doc1": 1, "doc4": 0})
    expected = math.exp(0.75 / 2) / (math.exp(0.75 / 2) + 1)
    weights = margin_weights([sparse, dense])
    assert weights == pytest.approx([expected, 1 - expected])
    assert combine([sparse, dense], weights)["doc2"] == pytest.approx(1 - 0.75 * expected)
    assert margin_weights([sparse, dense], tau=0.1)[0] > weights[0]
    assert margin_weights([{}, {}, {}, {}]) == [0.25] * 4
    with pytest.raises(ValueError):
        combine([sparse], [])


@pytest.mark.parametrize("tau", [0, -1, float("inf"), float("nan")])
def test_rejects_invalid_temperature(tau):
    with pytest.raises(ValueError):
        margin_weights([{}], tau=tau)


def test_empty_flat_singletons_and_legacy_weights():
    assert confidence({}, {}) == {}
    assert normalized({"one": 9.0}) == {"one": 0.0}
    assert normalized({"one": 9.0, "two": 9.0}) == {"one": 0.0, "two": 0.0}
    assert confidence({"a": 4}, {"b": -1, "c": -1}) == pytest.approx(
        {"a": 0.65, "b": 0.35, "c": 0.35}
    )
    assert rrf({"a": 90, "b": 1}, {"b": -0.1, "c": -2}) == pytest.approx(
        {"a": 0.65 / 11, "b": 0.65 / 12 + 0.35 / 11, "c": 0.35 / 12}
    )
    sparse, dense = {"a": 10, "b": 1}, {"b": 5, "c": 5, "d": 3}
    assert confidence(sparse, dense)["a"] > confidence(sparse, dense, adaptive=False)["a"]
    assert confidence(dense, sparse)["a"] > confidence(dense, sparse, adaptive=False)["a"]


def test_ties_and_title_boost_are_deterministic():
    docs = {k: {"id": k} for k in ["b", "a", "c"]}
    pool = Candidates(dict.fromkeys(docs, 2.0), {}, docs, {"c"})
    items = pool.rank(3)
    assert [r["id"] for r in items] == ["c", "a", "b"]
    assert items[0]["score"] - items[1]["score"] == pytest.approx(0.15)


@pytest.mark.parametrize("reverse_lexical", [False, True])
@pytest.mark.parametrize("reverse_dense", [False, True])
def test_rrf_assigns_stable_ranks_before_fusion(reverse_lexical, reverse_dense):
    def tied(reverse, score):
        return dict.fromkeys("ba" if reverse else "ab", score)

    lexical = {"z": 5.0, **tied(reverse_lexical, 3.0)}
    dense = {"z": -0.1, **tied(reverse_dense, -0.5)}
    assert rrf(lexical, dense) == pytest.approx({"z": 1 / 11, "a": 1 / 12, "b": 1 / 13})


def test_query_rewrite_leaves_stored_terms_unchanged_and_respects_context():
    assert "要提" in terms("需要提供")
    assert "要提" in lexical_terms("需要提供")
    assert not query_terms("请问需要提供什么")
    assert {"应用", "错误"} <= query_terms("客户端启动报错")
    assert "错误" in query_terms("APP报错")
    for other in ["电饭锅报错了", "程序能打开，打印机报错", "apple报错"]:
        assert "错误" not in query_terms(other)
    assert "失败" in query_terms("无法登录")
    assert "加载慢" in query_terms("打开网页很慢")
    assert "配送" in query_terms("何时到货")
    assert "退货" in query_terms("快递费是退件时收吗")
    assert "配送" not in query_terms("退件快递费")
    assert "配送" in query_terms("退件快递费谁付，另外普通快递几天到")
    assert "退货" not in query_terms("同城快递费是多少")


def test_keyword_index_retains_higher_is_better_score_and_stable_tie_order():
    index = KeywordIndex()
    try:
        index.add([("b", "", "power"), ("a", "", "power"), ("c", "power", "")])
        matches = index.search({"power"}, 5)
        assert list(matches) == ["c", "a", "b"]
        assert matches["c"] > matches["a"] == matches["b"] > 0
        assert index.search(set(), 5) == {}
    finally:
        index.close()


async def test_one_vector_request_for_all_arms_and_production_parity(demo, monkeypatch):
    _, runtime = demo
    kb = runtime.kb
    calls = []
    original = kb._collection.query

    def trace(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(kb._collection, "query", trace)
    query = "程序启动报错需要提供哪些信息"
    ranked = compare(kb, query, 3)
    assert calls == [{"query_texts": [query], "n_results": 6}]
    assert ranked["proposed"] == kb.search(query, 3)
    assert len(calls) == 2
    old = KnowledgeBase(client=kb.client, local=True, fusion="rrf")
    try:
        assert ranked["baseline"] == old.search(query, 3)
        assert len(calls) == 2
    finally:
        old.close()
    assert kb.search("    ", 2) == kb.search("请问需要提供什么", 1) == []
    assert len(calls) == 2


async def test_fts_anchor_and_operation_check_survive_http_and_tool_cache(demo):
    http, runtime = demo
    assert runtime.kb.fusion == runtime.settings.knowledge_fusion
    assert runtime.kb.search("家里的路由器报错了，该买哪个牌子替换？") == []
    for query in ("登录失败后怎样注销账号", "加急寄送能发往海外吗"):
        assert runtime.kb.search(query) == []
    for _ in range(2):
        response = await http.post(
            "/search", params={"query": "系统无法登录是什么原因", "top_k": 1}
        )
        assert response.status_code == 200
        row = response.json()["results"][0]
        assert row["title"] == "技术故障排查"
        assert set(row) == {"id", "title", "content", "chunk", "score"}
        assert math.isfinite(row["score"])


def test_retrieval_settings_are_explicit_and_reversible(monkeypatch):
    monkeypatch.delenv("ECHOMIND_KNOWLEDGE_FUSION", raising=False)
    assert Settings.from_env().knowledge_fusion == "confidence"
    monkeypatch.setenv("ECHOMIND_KNOWLEDGE_FUSION", "rrf")
    assert Settings.from_env().knowledge_fusion == "rrf"
    monkeypatch.setenv("ECHOMIND_KNOWLEDGE_FUSION", "invalid")
    with pytest.raises(ValidationError):
        Settings.from_env()
    with pytest.raises(ValueError, match="fusion"):
        KnowledgeBase(fusion="unknown")


def test_windows_hnsw_path_keeps_same_directory(monkeypatch, tmp_path):
    root = tmp_path / "项目"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setattr(knowledge, "os", SimpleNamespace(name="nt", path=os.path))
    target = root / "logs" / "index"
    storage = knowledge._storage_path(target)
    assert storage.isascii() and Path(storage).resolve() == target.resolve()
    assert knowledge._storage_path(root / "索引") == str(root / "索引")
    assert knowledge._storage_path("data/chroma") == "data/chroma"
