"""End-to-end store and tool checks without loading a model or contacting a provider."""

from unittest.mock import AsyncMock, Mock

import pytest

from echomind.config import Settings
from echomind.retrieval.encoders.reranker import BgeReranker, batches, cross_rank, select_sources
from echomind.retrieval.knowledge_base import Candidates, KnowledgeBase
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager
from tests.session import session


def hit(key, text, score=0.5):
    return dict(id=key, title="", content=text, chunk=0, score=score)


@pytest.mark.parametrize("device,cap,tokens", [("cuda", 32, 4096), ("cpu", 8, 3072)])
def test_reranker_batches_use_padded_token_budget_and_keep_each_index(device, cap, tokens):
    lengths = [384, 2, 25, 12, 320, 178, 231] * 8
    groups = list(batches(lengths, device))
    assert [i for block in groups for i in block] == sorted(
        range(len(lengths)), key=lengths.__getitem__
    )
    for block in groups:
        assert len(block) <= cap
        assert max(lengths[i] for i in block) * len(block) <= tokens
    assert list(batches([], device)) == []
    assert len(list(batches([32] * 30, device))) == (1 if device == "cuda" else 4)
    assert len(list(batches([384] * 30, device))) == 4
    assert len(list(batches([32] * 29 + [129], device))) == 4
    with pytest.raises(ValueError):
        list(batches([385], device))


def test_cross_score_can_change_first_hit_without_mutating_evidence():
    hits = [hit("a", "alpha", 1), hit("b", "beta", 0.1), hit("c", "gamma", 0)]
    ranked = cross_rank(hits, [-1, 3, 3])
    assert [d["id"] for d in ranked] == ["b", "c", "a"]
    assert hits[0]["score"] == 1
    assert [d["content"] for d in ranked] == ["beta", "gamma", "alpha"]
    assert all(0 <= d["score"] <= 1 for d in ranked)
    assert cross_rank(hits, [0, 0, 0], prior=0)[0]["id"] == "a"
    for scores in ([1], [0, 1, 2, 3], [0, float("nan"), 1], [0, float("inf"), 1]):
        with pytest.raises(ValueError):
            cross_rank(hits, scores)


def test_source_budget_preserves_required_coverage_and_backfills():
    hits = [
        hit("a", "发票服务"),
        hit("b", "电子发票说明"),
        hit("c", "海外配送"),
        hit("d", "其他服务"),
    ]
    parents = dict.fromkeys(("a", "b", "c"), "article")
    assert select_sources("发票和海外配送", hits, parents, 2) == [hits[0], hits[2]]
    assert select_sources("发票", hits, parents, 2) == [hits[0], hits[3]]
    assert select_sources("发票", hits, parents, 4) == [hits[0], hits[3], hits[1], hits[2]]
    assert select_sources("发票", hits, {}, 2) == hits[:2]


def test_reranker_only_sees_eligible_chunks_with_fixed_depth_and_error_fallback(monkeypatch):
    kb = object.__new__(KnowledgeBase)
    kb.fusion = "balanced"
    kb._calibrated = False
    docs = {str(i): hit(str(i), "water") for i in range(100)}
    scores = {key: 100 - i for i, key in enumerate(docs)}
    pool = Candidates(scores, {}, docs, set())
    monkeypatch.setattr(kb, "candidate_sets", lambda *args: [pool])
    kb.reranker = None
    before = kb.search("water", 3)
    kb.reranker = Mock()
    kb.reranker.score.return_value = [-5] * 9 + [5]
    assert kb.search("water", 3)[0]["id"] == "9"
    assert len(kb.reranker.score.call_args.args[1]) == 10
    kb.reranker.score.side_effect = TimeoutError()
    assert kb.search("water", 3) == before
    assert len(kb.search("water", 999)) == 20
    assert len(kb.reranker.score.call_args.args[1]) == 60
    kb.reranker.score.side_effect = None
    kb.reranker.score.return_value = [float("nan")] * 10
    assert kb.search("water", 3) == before


async def test_new_sources_are_not_collapsed_by_title_and_filters_run_before_scoring(demo):
    _, runtime = demo
    model = Mock()
    model.score.side_effect = lambda query, items: [0.0] * len(items)
    kb = KnowledgeBase(client=runtime.kb.client, local=True, reranker=model)
    try:
        assert kb.calibrated_corpus()
        assert kb.search("退款政策和配送时间", 3) == runtime.kb.search("退款政策和配送时间", 3)
        assert kb.search("支持海外配送吗", 3) == []
        model.score.assert_not_called()
        common = "服务指南"
        kb.add_documents(
            [
                {"title": common, "content": "延迟处理专线。" * 100},
                {"title": common, "content": "延迟处理进度。" * 100},
                {"title": "地区政策", "content": "支持境外邮寄和海外配送"},
            ]
        )
        assert not kb.calibrated_corpus()
        assert [row["title"] for row in kb.search("海外配送", 3)] == ["地区政策"]
        model.score.assert_not_called()
        hits = kb.search("延迟处理", 2)
        assert len(hits) == 2 and len({row["id"] for row in hits}) == 2
        assert any("进度" in row["content"] for row in hits)
        assert any("专线" in row["content"] for row in hits)
        assert all("source_id" not in row for row in hits)
        assert model.score.call_count == 1
    finally:
        kb.close()


async def test_optional_reranker_uses_configuration_and_public_search_endpoint(
    tmp_path, monkeypatch
):
    ranker = Mock()
    ranker.score.side_effect = lambda q, hits: [1.0] * len(hits)
    create = Mock(return_value=ranker)
    monkeypatch.setattr("echomind.retrieval.encoders.reranker.BgeReranker", create)
    monkeypatch.setenv("ECHOMIND_KNOWLEDGE_RERANKER_DIR", str(tmp_path))
    settings = Settings.from_env().model_copy(update={"data_dir": tmp_path})
    async with session(settings) as (http, runtime):
        assert runtime.kb.calibrated_corpus()
        assert not runtime.settings.adaptive_retrieval
        await runtime.ingest([{"title": "退换操作", "content": "退款政策和配送时间请联系专员"}])
        assert not runtime.kb.calibrated_corpus()
        response = await http.post("/search", params={"query": "退款政策和配送时间"})
        response.raise_for_status()
        assert ranker.score.call_count == 1
        assert response.json()["reranked"]
        create.assert_called_once_with(tmp_path, device="cpu")


async def test_score_once_after_original_filter_and_never_reuse_pools_as_answers(demo):
    _, runtime = demo
    kb = runtime.kb
    kb.reranker = Mock()
    kb.reranker.score.side_effect = lambda q, items: [1.0] * len(items)
    kb.add_documents(
        [{"title": f"发票流程 {i}", "content": f"关于发票的条款 {i}"} for i in range(24)]
    )
    tools = ToolManager("", client=object())
    tool = knowledge_tool(kb)
    tools.register(tool)
    tools.rewrite_query = AsyncMock(return_value=["发票", "发票流程", "配送时间"])
    tools._rerank = AsyncMock(side_effect=AssertionError("no extra model request"))
    result = await tools.search_with_rewrite(tool.name, "发票", top_k=3)
    assert result.success and result.reranked and len(result.data) == 3
    query, hits = kb.reranker.score.call_args.args
    assert query == "发票" and len(hits) == 10
    assert len({h["id"] for h in hits}) == 10
    assert all("发票" in h["title"] + h["content"] for h in hits)
    assert kb.reranker.score.call_count == 1
    tools._rerank.assert_not_awaited()
    params = {"query": "发票", "top_k": 3}
    pool = await tools.call(tool.name, params, candidate_pool=True)
    assert pool.cached and len(pool.data) == 10
    direct = await tools.call(tool.name, params)
    assert not direct.cached and len(direct.data) == 3
    assert direct.data == result.data
    assert (await tools.call(tool.name, params)).cached
    kb.reranker.score.side_effect = TimeoutError("busy")
    fallback = await tools.search_with_rewrite(tool.name, "发票", top_k=3)
    assert fallback.success and not fallback.reranked and fallback.data == pool.data[:3]
    tools._rerank.assert_not_awaited()
    tool.allowed_roles = frozenset({"admin"})
    assert not (
        await tools.call(tool.name, params, candidate_pool=True, caller_role="admin")
    ).success
    assert not (await tools.search_with_rewrite(tool.name, "发票", 3)).success


def test_calibrated_auto_can_still_use_shortcuts_but_not_forced_adaptive(tmp_path):
    settings = Settings().model_copy(
        update={
            "mode": "live",
            "provider": "openai",
            "knowledge_reranker_dir": tmp_path,
        }
    )
    assert settings.adaptive_retrieval
    assert not settings.model_copy(update={"retrieval_routing": "adaptive"}).adaptive_retrieval


def test_reject_wrong_weights_before_importing_inference_library(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="config.json"):
        BgeReranker(tmp_path)
    with pytest.raises(ValueError):
        Settings(knowledge_reranker_device="unknown")
