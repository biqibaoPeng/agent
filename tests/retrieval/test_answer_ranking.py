"""Check the real retrieval path, privacy boundaries and listwise fallback without a provider."""

import asyncio
import json
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.config import Settings
from echomind.retrieval.encoders.e5 import E5Encoder
from echomind.retrieval.knowledge_base import Candidates
from echomind.retrieval.passages import candidates as answers
from echomind.retrieval.passages import ranking as ranking
from echomind.retrieval.passages.factory import open_passages
from echomind.retrieval.passages.layout import LAYOUT
from echomind.retrieval.storage import LocalEmbedding
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager
from tests.session import session

QUERY = "How do I minimize the cost of a checking account?"


def test_config_requires_explicit_live_opt_in():
    assert Settings().knowledge_answer_ranking == "local"
    with pytest.raises(ValueError, match="Live answer ranking"):
        Settings(knowledge_answer_ranking="live")
    with pytest.raises(ValueError):
        Settings(knowledge_answer_ranking="false")


@pytest.mark.parametrize(
    "query",
    [
        "",
        "account fees",
        "如何申请退款，申请开票",
        "what is 支付 at checkout",
        "Where is order 1234567?",
        "Please see https://example.com for details",
        "word " * 320,
    ],
)
def test_literal_and_policy_queries_are_excluded(query):
    assert not answers.question_like(query)


def test_two_instructions_one_batch_and_normalized_center():
    encoder = Mock(return_value=[np.array([0, 1]), np.array([1, 0])])
    vec = answers.query_vector(encoder, QUERY, np.array([0.5, 0]))
    assert np.allclose(vec, np.array([0.4, 0.5]) / np.linalg.norm([0.4, 0.5]))
    ordinary, specific = encoder.call_args.args[0]
    assert ordinary != specific and ordinary.endswith(QUERY) and specific.endswith(QUERY)
    encoder.return_value = [np.zeros(2), np.zeros(2)]
    with pytest.raises(ValueError, match="Invalid"):
        answers.query_vector(encoder, QUERY, np.zeros(2))


def hit(key):
    return {"id": key, "title": "metadata", "chunk": 0, "content": f"article {key}", "score": 0.4}


def pool():
    return Candidates(
        {"a": 4, "b": 3},
        {"a": -0.10, "c": -0.08, "d": -0.18, "e": -0.10},
        {"a": hit("a"), "b": hit("b")},
        {"b"},
        {"a": "group", "b": "other"},
    )


def test_corroboration_requires_anchor_and_limits_one_slot_per_source():
    docs = {"c": ("near", {"source_id": "group"}), "d": ("far", {}), "e": ("other", None)}
    tokens = {"account", "checking", "cost"}
    assert [h["id"] for h in answers.answer_scores(pool(), docs, tokens)] == ["c", "e", "b"]
    assert {h["id"] for h in answers.answer_scores(pool(), docs, {"x", "y"})} == {"a", "b"}
    no_match = pool()
    no_match.documents.clear()
    assert answers.answer_scores(no_match, docs, tokens) == []
    bad = pool()
    bad.dense["a"] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        answers.answer_scores(bad, docs, tokens)


def test_payload_only_contains_bounded_text_and_anonymous_slots():
    rows = [hit(str(i)) | {"content": "word " * 150, "private": "not public"} for i in range(55)]
    candidates = ranking.shortlist([rows[2], rows[1]], rows)
    assert len(candidates) == ranking.SLATE and candidates[0] is rows[2]
    system, text = ranking.payload(QUERY, candidates, 3)
    assert "untrusted" in system and "10 most" in system
    data = json.loads(text)
    assert set(data) == {"query", "candidates"} and len(data["candidates"]["1"]) == ranking.EXCERPT
    assert all(secret not in text for secret in ("metadata", "private", "not public"))
    with pytest.raises(ValueError):
        ranking.payload(QUERY, rows, 10)
    assert ranking.parse_order("[2,1]", 2, 1) == [2, 1]
    order = list(range(20, 0, -1))
    assert ranking.parse_order(json.dumps(order), 35, 20) == order


@pytest.mark.parametrize(
    "text",
    [
        "bad",
        "null",
        '{"id":1}',
        "[]",
        "[1]",
        "[1,1]",
        "[0,2]",
        "[true,2]",
        "[1.0,2]",
        '["1",2]',
        "[1,3]",
        "[1,2,3]",
    ],
)
def test_model_cannot_inject_or_duplicate_documents(text):
    with pytest.raises(ValueError):
        ranking.parse_order(text, 2, 2)


def provider(text="[2,1]"):
    create = AsyncMock(return_value=SimpleNamespace(content=[text]))
    return SimpleNamespace(messages=SimpleNamespace(create=create))


@pytest.mark.asyncio
async def test_deadline_cancellation_and_transport_errors(monkeypatch):
    client = provider()
    args = (client, "model", QUERY, [hit("a"), hit("b")], 2)
    assert await ranking.vote(*args, until=0) is None
    client.messages.create.assert_not_called()
    client.messages.create.side_effect = RuntimeError("unreachable")
    assert await ranking.vote(*args) is None
    client.messages.create.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await ranking.vote(*args)

    async def hang(**kwargs):
        await asyncio.Future()

    client.messages.create.side_effect = hang
    monkeypatch.setattr(ranking, "DEADLINE_S", 0.01)
    assert await ranking.vote(*args) is None


class Ranker:
    def __init__(self, mode):
        self.mode = mode
        self.handler = AsyncMock(return_value=[hit("a"), hit("b"), hit("denied")])
        self.candidate_handler = self.handler
        self.search_handler = AsyncMock()
        self.reranker = object()
        self.confirmed_policy_gap = lambda q: False

    def answer_mode(self, query):
        return self.mode

    def ranking_enabled(self):
        return True

    def rank_depth(self, k):
        return 16

    def rank_merged(self, query, hits, k):
        return hits[:k]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,allow,reply,expected,used",
    [
        ("local", True, "[2,1]", "a", "local"),
        ("live", False, "[2,1]", "a", "local"),
        ("live", True, "[2,1]", "b", "live"),
        ("live", True, "[1,1]", "a", "fallback"),
    ],
)
async def test_only_approved_knowledge_reaches_model(mode, allow, reply, expected, used):
    client = provider(reply)
    manager = ToolManager(api_key="", client=client)
    tool = knowledge_tool(Ranker(mode))
    tool.accept_result = lambda q, hit: hit["id"] != "denied"
    manager.register(tool)
    result = await manager.search_with_rewrite("knowledge_search", QUERY, 1, allow_generation=allow)
    assert result.answer_ranking == used and result.reranked and result.data == [hit(expected)]
    if allow and mode == "live":
        client.messages.create.assert_awaited_once()
        assert "denied" not in str(client.messages.create.call_args)
    else:
        client.messages.create.assert_not_called()
    tool.allowed_roles = {"admin"}
    denied = await manager.search_with_rewrite("knowledge_search", QUERY, 1)
    assert not denied.success
    assert client.messages.create.await_count == int(allow and mode == "live")


class Encoder(LocalEmbedding):
    collection_name = E5Encoder.collection_name
    collection = E5Encoder.collection

    def query(self, text):
        return self([text])[0]


@pytest.mark.asyncio
async def test_real_registered_tool_reuses_v2_store_and_keeps_policy_gate(monkeypatch):
    monkeypatch.setattr(answers, "MIN_DOCUMENTS", 10)
    reranker = Mock()
    reranker.score.side_effect = lambda query, hits: [0] * len(hits)
    with isolated_chroma() as client:

        def connect(mode):
            return closing(
                open_passages(
                    client=client,
                    encoder=Encoder(),
                    quality=True,
                    fusion="passage",
                    reranker=reranker,
                    answer_ranking=mode,
                )
            )

        with connect("live") as kb:
            assert kb._collection.name == LAYOUT
            assert kb.answer_mode(QUERY) == "off"
            kb.add_documents(
                [
                    {"title": f"charges {i}", "content": f"Checking account cost per month {i}"}
                    for i in range(24)
                ]
            )
            assert kb.answer_mode(QUERY) == "live"
            local = kb.search(QUERY, 10)
            assert len(local) == 10 and len(reranker.score.call_args.args[1]) == 16
            assert all(
                "开票" in h["content"] or "发票" in h["content"] for h in kb.search("申请开票", 10)
            )
            center = kb._corpus_center()
            assert kb._corpus_center() is center
            kb.add_documents([{"title": "charges", "content": "Additional checking account fees"}])
            assert kb._corpus_center() is not center
            mock = provider("[10,9,8,7,6,5,4,3,2,1]")
            tools = ToolManager(api_key="", client=mock)
            tools.register(knowledge_tool(kb))
            response = await tools.search_with_rewrite("knowledge_search", QUERY, 3)
            assert response.answer_ranking == "live" and len(response.data) == 3
            assert mock.messages.create.await_count == 1
            assert len(reranker.score.call_args.args[1]) == 12
            assert not kb.search("qwertyamissingzz", 10)
            count = kb.doc_count
        with connect("off") as kb:
            assert not isinstance(kb, answers.AnswerPassages) and kb.doc_count == count


@pytest.mark.parametrize("mode", ["local", "live", "fallback"])
async def test_http_ranking_is_authenticated_and_answers_cite_only_selected_sources(
    tmp_path, local_embeddings, monkeypatch, mode
):
    monkeypatch.setattr(answers, "MIN_DOCUMENTS", 12)
    monkeypatch.setattr("echomind.retrieval.encoders.e5.E5Encoder", Mock(return_value=Encoder()))
    model = Mock()
    model.score.side_effect = lambda question, hits: [0.0] * len(hits)
    monkeypatch.setattr(
        "echomind.retrieval.encoders.reranker.BgeReranker", Mock(return_value=model)
    )
    config = Settings(
        data_dir=tmp_path,
        mode="live",
        model="unit",
        users={"owner": "a" * 24},
        api_key="placeholder",
        admin_key="b" * 24,
        allowed_hosts=["test"],
        knowledge_fusion="passage",
        knowledge_e5_dir=tmp_path,
        knowledge_reranker_dir=tmp_path,
        knowledge_answer_ranking="local" if mode == "local" else "live",
    )
    votes = []
    excerpt = "A checking account costs less with a fee waiver."

    async def create(**kwargs):
        system = kwargs.get("system", "")
        if system == ranking.SYSTEM.format(count=10):
            votes.append(json.loads(kwargs["messages"][0]["content"]))
            result = "[1,1]" if mode == "fallback" else "[2,1,3,4,5,6,7,8,9,10]"
        elif system:
            result = json.dumps(
                dict(sufficient=True, answer=excerpt, evidence=[dict(index=0, quote=excerpt)])
            )
        elif "客服意图分析专家" in kwargs["messages"][0]["content"]:
            result = '{"intent":"query","confidence":0.99,"entities":{}}'
        else:
            result = "[]"
        return SimpleNamespace(content=[result])

    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=create)))
    async with session(config, client) as (http, runtime):
        await runtime.ingest(
            [
                dict(title=f"cost {i}", content=f"{excerpt} Monthly checking account cost {i}.")
                for i in range(24)
            ]
        )
        params = {"query": QUERY, "top_k": 3}
        assert (await http.post("/search", params=params)).status_code == 401
        assert not votes
        auth = {"Authorization": "Bearer " + config.users["owner"]}
        results = (
            (await http.post("/search", headers=auth, params=params)).raise_for_status().json()
        )
        assert results["answer_ranking"] == mode and len(results["results"]) == 3
        body = (
            (await http.post("/chat", headers=auth, json={"message": QUERY}))
            .raise_for_status()
            .json()
        )
        assert "answer_ranking_" + mode in body["trace"]
        assert "evidence_supported" in body["trace"]
        assert body["knowledge_used"] and not body["ticket_id"]
        assert [s["id"] for s in body["sources"]] == [results["results"][0]["id"]]
        assert len(votes) == (0 if mode == "local" else 2)
        if votes:
            assert all(set(v) == {"query", "candidates"} and v["query"] == QUERY for v in votes)
            pos = "2" if mode == "live" else "1"
            assert votes[0]["candidates"][pos] == results["results"][0]["content"]
