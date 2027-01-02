"""A filtered HNSW shortfall must not look like an owner's empty history."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from echomind.memory.episode_fallback import exact_owner_neighbors, unfilled_neighbors
from echomind.memory.episode_links import MAX_MATCHES
from echomind.memory.episode_ranking import POOL
from tests.provider import OWNER, live_settings, token
from tests.session import session

GAP = "Cannot return the results in a contigious 2D array. Probably ef or M is too small"
ASK = "我之前说过的常用图案是什么？"


def store():
    data = {
        "documents": ["我的图案是浮云。", "我的图案是松针。"],
        "metadatas": [
            {"user_id": "alice", "window_us": n, "window_day": "2026-07-02"} for n in [12, 24]
        ],
        "embeddings": [[0.8, 0.3], [5, 0]],
    }
    return SimpleNamespace(
        metadata=None, get=Mock(return_value=data), _embedding_function=Mock(return_value=[[1, 0]])
    )


@pytest.mark.parametrize("metric,first", [("l2", 12), ("cosine", 24)])
def test_same_owner_bounds_and_distance_as_the_configured_collection(metric, first):
    col = store()
    col.metadata = {"hnsw:space": metric}
    episodes = exact_owner_neighbors(col, "alice", ASK)
    assert episodes[0].order == first and len(episodes) == 2
    col.get.assert_called_once_with(
        where={"user_id": "alice"},
        limit=MAX_MATCHES + 1,
        include=["documents", "metadatas", "embeddings"],
    )
    col._embedding_function.assert_called_once_with(input=[ASK])
    assert unfilled_neighbors(RuntimeError(GAP.replace("contigious", "contiguous")))


def test_sort_before_truncation_and_do_not_estimate_from_a_partial_partition():
    col = store()
    data = col.get.return_value
    data.update(
        documents=[str(i) for i in range(MAX_MATCHES)],
        metadatas=[{"user_id": "alice"}] * MAX_MATCHES,
        embeddings=[[i, 0] for i in range(MAX_MATCHES)],
    )
    col._embedding_function.return_value = [[MAX_MATCHES, 0]]
    results = exact_owner_neighbors(col, "alice", ASK)
    assert [int(r.text) for r in results] == list(reversed(range(MAX_MATCHES)))[:POOL]
    data["documents"].append("one too many")
    with pytest.raises(ValueError):
        exact_owner_neighbors(col, "alice", ASK)
    assert col._embedding_function.call_count == 1


@pytest.mark.parametrize(
    "case",
    [
        "unauthenticated",
        "guest",
        "unowned",
        "foreign",
        "missing_row",
        "empty",
        "missing_vector",
        "dimension",
        "nan",
        "unavailable",
        "ip",
        "zero",
    ],
)
def test_never_rank_incomplete_or_unowned_rows(case):
    col = store()
    data = col.get.return_value
    owner = "alice"
    if case == "unauthenticated":
        owner = ""
    elif case == "guest":
        owner = "guest:1"
    elif case == "unowned":
        data["metadatas"][0] = {}
    elif case == "foreign":
        data["metadatas"][0]["user_id"] = "bob"
    elif case == "missing_row":
        data["metadatas"].pop()
    elif case == "empty":
        data["documents"] = []
    elif case == "missing_vector":
        data["embeddings"].pop()
    elif case == "dimension":
        col._embedding_function.return_value = [[0, 1, 0]]
    elif case == "nan":
        data["embeddings"][0][1] = np.nan
    elif case == "unavailable":
        col._embedding_function = None
    elif case == "ip":
        col.metadata = {"hnsw:space": "ip"}
    else:
        col.metadata = {"hnsw:space": "cosine"}
        data["embeddings"][1] = [0, 0]
    with pytest.raises(ValueError):
        exact_owner_neighbors(col, owner, ASK)
    if case in {"unauthenticated", "guest"}:
        col.get.assert_not_called()
    if case in {"unowned", "foreign", "missing_row"}:
        col._embedding_function.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    ["permission", "timeout", "other", "bad_metadata", "overflow", "get_failure", "get_timeout"],
)
async def test_failed_private_read_does_not_claim_absence_or_call_model(
    tmp_path, monkeypatch, local_embeddings, reason, caplog
):
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock()))
    async with session(live_settings(tmp_path), client) as (http, rt):
        col = rt.memory._episodic
        errors = {
            "permission": PermissionError("secret-detail"),
            "timeout": TimeoutError("secret-detail"),
            "other": RuntimeError("secret-detail"),
        }
        fetch = store().get
        if reason == "bad_metadata":
            fetch.return_value["metadatas"][1]["user_id"] = "bob"
        if reason == "overflow":
            fetch.return_value["documents"] = ["secret-detail"] * (MAX_MATCHES + 1)
        if reason == "get_failure":
            fetch.side_effect = RuntimeError("secret-detail")
        if reason == "get_timeout":
            fetch.side_effect = asyncio.TimeoutError("secret-detail")
        monkeypatch.setattr(col, "query", Mock(side_effect=errors.get(reason, RuntimeError(GAP))))
        monkeypatch.setattr(col, "get", fetch)
        data = (
            (await http.post("/chat", headers=token(OWNER), json={"message": ASK}))
            .raise_for_status()
            .json()
        )
        assert data["degraded"] and not data["escalated"] and not data["ticket_id"]
        assert data["trace"] == ["intent", "memory_recall", "memory_store_unavailable"]
        assert "暂时无法核对" in data["response"] and "不清楚" not in data["response"]
        assert "secret-detail" not in caplog.text
        assert fetch.call_count == int(reason not in errors)
        client.messages.create.assert_not_awaited()


async def test_real_collection_recovers_from_graph_failure_and_still_verifies_quote(
    tmp_path, local_embeddings, monkeypatch
):
    create = AsyncMock(return_value=SimpleNamespace(content=['{"index":0,"value":"松针"}']))
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    async with session(live_settings(tmp_path), client) as (http, rt):
        col = rt.memory._episodic
        col.add(
            ids=["a", "b", "c"],
            documents=["我的常用图案是松针。", "我的常用图案是椰树。", "我的密码是秘密。"],
            metadatas=[{"user_id": u} for u in ["alice", "bob", "alice"]],
        )
        get = Mock(wraps=col.get)
        monkeypatch.setattr(col, "get", get)
        monkeypatch.setattr(col, "query", Mock(side_effect=RuntimeError(GAP)))
        row = (
            (await http.post("/chat", headers=token(OWNER), json={"message": ASK}))
            .raise_for_status()
            .json()
        )
        assert not row["degraded"] and row["response"] == "松针" and not row["ticket_id"]
        assert row["trace"] == ["intent", "memory_recall", "memory_supported"]
        assert get.call_count == 1 and get.call_args.kwargs["where"] == {"user_id": "alice"}
        sent = json.dumps(create.call_args.kwargs, ensure_ascii=False)
        assert "松针" in sent and "椰树" not in sent and "秘密" not in sent
        assert "tools" not in create.call_args.kwargs


@pytest.mark.parametrize("scenario", ["guest", "business", "empty", "semantic"])
async def test_no_secondary_read_for_an_empty_result_or_unrelated_request(
    demo, monkeypatch, scenario
):
    _, rt = demo
    col = rt.memory._episodic
    owner = "guest:temp" if scenario == "guest" else "alice"
    question = "我之前说的包裹多久送到？" if scenario == "business" else ASK
    if scenario == "semantic":
        rt.memory.memory_retrieval = "semantic"
    dense = Mock(return_value={"documents": [[]], "metadatas": [[]]})
    if scenario != "empty":
        dense.side_effect = RuntimeError(GAP)
    get = Mock()
    monkeypatch.setattr(col, "query", dense)
    monkeypatch.setattr(col, "get", get)
    ctx = await rt.memory.get_context(owner, "t", question)
    assert ctx.relevant_history == [] and not ctx.history_unavailable
    get.assert_not_called()
