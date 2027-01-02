"""Exact multi-field questions are resolved only from the caller's own records."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from echomind.memory.episode_links import MAX_MATCHES
from echomind.memory.episode_ranking import Episode
from echomind.memory.episode_subjects import (
    exact_history,
    linked_target,
    requested_path,
    subject_metadata,
)
from tests.provider import OWNER, live_settings, token
from tests.session import session

Q = "我上次提到的志愿小组的集合时间是几点？"
A = Episode("我的志愿小组是灯塔组。", 2, "2026-01-01")
B = Episode("灯塔组的集合时间是上午八点。", 4, "2026-01-03")


@pytest.mark.parametrize(
    "q",
    [
        "我上次说的志愿小组的例会是星期几？",
        "我提过的志愿小组的例会是周几？",
        "我上次提到的志愿小组的例会是礼拜几？",
        "之前我说的志愿小组的例会是哪天",
        "我之前提过的志愿小组的例会在何时",
    ],
)
def test_weekday_field_recall(q):
    assert requested_path(q) == ("志愿小组", "例会")


@pytest.mark.parametrize(
    "q",
    [
        Q.replace("上次", "2026年1月2日"),
        Q.replace("上次", "最初"),
        Q.replace("上次", "朋友上次"),
        Q.replace("集合时间", "注册密码"),
        Q.replace("集合时间", "配送政策"),
        Q.replace("集合时间", "助教的课程的上课时间"),
        Q.replace("集合时间", "集合时间以及地点"),
        Q.replace("志愿小组的", ""),
        Q + "帮我设置提醒。",
        Q + "实际还在营业吗？",
        "志愿小组的集合时间是几点？",
        "我之前提过的志愿小组的集合时间是几点，替我改成周日。",
    ],
)
def test_ambiguous_time_or_another_person_never_gets_exact_lookup(q):
    assert requested_path(q) == ()


def test_newest_root_and_attribute_ignore_incoming_edges_and_older_records():
    earlier = Episode("我的志愿小组是潮声组。", 1, "2025-12-18")
    older = Episode("灯塔组的集合时间是上午七点。", 3, "2026-01-02")
    data = [
        A,
        B,
        earlier,
        older,
        Episode("小林的集合时间是午后一点。", 9),
        Episode("灯塔组的离开时间是正午。", 6),
    ]
    for sequence in (data, list(reversed(data))):
        lookup = Mock(return_value=sequence)
        assert exact_history(requested_path(Q), lookup) == [A, B]
        assert [c.args[0] for c in lookup.call_args_list] == ["志愿小组", "灯塔组"]
    assert linked_target(Q, [A.display(), B.display()]) == (1, "上午八点")


@pytest.mark.parametrize(
    "values",
    [
        [A],
        [B],
        [A, Episode(B.text)],
        [A, Episode("灯塔组的报名时间是正午。", 5)],
        [A, Episode("灯塔组的集合时间是密码。", 5)],
        [A, B, Episode("灯塔组的集合时间是晚上七点。", 4)],
        [A, B, Episode("我的志愿小组是秋天组。", 2)],
        [A, B, Episode("我的志愿小组是星光组。", 8)],
        [A, Episode("我的志愿小组是志愿小组。", 3), B],
        [A] * MAX_MATCHES + [B],
    ],
)
def test_never_finish_ambiguous_or_truncated_path(values):
    assert exact_history(requested_path(Q), lambda _: values) == []


@pytest.mark.parametrize("state", ["empty", "other", "complete", "wrong_quote", "old_schema"])
async def test_api_exact_read_without_dense_anchor(tmp_path, local_embeddings, monkeypatch, state):
    content = (
        '{"index":0,"value":"灯塔组"}'
        if state == "wrong_quote"
        else '{"index":1,"value":"上午八点"}'
    )
    create = AsyncMock(return_value=SimpleNamespace(content=[content]))
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    config = live_settings(tmp_path).model_copy(update={"memory_links": True})
    async with session(config, client) as (http, rt):
        col = rt.memory._episodic
        for e in [A] if state == "empty" else [A, B]:
            user = "bob" if state == "other" and e is B else "alice"
            meta = dict(window_us=e.order, window_day=e.day, user_id=user, conv_id="old")
            if state != "old_schema":
                meta.update(subject_metadata(user, e.text))
            col.add(ids=[str(e.order)], documents=[e.text], metadatas=[meta])
        dense = Mock(side_effect=AssertionError("explicit reads do not use a graph neighbor"))
        monkeypatch.setattr(col, "query", dense)
        res = await http.post(
            "/chat", headers=token(OWNER), json={"message": Q, "conv_id": "fresh"}
        )
        row = res.raise_for_status().json()
        dense.assert_not_called()
        assert not row["ticket_id"] and not row["sources"] and not row["escalated"]
        if state in ("empty", "other"):
            create.assert_not_awaited()
            assert row["response"] == "不清楚" and not row["degraded"]
            assert row["trace"] == [
                "intent",
                "memory_recall",
                "memory_missing_path",
                "memory_insufficient",
            ]
        else:
            create.assert_awaited_once()
            if state == "wrong_quote":
                assert row["response"] == "不清楚" and row["degraded"]
            else:
                assert row["response"] == "上午八点" and not row["degraded"]


async def test_lookup_failure_uses_the_temporal_fallback_once(demo, monkeypatch):
    _, rt = demo
    manager = rt.memory
    monkeypatch.setattr(manager, "_explicit_paths", True)
    join = Mock(side_effect=asyncio.TimeoutError)
    monkeypatch.setattr(manager, "_linked_history", join)
    dense = Mock(
        return_value={
            "documents": [[A.text]],
            "metadatas": [[dict(user_id="alice", window_day=A.day, window_us=A.order)]],
        }
    )
    monkeypatch.setattr(manager._episodic, "query", dense)
    assert await manager._search_episodic("alice", Q, links=True) == [A.display()]
    join.assert_called_once()
    dense.assert_called_once()
