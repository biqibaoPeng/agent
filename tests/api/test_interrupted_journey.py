"""Protect the boundary between a timed-out turn and the next successful archive."""

import asyncio

import pytest
from fakeredis.aioredis import FakeRedis

from benchmarks.memory import verify_memory_reliability as evidence


def test_both_live_journeys_are_kept_with_the_same_configuration():
    result = evidence.journeys(evidence.load("reliability_service"))
    first, repeat = result["first"], result["repeat"]
    assert first["failed_turns"] == ["followup", "delivery", "tracking", "parcel", "mixed", "owner"]
    assert first["failed_checks"] == ["memory", "usage"]
    assert first["http_504"] == ["tracking"]
    assert (first["completed"], first["requests"]) == (18, 25)
    assert not first["passed"] and not first["archive_stored"]
    assert repeat["passed"] and repeat["archive_stored"]
    assert not repeat["failed_turns"] and not repeat["failed_checks"]
    assert repeat["completed"] == repeat["requests"] == 29
    assert first["turns"] == repeat["turns"] == 14


def test_journey_comparison_rejects_different_model_or_code():
    data = evidence.load("reliability_service")
    for key in ("code", "model"):
        with pytest.raises(ValueError, match="Journey source"):
            evidence.journeys({**data, key: "other"})


async def test_timeout_before_answer_does_not_advance_the_archive_window(demo, monkeypatch):
    http, rt = demo
    mem = rt.memory
    owner, conv = "alice", "archive-boundary"
    mem._redis = FakeRedis(decode_responses=True)
    note = "我的笔记主题颜色是云青色。"
    await mem.add_turn(owner, conv, note, "收到。")
    for i in range(5):
        await mem.add_turn(owner, conv, f"第{i}条提问", f"第{i}条回答")
    key = mem._wm_key(owner, conv)
    assert await mem._redis.llen(key) == 12

    cancelled = asyncio.Event()

    async def pending(_):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def send(message):
        return await http.post(
            "/chat", json={"message": message, "user_id": owner, "conv_id": conv}
        )

    with monkeypatch.context() as isolated:
        isolated.setattr(
            rt.chat, "settings", rt.chat.settings.model_copy(update={"chat_timeout": 0.5})
        )
        isolated.setattr(rt.chat.pipeline, "run", pending)
        assert (await send("未完成的请求")).status_code == 504
        assert cancelled.is_set()

    assert await mem._redis.llen(key) == 12
    assert (await send("退款审核要多久？")).status_code == 200
    assert await mem._redis.llen(key) == 14
    before = await mem.get_context(owner, "fresh", "笔记主题颜色")
    assert not before.relevant_history
    assert not await mem._redis.get(key + ":summary")
    assert (await send("普通配送需要多久？")).status_code == 200
    assert await mem._redis.llen(key) == mem.KEEP
    assert 0 < await mem._redis.ttl(key + ":summary") <= mem.TTL
    current = await mem.get_context(owner, conv)
    assert note in current.summary
    assert "未完成的请求" not in current.summary + "".join(
        m.content for m in current.recent_messages
    )
    fresh = await mem.get_context(owner, "fresh", "笔记主题颜色")
    assert len(fresh.relevant_history) == 1 and note in fresh.relevant_history[0]
    assert not (await mem.get_context("bob", "fresh", "笔记主题颜色")).relevant_history
