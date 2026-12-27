"""Redis write safety is independent of generation order and storage availability."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from redis.exceptions import WatchError

from memory.conversation_memory import MemoryManager
from scripts.check_memory_writes import measure, score


async def test_stale_and_fresh_windows_agree_under_both_worker_orders():
    outcome = score(await measure())
    assert outcome == {"passed": 16, "total": 16, "missing_turns": 0}


@pytest.fixture
async def pair(demo):
    _, runtime = demo
    first = runtime.memory
    other = MemoryManager(chroma=first._chroma, local=True)
    server = FakeServer()
    first._redis = FakeRedis(server=server, decode_responses=True)
    other._redis = FakeRedis(server=server, decode_responses=True)
    try:
        yield first, other
    finally:
        await other.close()


async def seed(manager, n=7):
    for i in range(n):
        assert not await manager.add_turn("me", "thread", f"Q{i}", f"A{i}")


async def test_racing_compactions_only_publish_the_committed_window(pair, monkeypatch):
    a, b = pair
    await seed(a)
    started, release = asyncio.Event(), asyncio.Event()
    original = a._summarize

    async def blocked(older):
        started.set()
        await release.wait()
        return await original(older)

    monkeypatch.setattr(a, "_summarize", blocked)
    blocked_archive = AsyncMock()
    monkeypatch.setattr(a, "_archive", blocked_archive)
    task = asyncio.create_task(a.add_turn("me", "thread", "slow", "A"))
    await asyncio.wait_for(started.wait(), 5)
    try:
        assert not await b.add_turn("me", "thread", "fast", "B")
    finally:
        release.set()
    assert not await task
    blocked_archive.assert_not_awaited()
    view = await a.get_context("me", "thread", "Q0")
    assert [m.content for m in view.recent_messages[::2]] == ["Q5", "Q6", "fast", "slow"]
    assert view.summary.count("user: Q0") == 1
    assert len(view.relevant_history) == 1
    assert "Q0" in view.relevant_history[0]
    assert not (await b.get_context("foreign", "thread", "Q0")).relevant_history


async def test_append_during_summary_reuses_prefix_and_preserves_new_tail(pair, monkeypatch):
    a, b = pair
    await seed(a)
    calls = 0

    async def compact(older):
        nonlocal calls
        calls += 1
        # A direct ticket lookup can append without triggering compaction.
        assert not await b.add_turn("me", "thread", "status", "open", compact=False)
        return "summary"

    monkeypatch.setattr(a, "_summarize", compact)
    assert not await a.add_turn("me", "thread", "question", "answer")
    result = await b.get_context("me", "thread")
    assert result.summary == "summary" and calls == 1
    assert [m.content for m in result.recent_messages[::2]] == ["Q5", "Q6", "status", "question"]


async def test_changed_snapshot_between_watch_and_exec_retries(pair, monkeypatch):
    a, b = pair
    await seed(a, 1)
    original = a._redis.pipeline
    conflict = True

    def intercept(*args, **kwargs):
        pipe = original(*args, **kwargs)
        execute = pipe.execute

        async def write():
            nonlocal conflict
            if conflict:
                conflict = False
                await b.add_turn("me", "thread", "B", "b")
            return await execute()

        pipe.execute = write
        return pipe

    monkeypatch.setattr(a._redis, "pipeline", intercept)
    assert not await a.add_turn("me", "thread", "A", "a")
    recent = await b._get_working_memory("me", "thread")
    assert [m.content for m in recent[::2]] == ["Q0", "B", "A"]
    assert [m.content for m in a._local(a._wm_key("me", "thread")).messages] == [
        m.content for m in recent
    ]


@pytest.mark.parametrize("after_exec", [True, False])
async def test_lost_exec_ack_or_retry_limit_keeps_exactly_one_turn(pair, monkeypatch, after_exec):
    a, b = pair
    await seed(a, 1)
    original = a._redis.pipeline
    attempts = 0

    def intercept(*args, **kwargs):
        pipe = original(*args, **kwargs)
        execute = pipe.execute

        async def uncertain():
            nonlocal attempts
            attempts += 1
            if after_exec:
                await execute()
            raise WatchError("simulated")

        pipe.execute = uncertain
        return pipe

    with monkeypatch.context() as changes:
        changes.setattr(a._redis, "pipeline", intercept)
        assert await a.add_turn("me", "thread", "request", "response") is (not after_exec)
    assert attempts == (1 if after_exec else a.WRITE_ATTEMPTS)
    if not after_exec:
        assert await b.add_turn("me", "thread", "other", "ok") is False
    assert not await a.add_turn("me", "thread", "last", "answer")
    recent = await b._get_working_memory("me", "thread")
    assert [m.content for m in recent[::2]] == [
        "Q0",
        *([] if after_exec else ["other"]),
        "request",
        "last",
    ]
    assert not a._local(a._wm_key("me", "thread")).pending


async def test_rollback_during_compression_does_not_publish_or_ack(pair, monkeypatch):
    a, b = pair
    await seed(a)
    archive = AsyncMock()
    monkeypatch.setattr(a, "_archive", archive)
    original = a._redis.pipeline
    summary = AsyncMock(return_value="summary")
    monkeypatch.setattr(a, "_summarize", summary)

    def fail_all(*args, **kwargs):
        pipe = original(*args, **kwargs)
        pipe.execute = AsyncMock(side_effect=WatchError("busy"))
        return pipe

    with monkeypatch.context() as changes:
        changes.setattr(a._redis, "pipeline", fail_all)
        assert await a.add_turn("me", "thread", "Q7", "A7")
    assert len(await b._get_working_memory("me", "thread")) == 14
    archive.assert_not_awaited()
    summary.assert_awaited_once()
    assert not await a.add_turn("me", "thread", "Q8", "A8")
    assert [m.content for m in (await b._get_working_memory("me", "thread"))[::2]] == [
        "Q6",
        "Q7",
        "Q8",
    ]
    archive.assert_awaited_once()
