"""Redis write safety is independent of generation order and storage availability."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeout
from redis.exceptions import WatchError

from benchmarks.memory.check_memory_writes import measure, score
from echomind.memory.manager import MemoryManager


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

    async def blocked(older, **kwargs):
        started.set()
        await release.wait()
        return await original(older, **kwargs)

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

    async def compact(older, **kwargs):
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


@pytest.mark.parametrize("fast", [True, False])
async def test_summary_policy_never_drops_a_turn_appended_between_prepare_and_commit(
    pair, monkeypatch, fast
):
    from types import SimpleNamespace

    from benchmarks.memory.lightmem_cases import fixtures

    a, b = pair
    case = fixtures()[0 if fast else 1]
    call = AsyncMock(return_value=SimpleNamespace(content=["- 用户说明了条目排序方式。"]))
    monkeypatch.setattr(a, "_client", SimpleNamespace(messages=SimpleNamespace(create=call)))
    assert a.memory_summary == "adaptive"
    for q, reply in case["pairs"][:7]:
        assert not await a.add_turn("reader", "same", q, reply)
    original = a._summarize
    results = []

    async def interleave(old, **kwargs):
        text = await original(old, **kwargs)
        results.append(text)
        assert not await b.add_turn("reader", "same", "during", "confirmed", compact=False)
        return text

    monkeypatch.setattr(a, "_summarize", interleave)
    assert not await a.add_turn("reader", "same", "end", "ack")
    assert len(results) == 1
    state = await b.get_context("reader", "same", "笔记")
    expected = [*case["pairs"][5:7], ("during", "confirmed"), ("end", "ack")]
    assert [x.content for x in state.recent_messages] == [v for pair in expected for v in pair]
    assert state.summary == results[0] and len(state.relevant_history) == 1
    assert (await b.get_context("other", "same", "笔记")).relevant_history == []
    if fast:
        call.assert_not_awaited()
        assert case["expected"] in state.summary
    else:
        call.assert_awaited_once()
        assert "重复本段第" in call.call_args.kwargs["messages"][0]["content"]


async def test_same_clock_writes_and_windows_round_trip():
    from benchmarks.memory.check_memory_identity import measure as run_matrix
    from benchmarks.memory.check_memory_identity import score as check_matrix

    assert check_matrix(await run_matrix()) == {
        "total": 16,
        "passed": 16,
        "history": 16,
        "archives": 16,
        "retry": 16,
        "recorded": 336,
        "missing": 0,
    }


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("disconnect", [WatchError, RedisTimeout, RedisConnectionError])
async def test_compaction_ack_loss_recovers_one_archive_and_no_replayed_prefix(
    pair, monkeypatch, pending, disconnect
):
    a, b = pair
    if pending:
        # First pass prepares the window. Lose the reply on the last allowed write.
        monkeypatch.setattr(a, "WRITE_ATTEMPTS", 2)
        with monkeypatch.context() as changes:
            changes.setattr(a._redis, "pipeline", Mock(side_effect=RedisConnectionError()))
            for i in range(7):
                assert await a.add_turn("me", "thread", f"Q{i}", f"A{i}")
    else:
        await seed(a)
    real = a._redis.pipeline
    count = 0

    def intercept(*args, **kwargs):
        pipe = real(*args, **kwargs)
        commit = pipe.execute

        async def lost_reply():
            nonlocal count
            result = await commit()
            count += 1
            if count == 1:
                raise disconnect("lost EXEC response")
            return result

        pipe.execute = lost_reply
        return pipe

    summary = AsyncMock(wraps=a._summarize)
    monkeypatch.setattr(a, "_summarize", summary)
    with monkeypatch.context() as changes:
        changes.setattr(a._redis, "pipeline", intercept)
        assert not await a.add_turn("me", "thread", "Q7", "A7")
    assert count == 1
    summary.assert_awaited_once()
    assert not a._local(a._wm_key("me", "thread")).pending
    assert not await a.add_turn("me", "thread", "Q8", "A8")
    state = await b.get_context("me", "thread", "Q0")
    assert state.summary.splitlines() == [
        line for i in range(5) for line in (f"user: Q{i}", f"assistant: A{i}")
    ]
    assert [m.content for m in state.recent_messages] == [
        v for i in range(5, 9) for v in (f"Q{i}", f"A{i}")
    ]
    assert len(state.relevant_history) == 1 and state.summary in state.relevant_history[0]


async def test_pre_commit_timeouts_leave_only_unconfirmed_messages_until_recovery(
    pair, monkeypatch
):
    a, b = pair
    await seed(a)
    original = a._redis.pipeline
    failed = AsyncMock(side_effect=RedisTimeout("no commit"))
    real_archive = AsyncMock(wraps=a._archive)
    monkeypatch.setattr(a, "_archive", real_archive)

    def interrupt(*args, **kwargs):
        pipe = original(*args, **kwargs)
        pipe.execute = failed
        return pipe

    with monkeypatch.context() as changes:
        changes.setattr(a._redis, "pipeline", interrupt)
        assert await a.add_turn("me", "thread", "Q7", "A7")
    assert failed.await_count == a.WRITE_ATTEMPTS - 1
    real_archive.assert_not_awaited()
    assert len((await b.get_context("me", "thread")).recent_messages) == 14
    assert not await a.add_turn("me", "thread", "Q8", "A8")
    real_archive.assert_awaited_once()
    state = await b.get_context("me", "thread", "Q0")
    assert len(state.relevant_history) == 1
    assert [m.content for m in state.recent_messages] == ["Q6", "A6", "Q7", "A7", "Q8", "A8"]
    assert state.summary.count("user:") == 6


async def test_pre_id_rows_can_be_compacted_and_retry_ids_never_enter_prompts(pair):
    a, b = pair
    key = a._wm_key("me", "thread")
    legacy = [
        json.dumps(
            {"role": role, "content": text, "ts": "2026-01-02T03:04:05", "metadata": {"old": True}}
        )
        for i in range(7)
        for role, text in (("user", f"Q{i}"), ("assistant", "ack"))
    ]
    await a._redis.lpush(key, *legacy)
    assert not await b.add_turn("me", "thread", "Q7", "ack")
    context = await a.get_context("me", "thread", "Q0")
    assert context.summary.count("assistant: ack") == 5
    assert [m.content for m in context.recent_messages] == ["Q5", "ack", "Q6", "ack", "Q7", "ack"]
    assert all(
        m.metadata == {"old": True} and not m.message_id for m in context.recent_messages[:4]
    )
    for message in context.recent_messages[-2:]:
        assert len(message.message_id) == 32 and message.message_id not in context.to_prompt_text()
        assert a._decode([a._encode(message)]) == [message]
    assert context.recent_messages[-2].message_id != context.recent_messages[-1].message_id
    assert len(context.relevant_history) == 1
