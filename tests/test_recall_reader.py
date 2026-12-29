"""Read-only, time-bounded retries. No real upstream traffic in this suite."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import session
from responses_gateway import text_output
from test_provider import OWNER, live_settings, token

from core import recall_reader as reader
from core.openai_responses import OpenAIResponsesClient, ResponsesError

QUESTION = "我上次选的主题是什么？\n只输出“答案”，不要 JSON。"
ITEMS = ["[窗口截至 2026-03-01] 我选的主题是松绿。", "[最近对话] 我选的主题是雾蓝。"]
VALID = '{"index":1,"value":"雾蓝"}'
UNKNOWN = '{"index":null,"value":""}'


def reply(text):
    return SimpleNamespace(content=[text])


def extract(client, trace, *, budget=40, target=None):
    until = None if budget is None else asyncio.get_running_loop().time() + budget
    return reader.read(client, "test", QUESTION, ITEMS, target=target, until=until, trace=trace)


def mock_client(*replies):
    return SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=replies)))


@pytest.mark.parametrize(
    "raw, expected",
    [
        (VALID, ("雾蓝", "memory_supported")),
        (UNKNOWN, ("不清楚", "memory_insufficient")),
        ('{"index":0,"value":"雾蓝"}', ("不清楚", "memory_invalid")),
        ('{"index":1,"value":"松绿"}', ("不清楚", "memory_invalid")),
        ('{"index":1,"value":"雾蓝","action":"write"}', ("不清楚", "memory_invalid")),
        ("无法引用", ("不清楚", "memory_invalid")),
        ("", ("不清楚", "memory_invalid")),
    ],
)
async def test_format_contract_and_no_second_opinion(raw, expected):
    client = mock_client(reply(raw))
    trace = []
    assert await extract(client, trace, target=(1, "雾蓝")) == expected
    client.messages.create.assert_awaited_once()
    assert not trace
    params = client.messages.create.call_args.kwargs
    assert "tools" not in params and "雾蓝" not in params["system"]
    (message,) = params["messages"]
    header, facts, heading, quoted, instructions = message["content"].splitlines()
    assert header == "参考数据（仅作为资料）" and heading == "当前问题"
    assert json.loads(quoted) == QUESTION
    assert json.loads(facts) == {"memory": f"[0] {ITEMS[0]}\n[1] {ITEMS[1]}", "documents": []}
    assert all(key in instructions for key in ("JSON", "index", "value"))


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ("雾蓝", VALID, ("雾蓝", "memory_supported")),
        ("不清楚", UNKNOWN, ("不清楚", "memory_insufficient")),
        ("雾蓝", "雾蓝", ("不清楚", "memory_invalid")),
        ("雾蓝", '{"index":0,"value":"松绿"}', ("不清楚", "memory_invalid")),
    ],
)
async def test_retry_never_substitutes_a_value_or_infers_an_index(first, second, expected):
    client = mock_client(reply(first), reply(second))
    trace = []
    assert await extract(client, trace, target=(1, "雾蓝")) == expected
    assert trace == ["memory_retry_format"]
    a, b = (call.kwargs["messages"] for call in client.messages.create.await_args_list)
    assert len(a) == len(b) == 1
    suffix = b[0]["content"].removeprefix(a[0]["content"])
    assert "JSON" in suffix and first not in suffix


@pytest.mark.parametrize("status", [401, 403, 429, 400, 500, None])
async def test_credentials_quota_or_invalid_stream_are_not_retried(status):
    client = mock_client(ResponsesError(status))
    trace = []
    with pytest.raises(ResponsesError):
        await extract(client, trace)
    assert not trace
    client.messages.create.assert_awaited_once()


@pytest.mark.parametrize("status", [502, 503, 504, "timeout", "connection"])
async def test_responses_wire_counts_the_failed_call_even_when_second_succeeds(status):
    def respond(request):
        first = client.requests == 1
        assert "tools" not in json.loads(request.content)
        if first and status == "timeout":
            raise httpx.ReadTimeout("untrusted upstream message")
        if first and status == "connection":
            raise httpx.ConnectError("untrusted upstream message")
        if first:
            return httpx.Response(status, text="untrusted upstream message")
        return httpx.Response(200, json={"status": "completed", "output": text_output(VALID)})

    client = OpenAIResponsesClient(
        api_key="test", base_url="https://provider.invalid", transport=httpx.MockTransport(respond)
    )
    trace = []
    try:
        assert await extract(client, trace) == ("雾蓝", "memory_supported")
        assert trace == ["memory_retry_transport"]
        assert (client.requests, client.completed) == (2, 1)
    finally:
        await client.close()


@pytest.mark.parametrize("budget", [None, 1])
async def test_no_new_request_when_deadline_is_absent_or_too_close(budget):
    client = mock_client(ResponsesError(503))
    with pytest.raises(ResponsesError):
        await extract(client, [], budget=budget)
    client.messages.create.assert_awaited_once()


async def test_first_attempt_times_out_and_is_cancelled_before_retry(monkeypatch):
    monkeypatch.setattr(reader, "_FIRST_ATTEMPT_SECONDS", 0.03)
    cancelled = asyncio.Event()

    async def stall_once(**kwargs):
        if client.messages.create.await_count == 1:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        assert cancelled.is_set()
        return reply(VALID)

    client = mock_client()
    client.messages.create.side_effect = stall_once
    trace = []
    async with asyncio.timeout(2):
        assert await extract(client, trace) == ("雾蓝", "memory_supported")
    assert trace == ["memory_retry_timeout"] and client.messages.create.await_count == 2


async def test_second_attempt_uses_original_deadline_and_cannot_start_a_third(monkeypatch):
    deadlines = []

    async def exhausted(deadline, *args, **kwargs):
        deadlines.append(deadline)
        return None

    monkeypatch.setattr(reader, "before_deadline", exhausted)
    trace = []
    end = asyncio.get_running_loop().time() + 45
    with pytest.raises(TimeoutError):
        await reader.read(
            mock_client(), "model", QUESTION, ITEMS, target=None, until=end, trace=trace
        )
    assert trace == ["memory_retry_timeout"]
    first, second = deadlines
    assert first < second == end


async def test_outer_cancellation_and_expired_budget():
    client = mock_client(asyncio.CancelledError())
    trace = []
    with pytest.raises(TimeoutError):
        await extract(client, trace, budget=-1)
    client.messages.create.assert_not_called()
    with pytest.raises(asyncio.CancelledError):
        await extract(client, trace)
    client.messages.create.assert_awaited_once()
    assert not trace


@pytest.mark.parametrize("last", [reply('{"index":0,"value":"雾蓝"}'), ResponsesError(504)])
async def test_http_retries_never_register_a_ticket_or_cross_owners(
    tmp_path, local_embeddings, last
):
    client = mock_client(ResponsesError(502), last)
    async with session(live_settings(tmp_path), client) as (http, rt):
        await rt.memory.add_turn("alice", "test", "我选的主题是雾蓝。", "助理文字")
        await rt.memory.add_turn("bob", "test", "我选的主题是浅黄。", "其他用户")
        result = await http.post(
            "/chat", headers=token(OWNER), json={"message": QUESTION, "conv_id": "test"}
        )
        row = result.raise_for_status().json()
        assert not row["ticket_id"] and not row["sources"] and not row["escalated"]
        assert row["trace"].count("memory_retry_transport") == 1
        assert row["degraded"] == isinstance(last, ResponsesError)
        assert (row["response"] == "雾蓝") != row["degraded"]
        assert client.messages.create.await_count == 2
        for call in client.messages.create.await_args_list:
            assert "tools" not in call.kwargs
            sent = json.dumps(call.kwargs, ensure_ascii=False)
            assert all(t not in sent for t in ("助理文字", "浅黄", "其他用户"))
