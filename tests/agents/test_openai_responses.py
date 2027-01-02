"""Exercise both Responses wire formats and the live application factory without Internet."""

import asyncio
import getpass
import json
import os
import sys

import httpx
import pytest
from pydantic import ValidationError

from benchmarks.shipping import verify_shipping
from benchmarks.shipping.verify_shipping import ConfigurationError, settings_for_run, verify
from echomind.config import Settings
from echomind.intent.models import IntentCategory
from echomind.intent.recognizer import IntentRecognizer
from echomind.providers.client import extract_text_content
from echomind.providers.openai_responses import OpenAIResponsesClient, ResponsesError
from tests.responses_gateway import function_output, gateway, text_output
from tests.session import session

KEY = "synthetic-provider-key"
MODEL = "test-responses"
PARAMS = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 256}


def configure(monkeypatch, url):
    monkeypatch.setenv("ECHOMIND_OPENAI_BASE_URL", url)
    monkeypatch.setenv("ECHOMIND_OPENAI_MODEL", MODEL)
    monkeypatch.setenv("ECHOMIND_OPENAI_API_KEY", KEY)


def test_shipping_verifier_accepts_one_complete_provider_source(monkeypatch, tmp_path):
    disk = {
        "ECHOMIND_OPENAI_BASE_URL": "https://provider.invalid/v1",
        "ECHOMIND_OPENAI_MODEL": MODEL,
        "ECHOMIND_OPENAI_API_KEY": KEY,
        "ECHOMIND_ADMIN_KEY": "must-not-be-used",
    }
    for name in disk:
        monkeypatch.delenv(name, raising=False)
    reads = []

    def load(path):
        reads.append(path)
        return disk

    monkeypatch.setattr(verify_shipping, "dotenv_values", load)
    assert not settings_for_run(tmp_path, False).api_key and not reads
    settings = settings_for_run(tmp_path, True)
    assert settings.base_url == disk["ECHOMIND_OPENAI_BASE_URL"] and settings.api_key == KEY
    assert settings.admin_key != disk["ECHOMIND_ADMIN_KEY"]
    assert reads == [verify_shipping.ROOT / ".env"]
    monkeypatch.setenv("ECHOMIND_OPENAI_BASE_URL", "https://override.invalid/v1")
    with pytest.raises(ConfigurationError, match="ECHOMIND_OPENAI_API_KEY"):
        settings_for_run(tmp_path, True)
    assert len(reads) == 1


def test_provider_configuration_is_explicit_and_separate(monkeypatch, tmp_path):
    monkeypatch.setattr("echomind.config.dotenv_values", lambda _: {})
    configure(monkeypatch, "https://example.invalid/v1")
    monkeypatch.setenv("ECHOMIND_MODEL_PROVIDER", "OpenAI")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "other-provider")
    monkeypatch.setenv("ANTHROPIC_MODEL", "another-model")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://another.invalid")
    assert not Settings.from_env().api_key
    monkeypatch.setenv("ECHOMIND_MODE", "live")
    monkeypatch.setenv("ALLOWED_HOSTS", "test")
    monkeypatch.setenv("ECHOMIND_USERS", json.dumps({"alice": "u" * 24}))
    monkeypatch.setenv("ECHOMIND_ADMIN_KEY", "a" * 24)
    config = Settings.from_env()
    assert (config.provider, config.api_key, config.model, config.base_url) == (
        "openai",
        KEY,
        MODEL,
        "https://example.invalid/v1",
    )
    assert KEY not in repr(config)
    monkeypatch.delenv("ECHOMIND_OPENAI_API_KEY")
    with pytest.raises(ValidationError, match="ECHOMIND_OPENAI_API_KEY"):
        Settings.from_env()
    with pytest.raises(ConfigurationError, match="ECHOMIND_OPENAI_API_KEY"):
        settings_for_run(tmp_path, True)
    monkeypatch.delenv("ECHOMIND_MODEL_PROVIDER")
    assert Settings.from_env().api_key == "other-provider"


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://example.invalid/v1",
        "https://user@invalid.test/v1",
        "https://example.invalid/v1?key=bad",
        "https://example.invalid/v1/responses",
        "https://example.invalid/v1#fragment",
        "https://example.invalid:bad/v1",
    ],
)
def test_unsafe_or_ambiguous_gateway_root_rejected(tmp_path, monkeypatch, url):
    configure(monkeypatch, url)
    with pytest.raises(ValueError) as exc:
        settings_for_run(tmp_path, True)
    assert KEY not in str(exc.value)


async def test_demo_and_live_shipping_journeys(monkeypatch, local_embeddings):
    monkeypatch.setenv("ECHOMIND_EVIDENCE_POLICY", "verified")
    # Ephemeral Chroma and a real TCP loopback HTTP server. Never touch a real API.
    with gateway() as stub:
        configure(monkeypatch, stub.url)
        offline = await verify()
        assert not offline["failed_checks"] and not stub.calls
        assert offline["evaluation"]["judge"] == "keyword" and offline["chat_keyword_matches"] == 13
        events = []
        live = await verify(True, record=lambda stage, **fields: events.append((stage, fields)))
        stages = [stage for stage, _ in events]
        assert stages[:3] == ["starting", "preflight", "authenticated"]
        assert stages.count("chat") == 13 and stages.count("ticket") == 2
        assert stages[-1] == "isolation" and live["isolation_changes"]["business"] == {}
        assert stages.count("evaluation") == stages.count("evaluated") == 14
        batches = [fields["rows"] for stage, fields in events if stage == "evaluated"]
        assert [batch[0]["metadata"]["total"] for batch in batches[:4]] == [3, 3, 3, 1]
        assert sum(map(len, batches[4:])) == 13
        assert live["evaluation"]["intents"] == 10 and live["evaluation"]["total"] == 14
        assert KEY not in json.dumps(events) and KEY not in json.dumps(live)
        assert live["usage"]["reported_requests"] == 0 and live["response_models"] == []
        assert not live["failed_checks"], live
        assert live["evidence_policy"] == "verified"
        assert any("evidence_supported" in t["trace"] for t in live["turns"])
        assert live["evaluation"]["judge"] == "llm" and live["evaluation"]["judge_failures"] == 0
        assert live["model_completed"] == live["model_requests"] == len(stub.calls)
        assert live["chat_turns"] == live["chat_keyword_matches"] == 13
        handoff = live["turns"][-1]
        assert handoff["model_requests"] == 0 and "<redacted>" in handoff["response"]
        assert all(t["model_requests"] >= 1 for t in live["turns"][:-1])
        for path, headers, body in stub.calls:
            assert path == "/v1/responses" and headers["Authorization"] == "Bearer " + KEY
            assert "x-api-key" not in headers and "x-openai-actor-authorization" not in headers
            assert body["model"] == MODEL and body["store"] is False and body["stream"] is True
            assert (
                not {"temperature", "system", "messages", "max_tokens", "previous_response_id"}
                & body.keys()
            )
            assert body["max_output_tokens"] >= 256
        requests = [b for _, _, b in stub.calls]
        prompts = [(r["instructions"], r["input"][0]["content"]) for r in requests]
        assert any("搜索子查询" in prompt for _, prompt in prompts)
        assert any("按相关性打分" in prompt for _, prompt in prompts)
        assert sum("客服质量评估专家" in prompt for _, prompt in prompts) == 13
        assert any(
            "物流配送支持规范" in system
            and "配送说明" in prompt
            and "我想改收货地址" in prompt
            and prompt.endswith("订单已经发出了")
            for system, prompt in prompts
        )
        assert any(
            "账单服务专家" in system and "物流配送支持规范" not in system and "退款政策" in prompt
            for system, prompt in prompts
        )
        # Both status reads use the receipt verbatim. No ticket identifier
        # needs to leave the application on this path.
        assert not any(r.get("tools") for r in requests)
        assert not any(r["input"][-1].get("type") == "function_call_output" for r in requests)
        assert all(
            event["trace"] == ["intent", "ticket_status"] and not event["degraded"]
            for stage, event in events
            if stage == "ticket"
        )
        assert KEY not in json.dumps(live)


def assert_ticket_exchanges(requests, expected):
    starts = [r for r in requests if r.get("tools")]
    assert len(starts) == len(expected)
    for r in starts:
        (tool,) = r["tools"]
        (bound_id,) = tool["parameters"]["properties"]["ticket_id"]["enum"]
        assert len(bound_id) == 32 and bound_id in r["input"][0]["content"]
        assert (
            tool["type"] == "function"
            and tool["strict"]
            and tool["parameters"]["required"] == ["ticket_id"]
        )
        assert r["tool_choice"] == {"type": "function", "name": "ticket_status"}
        assert not r["parallel_tool_calls"] and r["include"] == ["reasoning.encrypted_content"]
    finishes = [r for r in requests if r["input"][-1].get("type") == "function_call_output"]
    assert [r["input"][-1]["output"] for r in finishes] == expected
    for r in finishes:
        assert "tools" not in r and "tool_choice" not in r
        _, reasoning, call, result = r["input"]
        assert reasoning["encrypted_content"] == "stub-" + call["call_id"]
        assert call["call_id"] == result["call_id"]


@pytest.mark.parametrize("routing", ["full", "auto"])
async def test_factory_isolation_fallback_and_close(
    tmp_path, monkeypatch, local_embeddings, caplog, routing
):
    with gateway() as stub:
        configure(monkeypatch, stub.url + "/")
        monkeypatch.setenv("ECHOMIND_RETRIEVAL_ROUTING", routing)
        config = settings_for_run(tmp_path, True)
        assert config.retrieval_routing == routing
        async with session(config) as (http, rt):
            client = rt.config["client"]
            assert isinstance(client, OpenAIResponsesClient)

            async def ask(user, message):
                headers = {"Authorization": "Bearer " + config.users[user]}
                result = await http.post("/chat", json={"message": message}, headers=headers)
                return result.raise_for_status().json()

            ticket, second = await asyncio.gather(
                ask("owner", "物流转人工"), ask("other", "请转人工")
            )
            assert ticket["ticket_id"] != second["ticket_id"] and stub.calls == []
            commands = ["查询工单 " + x["ticket_id"] for x in (ticket, second)]
            own, foreign = await asyncio.gather(*(ask("owner", msg) for msg in commands))
            assert "open" in own["response"] and "未找到" in foreign["response"]
            assert not stub.calls
            assert all(not r["degraded"] and not r["agents"] for r in (own, foreign))
            calls = [f"请问工单 {x['ticket_id']} 的进度如何？" for x in (ticket, second)]
            own, foreign = await asyncio.gather(*(ask("owner", msg) for msg in calls))
            assert "open" in own["response"] and "未找到" in foreign["response"]
            exchanges = [b["input"] for _, _, b in stub.calls if len(b["input"]) > 1]
            assert len(exchanges) == 2
            for prompt, reasoning, call, result in exchanges:
                ticket_id = json.loads(call["arguments"])["ticket_id"]
                assert ticket_id in prompt["content"] and result["call_id"] == "call_" + ticket_id
                assert reasoning["encrypted_content"] == "stub-" + result["call_id"]
            await rt.memory.update_profile("owner", ticket["conv_id"])
            assert (await rt.memory._get_profile("owner"))["preferences"] == ["中文"]
            stub.bad_tool = True
            fallback = await ask("owner", calls[0])
            assert fallback["degraded"] and "ticket_lookup_fallback" in fallback["trace"]
            assert not fallback["ticket_id"] and "open" in fallback["response"]
            stub.bad_tool = False
            # A free-form question still exercises the complete Responses tool protocol.
            start = len(stub.calls)
            assert "open" in (await ask("owner", calls[0]))["response"]
            rt.tickets.change(ticket["ticket_id"], 1, "in_progress")
            rt.tickets.change(ticket["ticket_id"], 2, "resolved")
            assert "resolved" in (await ask("owner", calls[0]))["response"]
            assert_ticket_exchanges(
                [body for _, _, body in stub.calls[start:]], ["open", "resolved"]
            )
            stub.fail = True
            failed = await ask("owner", "查一下物流")
            assert failed["degraded"] and not failed["agents"]
            with rt.tickets.connection() as db:
                total = db.execute("SELECT count(*) FROM ticket").fetchone()[0]
            if routing == "full":
                assert failed["ticket_id"] and failed["escalated"] and total == 3
                assert rt.tickets.get(failed["ticket_id"], "owner")["reason"] == "failed"
            else:
                assert not failed["ticket_id"] and not failed["escalated"] and total == 2
                assert "answer_unavailable" in failed["trace"]
                assert "create_ticket" not in failed["trace"] and not failed["sources"]
            assert "private upstream details" not in str(failed) + caplog.text
            assert KEY not in caplog.text
        assert client._http.is_closed
        with pytest.raises(ResponsesError, match="503"):
            await verify(True)


def message_client(handler):
    return OpenAIResponsesClient(
        api_key=KEY,
        base_url="https://mock.invalid/openai/v1/",
        transport=httpx.MockTransport(handler),
    )


def test_preconfigured_gateway_is_explicit_and_never_contains_a_key():
    assert verify_shipping.TASKSETLY == ("https://tasksetly.com/v1", "gpt-6.1-sol")
    with pytest.raises(SystemExit):
        verify_shipping.parse_options(["--tasksetly"])
    assert verify_shipping.parse_options([]).prompt_key is None
    for mode in ("--probe", "--live"):
        options = verify_shipping.parse_options([mode, "--tasksetly"])
        assert options.live == (mode == "--live") and options.probe == (mode == "--probe")
        assert options.prompt_key == verify_shipping.TASKSETLY
        with pytest.raises(SystemExit):
            verify_shipping.parse_options(
                [mode, "--tasksetly", "--prompt-key", "https://example.invalid/v1", "test"]
            )


async def test_hidden_key_is_ephemeral_and_never_inherited(monkeypatch, capsys):
    configure(monkeypatch, "https://unrelated.invalid")
    monkeypatch.setenv("ECHOMIND_OPENAI_API_KEY", "unrelated")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(getpass, "getpass", lambda _: KEY)
    with gateway() as stub:
        result = await verify(probe=True, prompt_key=(stub.url, MODEL))
        assert result["model_completed"] == 1
        ((_, headers, body),) = stub.calls
        assert headers["Authorization"] == "Bearer " + KEY
        assert body["model"] == MODEL and KEY not in json.dumps(result)
        assert os.environ["ECHOMIND_OPENAI_API_KEY"] == "unrelated"
        assert os.environ["ECHOMIND_OPENAI_BASE_URL"] == "https://unrelated.invalid"
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err


def test_no_echo_fallback_or_pipe_for_interactive_secrets(tmp_path, monkeypatch):
    target = ("https://example.invalid/v1", MODEL)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(ConfigurationError, match="交互终端"):
        settings_for_run(tmp_path, True, target)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    def no_terminal(_):
        raise getpass.GetPassWarning()

    monkeypatch.setattr(getpass, "getpass", no_terminal)
    with pytest.raises(ConfigurationError, match="不支持隐藏输入"):
        settings_for_run(tmp_path, True, target)
    monkeypatch.setattr(getpass, "getpass", lambda _: "")
    with pytest.raises(ConfigurationError, match="有效"):
        settings_for_run(tmp_path, True, target)


async def test_probe_contacts_only_the_gateway(monkeypatch):
    with gateway() as stub:
        configure(monkeypatch, stub.url)
        result = await verify(probe=True)
        assert result["mode"] == "probe" and result["model_completed"] == len(stub.calls) == 1
        assert stub.calls[0][0] == "/v1/responses"
        stub.fail = True
        with pytest.raises(ResponsesError, match="503"):
            await verify(probe=True)
        assert len(stub.calls) == 2


async def test_dynamic_intent_via_responses_round_trips_aliases():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        reply = (
            {"query": "package_status"}
            if len(calls) == 1
            else {"intent": "query_package_status", "confidence": 0.98}
        )
        return httpx.Response(
            200, json={"status": "completed", "output": text_output(json.dumps(reply))}
        )

    client = message_client(handler)
    try:
        rec = IntentRecognizer("", model=MODEL, client=client, intent_strategy="dynamic")
        rec.learn("查看包裹配送", IntentCategory.QUERY)
        rec.learn("查看包裹运费", IntentCategory.BILLING)
        message = "查看包裹的进度"
        result = await rec.recognize(message)
        assert result.intent is IntentCategory.QUERY and not result.provider_failed
        assert rec.dynamic_stats["refinement_successes"] == 1
        assert client.requests == client.completed == len(calls) == 2
        assert all(call["model"] == MODEL and call["store"] is False for call in calls)
        refine, classify = [call["input"][0]["content"] for call in calls]
        assert message not in refine and message in classify
        assert "query_package_status" in classify
    finally:
        await client.close()


async def test_nonstream_response_and_cancellation():
    async def handler(request):
        assert request.url.path == "/openai/v1/responses"
        if json.loads(request.content)["instructions"]:
            raise asyncio.CancelledError
        return httpx.Response(
            200, json={"status": "completed", "output": text_output("one") + text_output("two")}
        )

    client = message_client(handler)
    try:
        reply = await client.messages.create(**PARAMS, temperature=0.0)
        assert extract_text_content(reply.content) == "one\ntwo"
        with pytest.raises(asyncio.CancelledError):
            await client.messages.create(**PARAMS, system="cancel")
        assert client.requests == 2 and client.completed == 1
    finally:
        await client.close()


@pytest.mark.parametrize(
    "content",
    [
        {"status": "incomplete", "output": text_output("partial")},
        {"status": "completed", "output": []},
        {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "no"}],
                }
            ],
        },
        {"status": "completed", "output": function_output("a" * 32)},
        {"status": "completed", "output": [{"type": "unknown"}]},
        'data: {"type":"response.output_text.delta","delta":"partial"}\n\ndata: [DONE]\n\n',
        'data: {"type":"response.failed"}\n\n',
        "data: {bad json}\n\n",
        401,
        307,
    ],
)
async def test_invalid_or_incomplete_outputs_never_succeed(content):
    def handler(request):
        if isinstance(content, int):
            return httpx.Response(
                content, headers={"Location": "https://other.invalid"}, text="private error"
            )
        if isinstance(content, str):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=content)
        return httpx.Response(200, json=content)

    client = message_client(handler)
    try:
        with pytest.raises(ResponsesError) as exc:
            await client.messages.create(**PARAMS)
        assert "private error" not in str(exc.value) and KEY not in str(exc.value)
        assert client.requests == 1 and client.completed == 0
    finally:
        await client.close()


async def test_tool_budget_and_matching_call_id():
    call = function_output("a" * 32)
    tools = [{"name": "ticket_status", "input_schema": {}, "description": "lookup"}]
    outputs = iter([call + call, [{**call[1], "arguments": "[]"}], call])
    client = message_client(
        lambda _: httpx.Response(200, json={"status": "completed", "output": next(outputs)})
    )
    try:
        with pytest.raises(ValueError):
            await client.messages.create(**PARAMS, tools=[{"name": "another"}])
        for _ in range(2):
            with pytest.raises(ResponsesError):
                await client.messages.create(**PARAMS, tools=tools)
        reply = await client.messages.create(**PARAMS, tools=tools)
        more = [
            {"role": "assistant", "content": reply.content},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "wrong", "content": "open"}],
            },
        ]
        with pytest.raises(ValueError, match="unmatched"):
            await client.messages.create(**{**PARAMS, "messages": PARAMS["messages"] + more})
        assert client.requests == 3
    finally:
        await client.close()


@pytest.mark.parametrize(
    "body, category",
    [
        ({"error": {"code": "INVALID_API_KEY", "message": KEY}}, "invalid_api_key"),
        ({"error": {"code": KEY, "type": "authentication_error"}}, "authentication_error"),
        ({"code": "unauthorized"}, "unauthorized"),
        ({"error": {"code": [KEY], "type": KEY}}, None),
        ({"error": {"type": "unauthorized", "message": "x" * 8192}}, None),
        ("{broken", None),
    ],
)
async def test_gateway_error_only_exposes_known_categories(body, category):
    raw = body if isinstance(body, str) else json.dumps(body)
    client = message_client(
        lambda _: httpx.Response(401, headers={"Content-Type": "application/json"}, text=raw)
    )
    try:
        with pytest.raises(ResponsesError) as caught:
            await client.messages.create(**PARAMS)
        assert caught.value.status == 401 and caught.value.category == category
        assert str(caught.value) == "Responses HTTP 401" + (f" ({category})" if category else "")
        assert client.requests == 1 and not client.completed
    finally:
        await client.close()


async def test_usage_counts_only_valid_complete_reports():
    samples = iter(
        [
            ("api/provider:v2", {"input_tokens": 10, "output_tokens": 3}),
            ("api/provider:v2", {"input_tokens": 12, "output_tokens": 0}),
            ("invalid name", {"input_tokens": True, "output_tokens": 1}),
            ("test", {"input_tokens": 10, "output_tokens": -1}),
            ("", None),
        ]
    )

    def respond(request):
        model, usage = next(samples)
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": text_output("OK"),
                "model": model,
                "usage": usage,
            },
        )

    client = message_client(respond)
    try:
        for _ in range(5):
            await client.messages.create(**PARAMS)
        assert client.completed == 5
        assert client.response_models == {"api/provider:v2", "test"}
        assert client.usage == {"reported_requests": 2, "input_tokens": 22, "output_tokens": 3}
    finally:
        await client.close()


async def test_preflight_failure_creates_safe_report_without_retry(monkeypatch, tmp_path, capsys):
    report = tmp_path / "probe.jsonl"
    seen = []

    def reject(request):
        seen.append(request.url.path)
        return httpx.Response(
            401, json={"error": {"code": "invalid_api_key", "message": "private " + KEY}}
        )

    monkeypatch.setattr(
        sys, "argv", ["verify_shipping", "--live", "--tasksetly", "--report", str(report)]
    )
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(getpass, "getpass", lambda _: KEY)
    monkeypatch.setattr(
        verify_shipping, "OpenAIResponsesClient", lambda **kw: message_client(reject)
    )
    assert await asyncio.to_thread(verify_shipping.main) == 2
    raw = report.read_text(encoding="utf8")
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [row["stage"] for row in rows] == ["waiting_for_key", "preflight", "error"]
    assert rows[-1]["reason"] == "Responses HTTP 401 (invalid_api_key)"
    captured = capsys.readouterr()
    for text in (raw, captured.out, captured.err):
        assert KEY not in text and "private" not in text
    assert await asyncio.to_thread(verify_shipping.main) == 2
    assert report.read_text(encoding="utf8") == raw
    assert seen == ["/openai/v1/responses"]


def test_redact_covers_chinese_adjacent_ids_and_test_credentials(tmp_path, monkeypatch):
    configure(monkeypatch, "https://example.invalid/v1")
    settings = settings_for_run(tmp_path, True)
    keys = [KEY, settings.admin_key, *settings.users.values(), "a" * 32, "sk-" + "b" * 25]
    for value in keys:
        assert verify_shipping.redact(f"编号{value}已隐藏", settings) == "编号<redacted>已隐藏"
    assert verify_shipping.redact("订单号 SF123456789", settings) == "订单号 SF123456789"


@pytest.mark.parametrize("raw", ["Bearer " + KEY, '"' + KEY + '"', "'" + KEY + "'", " " + KEY])
def test_pasted_header_or_quoted_key_stops_before_request(monkeypatch, tmp_path, raw):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(getpass, "getpass", lambda _: raw)
    with pytest.raises(ConfigurationError, match="有效"):
        settings_for_run(tmp_path, True, verify_shipping.TASKSETLY)


async def test_monitor_refresh_during_eval_is_distinct_from_business_activity(demo):
    from echomind.agents.models import AgentType

    http, runtime = demo
    # Reproduce a slow agent followed by a monitor tick without sleeping or paying for a model.
    stats = runtime.chat.pipeline.orch._pool[AgentType.GENERAL][0].stats
    stats.total = stats.success = 1
    stats.total_ms = 6500
    before = (await http.get("/monitor")).json()
    dataset = json.loads(verify_shipping.DATASET.read_text(encoding="utf8"))
    result = (await http.post("/eval/run", json=dataset)).raise_for_status().json()
    assert result["passed"] == result["total"] == 14
    await runtime.monitor._collect()
    after = (await http.get("/monitor")).json()
    assert before["agent_stats"] != after["agent_stats"]  # Previous whole-snapshot check failed.
    changes = verify_shipping.isolation_changes(before, after)
    assert changes["business"] == {}
    assert set(changes["routing"]) == {
        "agent_stats.general_0.monitor_penalty",
        "agent_stats.general_0.routing_score",
    }
    assert changes["routing"]["agent_stats.general_0.monitor_penalty"] == {
        "before": 0.0,
        "after": 0.35,
    }
    # Positive control: real chat work must be detected even if the monitor refreshes too.
    (
        await http.post("/chat", json={"message": "普通快递几天到", "conv_id": "control"})
    ).raise_for_status()
    changed = (await http.get("/monitor")).json()
    effects = verify_shipping.isolation_changes(before, changed)["business"]
    assert effects["agent_stats.general_0.total"] == {"before": 1, "after": 2}
    assert effects["tool_stats.knowledge_search.total"] == {"before": 0, "after": 1}


def test_isolation_tracks_agent_removal_and_tool_cache_changes():
    before = {"agent_stats": {"general": {"total": 2}}, "tool_stats": {"search": {"cache_hits": 0}}}
    after = {"agent_stats": {"billing": {"total": 2}}, "tool_stats": {"search": {"cache_hits": 1}}}
    assert verify_shipping.isolation_changes(before, after) == {
        "business": {
            "agent_stats.general": "removed",
            "agent_stats.billing": "added",
            "tool_stats.search.cache_hits": {"before": 0, "after": 1},
        },
        "routing": {},
    }
