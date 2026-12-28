"""Exercise the real Anthropic SDK via a deterministic, in-process HTTP transport."""

import json

import httpx
import pytest
from anthropic import AsyncAnthropic
from conftest import session
from pydantic import ValidationError
from responses_gateway import grounded_policy_reply

from core.settings import Settings

OWNER = "a" * 24
OTHER = "b" * 24
ADMIN = "c" * 24


def token(key):
    return {"Authorization": "Bearer " + key}


def live_settings(path):
    return Settings(
        mode="live",
        model="test-model",
        api_key="test-key",
        data_dir=path,
        admin_key=ADMIN,
        users={"alice": OWNER, "bob": OTHER},
        allowed_hosts=["test"],
    )


class Provider:
    def __init__(self):
        self.calls = []
        self.ticket_id = None
        self.fail_agent = False
        self.wrong_tool = False

    def __call__(self, request):
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        self.calls.append(body)
        prompt = body["messages"][-1]["content"]

        def text(s):
            return [{"type": "text", "text": s}]

        if isinstance(prompt, list):
            assert prompt[0]["type"] == "tool_result"
            blocks = text("查询结果 " + prompt[0]["content"])
        elif "You name customer support intents" in prompt:
            blocks = text('{"billing":"payment_support"}')
        elif "客服意图分析专家" in prompt:
            category = "query" if "工单" in prompt else "billing"
            if "payment_support" in prompt:
                category = "billing_payment_support"
            blocks = text(
                json.dumps(
                    {
                        "intent": category,
                        "confidence": 0.99,
                        "entities": {"order_id": ["123"], "amount": "bad", "unknown": 42},
                    }
                )
            )
        elif "搜索子查询" in prompt:
            blocks = text('["如何申请退款","退款政策"]')
        elif "按相关性打分" in prompt:
            blocks = text("[0,0,999]")
        elif "客服质量评估专家" in prompt:
            blocks = text('{"relevance":1,"accuracy":1,"completeness":1,"helpfulness":1}')
        elif "非敏感偏好" in prompt:
            blocks = text('{"preferences":["中文"]}')
        elif self.fail_agent:
            return httpx.Response(
                503,
                json={
                    "type": "error",
                    "error": {"type": "api_error", "message": "private upstream failure"},
                },
            )
        elif self.ticket_id and "tools" in body:
            blocks = [
                {
                    "type": "tool_use",
                    "id": "tool_1",
                    "name": "write" if self.wrong_tool else "ticket_status",
                    "input": {"ticket_id": self.ticket_id},
                }
            ]
        elif "[证据核验]" in body.get("system", ""):
            blocks = text(grounded_policy_reply(prompt, body["system"]))
        else:
            blocks = text("请提交退款申请并等待审核。")
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "test-model",
                "content": blocks,
                "stop_reason": "tool_use" if blocks[0]["type"] == "tool_use" else "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 10},
            },
        )


@pytest.fixture
async def live(tmp_path, local_embeddings):
    provider = Provider()
    http = httpx.AsyncClient(transport=httpx.MockTransport(provider), trust_env=False)
    async with AsyncAnthropic(
        api_key="test", base_url="https://mock.invalid", http_client=http, max_retries=0
    ) as client:
        async with session(live_settings(tmp_path), client) as (api, rt):
            yield api, rt, provider
    assert http.is_closed


def test_live_config_requires_distinct_credentials(tmp_path):
    with pytest.raises(ValidationError):
        Settings(mode="live")
    with pytest.raises(ValidationError):
        Settings(mode="live", api_key="test", model="test", admin_key=ADMIN, users={"alice": ADMIN})


def test_retrieval_is_default_but_existing_overrides_are_preserved(monkeypatch):
    monkeypatch.setenv("ECHOMIND_MODE", "demo")
    monkeypatch.delenv("ECHOMIND_INTENT_STRATEGY", raising=False)
    assert Settings.from_env().intent_strategy == Settings().intent_strategy == "retrieval"
    monkeypatch.setenv("ECHOMIND_INTENT_STRATEGY", "adaptive")
    assert Settings.from_env().intent_strategy == "adaptive"


async def test_chinese_retrieval_uses_one_classification_call_by_default(live):
    _, runtime, provider = live
    rec = runtime.chat.pipeline.orch.recognizer
    assert rec.intent_strategy == "retrieval"
    await rec.recognize("我想改一下收货地址")
    assert len(provider.calls) == 1
    assert "我需要修改地址" in provider.calls[0]["messages"][0]["content"]
    assert rec.dynamic_stats["retrievals"] == 1
    assert rec.dynamic_stats["refinement_attempts"] == 0


async def test_permissions_and_model_tool_round_trip(live):
    http, rt, provider = live
    assert (await http.post("/chat", json={"message": "hi"})).status_code == 401
    assert (
        await http.post("/chat", json={"user_id": "bob", "message": "hi"}, headers=token(OWNER))
    ).status_code == 403
    assert (await http.post("/skills/reload", headers=token(OTHER))).status_code == 403
    assert (await http.get("/tickets", headers=token(ADMIN))).status_code == 200
    result = (
        await http.post("/chat", json={"message": "我需要转人工"}, headers=token(OWNER))
    ).json()
    assert result["escalated"] and not provider.calls
    ticket_id = result["ticket_id"]
    assert (await http.get("/tickets/" + ticket_id, headers=token(OTHER))).status_code == 404
    assert (await http.get("/tickets/" + ticket_id, headers=token(OWNER))).status_code == 200
    provider.ticket_id = ticket_id
    query = f"请问工单 {ticket_id} 的进度如何？"
    for key, expected in [(OWNER, "open"), (OTHER, "未找到")]:
        direct = await http.post(
            "/chat", json={"message": "查询工单 " + ticket_id}, headers=token(key)
        )
        assert direct.json()["response"] == "工单状态为 " + expected and not provider.calls
    for key, expected in [(OWNER, "open"), (OTHER, "未找到")]:
        r = await http.post("/chat", json={"message": query}, headers=token(key))
        assert r.json()["response"] == "查询结果 " + expected
        assert r.json()["trace"] == ["intent", "ticket_status"]
        schema = provider.calls[-2]["tools"][0]["input_schema"]
        assert schema["properties"]["ticket_id"] == {"type": "string", "enum": [ticket_id]}
        assert "tools" not in provider.calls[-1]
    provider.ticket_id = ("0" if ticket_id[0] != "0" else "1") + ticket_id[1:]
    invalid = (await http.post("/chat", json={"message": query}, headers=token(OWNER))).json()
    assert invalid["degraded"] and "open" in invalid["response"]
    assert invalid["trace"] == ["intent", "ticket_argument_rejected", "ticket_lookup_fallback"]
    provider.ticket_id = ticket_id
    provider.wrong_tool = True
    failed = (await http.post("/chat", json={"message": query}, headers=token(OWNER))).json()
    assert failed["degraded"] and not failed["escalated"]
    assert failed["ticket_id"] is None and "open" in failed["response"]
    assert "ticket_lookup_fallback" in failed["trace"]
    assert len((await http.get("/tickets", headers=token(ADMIN))).json()) == 1
    assert "ticket_status" not in failed["trace"]


async def test_live_pipeline_includes_skill_history_and_rag(live):
    http, rt, provider = live
    for message in ("请问怎么退款", "那多久能到账？"):
        response = await http.post(
            "/chat", headers=token(OWNER), json={"conv_id": "x", "message": message}
        )
        data = response.json()
        assert data["agent_type"] == "billing" and not data["degraded"] and data["knowledge_used"]
        assert "evidence_supported" in data["trace"]
        assert [s["title"] for s in data["sources"]] == ["退款政策"]
    prompt = provider.calls[-1]
    assert "账单退款处理规范" in next(p["system"] for p in provider.calls if "system" in p)
    assert "退款政策" in prompt["messages"][-1]["content"]
    assert "请问怎么退款" in prompt["messages"][-1]["content"]
    await rt.memory.update_profile("alice", "x")
    assert (await rt.memory._get_profile("alice"))["preferences"] == ["中文"]
    assert not await rt.memory._get_profile("bob")
    report = (
        await http.post(
            "/eval/run",
            headers=token(ADMIN),
            json={"intent_cases": [], "dialog_cases": [{"question": "退款流程"}]},
        )
    ).json()
    assert report["judge"] == "llm" and report["pass_rate"] == 1


async def test_judge_observes_an_isolated_receipt_and_never_gets_gold_labels(live):
    http, rt, provider = live
    cases = [
        {"question": "快递一直没到，给我转人工", "expected": ["hidden_marker_123"]},
        {"question": "退款流程是什么？"},
    ]
    result = (
        (
            await http.post(
                "/eval/run", headers=token(ADMIN), json={"intent_cases": [], "dialog_cases": cases}
            )
        )
        .raise_for_status()
        .json()
    )
    first, second = [row["metadata"] for row in result["results"]]
    assert first["isolated_ticket_status"] == "open" and "工单号" in first["response"]
    assert "eval_ticket_receipt" in first["trace"]
    assert not second["isolated_ticket_status"] and "退款政策" in second["reference_titles"]
    prompts = [
        c["messages"][-1]["content"]
        for c in provider.calls
        if "客服质量评估专家" in c["messages"][-1]["content"]
    ]
    assert len(prompts) == 2 and "hidden_marker_123" not in str(prompts)
    assert "isolated_ticket_status" in prompts[0] and "open" in prompts[0]
    assert "owner_readback" in prompts[0] and "number_redacted_in_evaluation" in prompts[0]
    assert "[评测编号已隐藏]" in first["response"] and "owner_readback" not in prompts[1]
    assert "退款政策" in prompts[1] and "快递一直没到" not in prompts[1]
    assert not rt.tickets.queue("open", 20, 0)


async def test_refinement_in_chat_and_isolated_evaluator(tmp_path, monkeypatch, local_embeddings):
    monkeypatch.setattr("core.settings.dotenv_values", lambda _: {})
    monkeypatch.setenv("ECHOMIND_INTENT_STRATEGY", "dynamic")
    assert Settings.from_env().intent_strategy == "dynamic"
    provider = Provider()
    transport = httpx.MockTransport(provider)
    http = httpx.AsyncClient(transport=transport, trust_env=False)
    settings = live_settings(tmp_path).model_copy(update={"intent_strategy": "dynamic"})
    async with AsyncAnthropic(
        api_key="test", base_url="https://mock.invalid", http_client=http, max_retries=0
    ) as client:
        async with session(settings, client) as (api, runtime):
            message = "我的订单发票"
            response = await api.post("/chat", headers=token(OWNER), json={"message": message})
            data = response.json()
            assert data["intent"] == data["agent_type"] == "billing"
            assert data["entities"]["order_id"] == ["123"] and not data["degraded"]
            evaluation = await api.post(
                "/eval/run",
                headers=token(ADMIN),
                json={
                    "intent_cases": [{"message": message, "expected_intent": "billing"}],
                    "dialog_cases": [],
                },
            )
            assert evaluation.json()["pass_rate"] == 1
            calls = [op["messages"][0]["content"] for op in provider.calls]
            assert sum("You name customer support intents" in prompt for prompt in calls) == 2
            assert (
                sum("客服意图分析专家" in p and "billing_payment_support" in p for p in calls) == 2
            )
            assert runtime.chat.pipeline.orch.recognizer.dynamic_stats["refinement_successes"] == 1


async def test_service_failure_registers_real_ticket(live):
    http, rt, provider = live
    provider.fail_agent = True
    r = await http.post("/chat", headers=token(OWNER), json={"message": "退款"})
    assert r.status_code == 200 and "private upstream" not in r.text
    data = r.json()
    assert data["degraded"] and data["ticket_id"] and not data["agents"]
    assert (await http.get("/tickets/" + data["ticket_id"], headers=token(OWNER))).json()[
        "reason"
    ] == "failed"


async def test_one_provider_call_classifies_and_extracts_entities(live):
    _, runtime, provider = live
    result = await runtime.chat.pipeline.orch.recognizer.recognize("订单123退款")
    assert len(provider.calls) == 1
    assert result.entities == {"order_id": ["123"]} and not result.provider_failed


async def test_user_declines_handoff_on_generation_failure(live):
    http, _, provider = live
    provider.fail_agent = True
    reply = await http.post(
        "/chat", headers=token(OWNER), json={"message": "不要转人工，退款能多久到账"}
    )
    assert reply.json()["degraded"] and not reply.json()["escalated"]
    assert (await http.get("/tickets", headers=token(ADMIN))).json() == []


async def test_rewrites_cannot_discard_operation_requested_by_user(live):
    http, _, _ = live
    # The provider fixture returns broad refund queries for every rewrite.
    result = await http.post("/search", headers=token(OWNER), params={"query": "怎么注销账户"})
    assert not result.json()["results"]


async def test_priority_handoff_avoids_model_and_retrieval_even_on_long_sessions(live, monkeypatch):
    http, runtime, provider = live

    async def unexpected(*args, **kwargs):
        raise AssertionError("优先请求不应访问情景记忆")

    monkeypatch.setattr(runtime.memory, "get_context", unexpected)
    body = {"message": "紧急，转人工", "conv_id": "priority"}
    ids = set()
    for _ in range(9):
        reply = (await http.post("/chat", headers=token(OWNER), json=body)).json()
        ids.add(reply["ticket_id"])
    assert len(ids) == 1 and not provider.calls
    ticket_id = ids.pop()
    provider.ticket_id = ticket_id
    body["message"] = "查询转人工的紧急工单 " + ticket_id
    result = (await http.post("/chat", headers=token(OWNER), json=body)).json()
    assert "open" in result["response"] and not result["escalated"]


async def test_admin_transition_records_actor(live):
    http, _, _ = live
    created = await http.post("/chat", headers=token(OWNER), json={"message": "转人工"})
    ticket_id = created.json()["ticket_id"]
    changed = await http.patch(
        "/tickets/" + ticket_id,
        headers=token(ADMIN),
        json={"status": "in_progress", "version": 1},
    )
    assert changed.status_code == 200
    events = (await http.get("/tickets/" + ticket_id, headers=token(OWNER))).json()["events"]
    assert events[-1]["actor"] == "admin"
