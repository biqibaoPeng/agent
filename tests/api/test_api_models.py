import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from api.factory import create_app
from api.schemas import BatchDocInput, ChatRequest
from echomind.config import Settings


def test_chat_request_strips_text_and_rejects_empty_message():
    assert ChatRequest(message="  hello  ").message == "hello"
    with pytest.raises(ValidationError):
        ChatRequest(message="   ")


def test_batch_documents_are_bounded():
    with pytest.raises(ValidationError):
        BatchDocInput(documents=[])
    with pytest.raises(ValidationError):
        BatchDocInput(documents=[{"title": "x", "content": ""}])


async def test_no_lifespan_ready():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(Settings())), base_url="http://test"
    ) as http:
        assert (await http.get("/ready")).status_code == 503


async def test_probes_and_invalid_requests(demo, monkeypatch):
    http, runtime = demo
    assert (await http.get("/health")).json()["status"] == "ok"
    assert (await http.get("/ready")).json()["status"] == "ready"
    assert "/tickets" in (await http.get("/openapi.json")).json()["paths"]

    async def down():
        raise ConnectionError("private detail")

    monkeypatch.setattr(runtime.memory, "ping", down)
    assert (await http.get("/ready")).status_code == 503
    for payload in [
        {"message": " "},
        {"message": "x" * 4001},
        {"message": "no\x00"},
        {"message": "x", "user_id": "a:b"},
    ]:
        res = await http.post("/chat", json=payload)
        assert res.status_code == 422 and "input" not in res.text
    for params in [{"query": " "}, {"query": "hi", "top_k": 21}, {"query": "x", "top_k": 0}]:
        assert (await http.post("/search", params=params)).status_code == 422


async def test_security_headers_host_policy_and_body_limit(demo):
    http, runtime = demo
    health = await http.get("/health")
    assert health.headers["X-Content-Type-Options"] == "nosniff"
    assert health.headers["X-Frame-Options"] == "DENY"
    assert health.headers["Referrer-Policy"] == "no-referrer"
    assert health.headers["Permissions-Policy"] == "camera=(), geolocation=(), microphone=()"
    oversized = await http.post(
        "/chat",
        content=b"x",
        headers={"Content-Length": str(runtime.settings.max_request_bytes + 1)},
    )
    assert oversized.status_code == 413


async def test_configured_host_policy_rejects_unknown_host():
    from api.factory import create_app

    app = create_app(Settings(allowed_hosts=["allowed.test"]))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://allowed.test"
    ) as http:
        assert (await http.get("/health")).status_code == 200
        assert (await http.get("/health", headers={"host": "evil.test"})).status_code == 400


async def test_live_forwarded_https_gets_hsts():
    from api.factory import create_app

    app = create_app(
        Settings(
            mode="live",
            model="test-model",
            api_key="test-key",
            admin_key="c" * 24,
            users={"alice": "a" * 24},
            allowed_hosts=["allowed.test"],
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://allowed.test"
    ) as http:
        response = await http.get("/health", headers={"x-forwarded-proto": "https"})
        assert response.status_code == 200
        assert response.headers["Strict-Transport-Security"].startswith("max-age=31536000")


async def test_end_to_end_retrieval_and_metrics(demo):
    http, runtime = demo
    response = await http.post("/chat", json={"message": "你好"})
    data = response.json()
    assert data["request_id"] == response.headers["X-Request-ID"]
    assert not data["knowledge_used"]
    assert data["intent"] == "greeting"
    assert 0 <= data["confidence"] <= 1
    assert data["urgency"] == "low"
    assert isinstance(data["entities"], dict)
    for msg in ["申请退款", "那多久能到账？"]:
        result = (
            await http.post("/chat", json={"message": msg, "conv_id": data["conv_id"]})
        ).json()
        assert result["sources"][0]["title"] == "退款政策"
        assert result["agent_type"] == "billing"
        assert "5-7" in result["response"] and result["mode"] == "demo"
    assert result["latency_ms"] > 0
    dual = (await http.post("/chat", json={"message": "登录报错且重复扣款"})).json()
    assert dual["agents"] == ["technical", "billing"] and "凭证" in dual["response"]
    assert (await http.get("/monitor")).json()["tool_stats"]["knowledge_search"]["total"] >= 2
    metrics = (await http.get("/metrics")).text
    assert 'echomind_chat_requests_total{status="ok"} 4.0' in metrics
    assert "echomind_chat_duration_seconds_count 4.0" in metrics
    skills = (await http.get("/skills")).json()
    assert skills["count"] == 4 and not skills["errors"]
    assert "物流配送支持规范" in {s["name"] for s in skills["skills"]}
    assert (await http.post("/skills/reload")).status_code == 200


async def test_ingestion_cache_idempotency_and_upload(demo):
    http, _ = demo
    query = {"query": "云鹤运单", "top_k": 1}
    assert not (await http.post("/search", params=query)).json()["results"]
    doc = {"title": "云鹤运单", "content": "云鹤运单" + "甲" * 80 + "新政策"}
    before = (await http.get("/knowledge/stats")).json()["total_chunks"]
    response = await http.post("/knowledge/add", json={"documents": [doc, doc]})
    assert response.json() == {"added_chunks": 1, "total_chunks": before + 1}
    assert (await http.post("/knowledge/add", json={"documents": [doc]})).json()[
        "added_chunks"
    ] == 0
    assert (await http.post("/search", params=query)).json()["results"][0]["content"] == doc[
        "content"
    ]
    doc["content"] += "修订说明"
    assert (
        await http.post("/knowledge/upload", files={"file": ("a.JSON", json.dumps([doc]))})
    ).json()["added_chunks"] == 1
    assert (
        await http.post("/knowledge/upload", files={"file": ("指引.md", "快递指南")})
    ).status_code == 200
    for name, content, code in [
        ("x.jpg", b"abc", 415),
        ("x.json", b"{}", 400),
        ("x.txt", b"\xff", 400),
        ("x.json", "[{}]", 400),
        ("x.txt", b"x" * (10 * 1024 * 1024 + 1), 413),
    ]:
        assert (
            await http.post("/knowledge/upload", files={"file": (name, content)})
        ).status_code == code


async def test_escalation_is_persistent_and_versioned(demo):
    http, runtime = demo
    payload = dict(message="紧急，应用报错还扣款，转人工", conv_id="same", user_id="user")
    replies = await asyncio.gather(*(http.post("/chat", json=payload) for _ in range(5)))
    ids = {r.json()["ticket_id"] for r in replies}
    assert len(ids) == 1
    receipts = [r.json()["response"] for r in replies]
    assert sum("已登记人工处理工单" in s for s in receipts) == 1
    assert sum("未重复提交" in s for s in receipts) == 4
    assert all("待人工受理" in s for s in receipts)
    ticket = ids.pop()
    assert ticket and replies[0].json()["trace"] == ["intent", "create_ticket"]
    assert replies[0].json()["urgency"] == "critical"
    assert 0 <= replies[0].json()["confidence"] <= 1
    assert isinstance(replies[0].json()["entities"], dict)
    assert len((await http.get("/tickets")).json()) == 1
    url = "/tickets/" + ticket
    assert (await http.patch(url, json={"status": "resolved", "version": 1})).status_code == 409
    claim = await asyncio.gather(
        *(http.patch(url, json={"status": "in_progress", "version": 1}) for _ in range(2))
    )
    assert sorted(r.status_code for r in claim) == [200, 409]
    repeat = (await http.post("/chat", json=payload)).raise_for_status().json()
    assert repeat["ticket_id"] == ticket
    assert "人工处理中" in repeat["response"] and "未重复提交" in repeat["response"]
    command = next(line for line in repeat["response"].splitlines() if line.startswith("查询工单 "))
    lookup = (
        (await http.post("/chat", json=dict(payload, message=command))).raise_for_status().json()
    )
    assert lookup["trace"] == ["intent", "ticket_status"] and "in_progress" in lookup["response"]
    assert (await http.patch(url, json={"status": "resolved", "version": 1})).status_code == 409
    assert (await http.patch(url, json={"status": "resolved", "version": 2})).status_code == 200
    assert [e["status"] for e in (await http.get(url)).json()["events"]] == [
        "open",
        "in_progress",
        "resolved",
    ]
    assert (await http.get("/tickets/no-such-id")).status_code == 404
    other = (
        await http.post("/chat", json=dict(message="查询工单" + ticket, user_id="other"))
    ).json()
    assert "未找到" in other["response"]
    own = (
        await http.post(
            "/chat", json=dict(message="查询工单" + ticket, user_id="user", conv_id="same")
        )
    ).json()
    assert "resolved" in own["response"]
    assert own["ticket_id"] is None and not own["escalated"]
    assert own["trace"] == ["intent", "ticket_status"]
    assert not (await http.get("/tickets")).json()
    missing = (await http.post("/chat", json={**payload, "message": "工单状态怎么样"})).json()
    assert "工单号" in missing["response"] and not missing["escalated"]
    assert (await http.post("/chat", json=payload)).json()["ticket_id"] != ticket


async def test_timeout_and_sanitized_error(demo, monkeypatch):
    http, runtime = demo

    async def slow(*args, **kwargs):
        await asyncio.sleep(1)

    monkeypatch.setattr(runtime.chat, "settings", Settings(chat_timeout=0.01))
    monkeypatch.setattr(runtime.memory, "get_context", slow)
    assert (await http.post("/chat", json={"message": "你好"})).status_code == 504

    async def broken(*args, **kwargs):
        raise ValueError("sensitive message")

    monkeypatch.setattr(runtime.memory, "get_context", broken)
    r = await http.post("/chat", json={"message": "你好"})
    assert (
        r.status_code == 500
        and "sensitive" not in r.text
        and r.headers["X-Request-ID"] == r.json()["request_id"]
    )


async def test_demo_evaluation_read_only(demo):
    http, _ = demo
    report = (await http.post("/eval/run")).json()
    assert report["judge"] == "keyword"
    assert report["total"] == 8 and report["pass_rate"] == 1, report
    assert report["results"][0]["metadata"]["total"] == 8
    assert "knowledge_search" in report["results"][-2]["metadata"]["trace"]
    assert (await http.get("/tickets")).json() == []
    assert (await http.get("/monitor")).json()["agent_stats"]["general_0"]["total"] == 0
    for case in [
        dict(intent_cases=[], dialog_cases=[]),
        dict(dialog_cases=[{}]),
        dict(dialog_cases=[{"question": "q"}]),
        dict(intent_cases=[{"message": "a", "expected_intent": "bad"}]),
    ]:
        assert (await http.post("/eval/run", json=case)).status_code == 422
    fail = await http.post(
        "/eval/run",
        json={"intent_cases": [], "dialog_cases": [{"question": "你好", "expected": ["不会命中"]}]},
    )
    assert fail.json()["pass_rate"] == 0


def test_settings_rejects_malformed_user_tokens(monkeypatch):
    from echomind.config import Settings

    monkeypatch.setenv("ECHOMIND_MODE", "demo")
    monkeypatch.setenv("ECHOMIND_USERS", "[")
    with pytest.raises(ValueError, match="ECHOMIND_USERS"):
        Settings.from_env()
    monkeypatch.setenv("ECHOMIND_USERS", "[]")
    with pytest.raises(ValueError, match="ECHOMIND_USERS"):
        Settings.from_env()
