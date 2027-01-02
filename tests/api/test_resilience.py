import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from echomind.agents.skills import SkillManager
from echomind.evaluation.judge import LLMJudge
from echomind.intent.models import IntentCategory
from echomind.intent.recognizer import IntentRecognizer
from echomind.observability.performance import AnomalyDetector, PerformanceMonitor
from echomind.providers.client import extract_text_content
from echomind.tools.contracts import CircuitBreaker, CircuitState, Tool
from echomind.tools.manager import ToolManager


def llm(response):
    return SimpleNamespace(
        messages=SimpleNamespace(
            create=AsyncMock(
                return_value=SimpleNamespace(content=[{"type": "text", "text": response}])
            )
        )
    )


def test_blocks():
    assert (
        extract_text_content(
            ["a", {"type": "tool_use", "text": "unused"}, SimpleNamespace(text="b")]
        )
        == "a\nb"
    )


async def test_rewrite_dedup_and_partial_rerank():
    client = llm('["a","b","a","",1,"c","d"]')
    manager = ToolManager("", client=client)
    assert await manager.rewrite_query("q") == ["q", "a", "b", "c"]

    async def search(params, ctx):
        return [
            {"content": "one", "score": 0.8 if params["query"] == "a" else 0.1},
            {"content": "two", "score": 0.7},
            {"content": "three", "score": 0.3},
        ]

    manager.register(Tool("kb", "", search, {}))
    client.messages.create.side_effect = [
        SimpleNamespace(content=['["a"]']),
        SimpleNamespace(content=["[true,1,1,-1,300]"]),
    ]
    result = await manager.search_with_rewrite("kb", "q", top_k=2)
    assert result.reranked
    assert [d["content"] for d in result.data] == ["two", "one"]
    assert result.data[1]["score"] == 0.8


async def test_fallback_is_never_evidence():
    manager = ToolManager("")

    async def broken(*args):
        raise RuntimeError("upstream data")

    tool = Tool(
        "kb", "", broken, {}, fallback=lambda *args: [{"content": "not evidence", "fallback": True}]
    )
    manager.register(tool)
    result = await manager.search_with_rewrite("kb", "q")
    assert result.success is False and not result.data
    assert tool.stats.failed == 1 and "upstream" not in result.error


async def test_invalid_input_does_not_trip_and_half_open_cancellation():
    async def hanging(params, ctx):
        await asyncio.sleep(30)

    manager = ToolManager("")
    tool = Tool(
        "echo",
        "",
        hanging,
        {"required": ["n"], "properties": {"n": {"type": "integer"}}},
        timeout_s=0.01,
    )
    manager.register(tool)
    tool.breaker = CircuitBreaker(1, 0)
    assert not (await manager.call("echo", {"n": True})).success
    assert tool.breaker.state == CircuitState.CLOSED
    assert not (await manager.call("echo", {"n": 1})).success
    assert tool.breaker.state == CircuitState.OPEN
    tool.timeout_s = 2
    probe = asyncio.create_task(manager.call("echo", {"n": 1}))
    await asyncio.sleep(0)
    assert tool.breaker.state == CircuitState.HALF_OPEN
    assert not (await manager.call("echo", {"n": 1})).success
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe
    assert tool.breaker.state == CircuitState.OPEN
    tool.handler = AsyncMock(return_value=42)
    assert (await manager.call("echo", {"n": 1})).data == 42
    assert tool.breaker.state == CircuitState.CLOSED


async def test_cache_excludes_context_and_invalidates_inflight():
    manager = ToolManager("")
    ready = asyncio.Event()
    done = asyncio.Event()

    async def handler(params, ctx):
        ready.set()
        await done.wait()
        return [ctx]

    manager.register(Tool("cache", "", handler, {}, cache_ttl=60))
    pending = asyncio.create_task(manager.call("cache", {}))
    await ready.wait()
    manager.invalidate()
    done.set()
    await pending
    first = await manager.call("cache", {})
    assert not first.cached
    first.data.clear()
    assert (await manager.call("cache", {})).data == [None]
    assert (await manager.call("cache", {}, {"id": "b"})).data == [{"id": "b"}]
    manager.unregister("cache")
    assert not (await manager.call("cache", {})).success


async def test_model_malformed_output_does_not_poison_cache():
    client = llm('{"intent":"query","confidence":"NaN"}')
    rec = IntentRecognizer("", client=client)
    first = await rec.recognize("今天的发票怎么开")
    assert first.intent == IntentCategory.BILLING
    assert rec.cache_stats["size"] == 0
    assert rec._clamp_confidence(float("nan")) == 0
    assert rec._cache_key("a" * 201 + "x") != rec._cache_key("a" * 201 + "y")
    assert (
        await rec.recognize("转人工，我的退款和登录报错很紧急")
    ).intent == IntentCategory.ESCALATION


@pytest.mark.parametrize(
    "response", ["{}", '{"relevance":1,"accuracy":2,"helpfulness":1,"completeness":1}', "invalid"]
)
async def test_judge_fails_closed(response):
    scores = await LLMJudge(llm(response), "model").judge("x", "y")
    assert scores.judge_failed and scores.overall == 0


def test_skill_reload_is_atomic_and_prompt_bounded(tmp_path):
    (tmp_path / "one.json").write_text(json.dumps({"name": "one", "content": "a" * 200}))
    manager = SkillManager(str(tmp_path), max_prompt_chars=70)
    manager.load()
    assert len(manager.prompt_for("hi")) == 70
    (tmp_path / "one.json").write_text("not valid")
    manager.reload()
    assert manager.errors and manager.skills[0].name == "one"


async def test_monitor_recovery_and_penalty():
    stats = {
        "technical_0": {"total": 20, "success_rate": 0.5, "avg_ms": 4000, "routing_score": 0.7}
    }
    penalties = {}
    orch = SimpleNamespace(get_stats=lambda: stats, update_routing_penalties=penalties.update)
    tools = SimpleNamespace(get_stats=lambda: {})
    m = PerformanceMonitor(orch, tools)
    await m._collect()
    await m._collect()
    assert penalties["technical_0"] > 0
    assert len(m.summary()["active_alerts"]) == 2
    assert m.summary()["suggestions"]
    json.dumps(m.summary())
    stats["technical_0"].update(success_rate=1, avg_ms=2)
    await m._collect()
    assert penalties["technical_0"] == 0 and not m.summary()["active_alerts"]
    detector = AnomalyDetector(window=12)
    for _ in range(12):
        detector.record("latency", 1)
    assert detector.record("latency", 100)
