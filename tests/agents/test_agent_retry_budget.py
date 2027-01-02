"""A failed specialist must not spend the whole request on a second generation."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fakeredis.aioredis import FakeRedis

from echomind.agents.models import AgentType
from echomind.config import Settings
from echomind.intent.models import IntentCategory, IntentResult, UrgencyLevel
from echomind.tools.contracts import ToolResult
from tests.session import session


@pytest.mark.parametrize(
    "scenario", ["late_failure", "stalled_retry", "early_retry", "mandatory_stall"]
)
async def test_bounded_second_attempt_keeps_the_eighth_turn(tmp_path, local_embeddings, scenario):
    settings = Settings(
        mode="live",
        provider="openai",
        allowed_hosts=["test"],
        model="fixture",
        api_key="fixture",
        base_url="https://example.invalid/v1",
        admin_key="a" * 26,
        users={"owner": "u" * 26},
        chat_timeout=1.8,
        data_dir=tmp_path,
    )
    summary = AsyncMock(return_value=SimpleNamespace(content=["- 用户常用竖排。"]))
    async with session(settings, SimpleNamespace(messages=SimpleNamespace(create=summary))) as (
        http,
        rt,
    ):
        mem = rt.memory
        mem._redis = FakeRedis(decode_responses=True)
        for j in range(7):
            assert not await mem.add_turn(
                "owner", "topic", "我常用竖排。" if not j else f"问{j}", "收到"
            )
        orch = rt.chat.pipeline.orch
        orch.recognizer.recognize = AsyncMock(
            return_value=IntentResult(IntentCategory.BILLING, 1.0, UrgencyLevel.LOW, {}, "trial", 0)
        )
        rt.tools.search_with_rewrite = AsyncMock(
            return_value=ToolResult(True, [], "knowledge_search")
        )
        calls = []
        stopped = asyncio.Event()

        async def specialist(req):
            if scenario == "mandatory_stall":
                await asyncio.Event().wait()
            if scenario == "late_failure":
                await asyncio.sleep(
                    max(0, req.optional_retrieval_until - asyncio.get_running_loop().time()) + 0.015
                )
            raise TimeoutError("provider unavailable")

        async def backup(req):
            calls.append(req.request_id)
            if scenario == "early_retry":
                return "可以核实退款进度。"
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        orch._best_agent(AgentType.BILLING)._call_llm = specialist
        orch._best_agent(AgentType.GENERAL)._call_llm = backup
        result = await http.post(
            "/chat",
            headers={"Authorization": "Bearer " + "u" * 26},
            json={"conv_id": "topic", "message": "退款申请多久能审核？"},
        )
        messages = await mem._get_working_memory("owner", "topic")
        assert not rt.tickets.queue("open", 10, 0)
        if scenario == "mandatory_stall":
            assert result.status_code == 504 and not calls and len(messages) == 14
            summary.assert_not_called()
            return
        assert result.status_code == 200
        body = result.json()
        assert body["degraded"] and not body["escalated"] and not body["ticket_id"]
        assert len(messages) == 6 and messages[-1].content == body["response"]
        assert (await mem.get_context("owner", "topic")).summary == "- 用户常用竖排。"
        summary.assert_awaited_once()
        if scenario == "early_retry":
            assert calls == [body["request_id"]] and "核实退款" in body["response"]
            assert "fallback_budget_exhausted" not in body["trace"]
        else:
            assert not body["agents"] and not body["sources"]
            assert (
                "answer_unavailable" in body["trace"]
                and "fallback_budget_exhausted" in body["trace"]
            )
            assert stopped.is_set() == (scenario == "stalled_retry")
            assert len(calls) == int(scenario == "stalled_retry")
