"""Only a clearly read-only owner question may bypass the general classifier."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from echomind.agents.models import Request
from echomind.agents.orchestrator import AgentOrchestrator
from echomind.application.pipeline import Pipeline
from echomind.intent.models import IntentCategory, IntentResult, UrgencyLevel
from echomind.memory import personal_recall
from tests.provider import OWNER, live_settings, token
from tests.session import session


@pytest.mark.parametrize(
    "message",
    [
        "回忆一下我之前说的提醒方式是什么？",
        "上次我说的茶叶品牌是哪家？",
        "刚才我的主题颜色选了什么？",
        "之前我提过的会议室在哪",
        "What color did I choose last time?",
        "Which language did I say I used previously?",
    ],
)
def test_narrow_read_only_questions(message):
    assert personal_recall.explicit_question(message)


@pytest.mark.parametrize(
    "message",
    [
        "我之前用的是哪个提醒渠道？麻烦切换到短信。",
        "我刚才提过会议室是什么？下午通知我。",
        "我上次选的颜色是什么？把它改成深蓝色",
        "我之前说过哪个品牌？请帮我订阅。",
        "我之前用的主题是什么？删除之前的记录。",
        "不要查看我之前的记录。我喜欢哪种颜色？",
        "我上次使用的验证码是什么？",
        "上次我说的密码是哪个？",
        "请问我之前提到同事的电话号是多少",
        "我上次的退款金额是多少？",
        "我之前说的颜色是什么？把我的订单改成蓝色",
        "我之前喜欢苹果，请推荐什么手机合适？",
        "我上次用哪个邮箱？",
        "你还记得我同事小李的工位在哪吗？",
        "What did I choose last time? Send it to my colleague.",
        "Which theme did I use previously? Change it to blue.",
        "Delete my history and tell me what it contained.",
    ],
)
def test_actions_private_facts_and_other_people_do_not_enter_the_reader(message):
    assert not personal_recall.eligible(message)
    assert not personal_recall.explicit_question(message)


async def test_classifier_cannot_turn_explicit_owner_recall_into_an_account_action(
    tmp_path, local_embeddings, monkeypatch
):
    client = SimpleNamespace(
        messages=SimpleNamespace(
            create=AsyncMock(return_value=SimpleNamespace(content=['{"index":0,"value":"站内信"}']))
        )
    )
    async with session(live_settings(tmp_path), client) as (http, rt):
        await rt.memory.add_turn("alice", "c", "我的提醒方式是站内信。", "不能引用的助理文字")
        recognize = AsyncMock(
            return_value=IntentResult(
                IntentCategory.ACCOUNT, 0.95, UrgencyLevel.LOW, {}, "test", 0.1
            )
        )
        monkeypatch.setattr(rt.chat.pipeline.orch.recognizer, "recognize", recognize)
        result = await http.post(
            "/chat",
            headers=token(OWNER),
            json={"conv_id": "c", "message": "我刚才选的提醒方式是什么？"},
        )
        row = result.raise_for_status().json()
        assert row["trace"] == ["intent", "memory_recall", "memory_supported"]
        assert row["intent"] == "query" and row["response"] == "站内信"
        assert not row["sources"] and not row["ticket_id"] and not row["degraded"]
        recognize.assert_not_awaited()
        client.messages.create.assert_awaited_once()
        sent = json.dumps(client.messages.create.call_args.kwargs, ensure_ascii=False)
        assert "不能引用的助理文字" not in sent and "站内信" in sent
        assert "tools" not in client.messages.create.call_args.kwargs


@pytest.mark.parametrize(
    "scenario", ["urgent", "guest", "order", "degraded", "workflow", "critical-ticket"]
)
async def test_other_paths_still_call_the_recognizer(monkeypatch, scenario):
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock()))
    orch = AgentOrchestrator(
        api_key="", client=client, evidence_policy="verified", intent_strategy="retrieval"
    )
    tools = SimpleNamespace()
    req = Request("我之前用的提醒方式是什么？", "u", "t", recall_records=["我的提醒方式是台历。"])
    workflow = None
    if scenario == "urgent":
        req.message = "紧急！" + req.message
    if scenario == "critical-ticket":
        req.message += "请转人工"
    if scenario == "guest":
        req.user_id = "guest:a"
    if scenario == "order":
        req.entities = {"order_id": ["655"]}
    if scenario == "degraded":
        req.memory_degraded = True
    if scenario == "workflow":
        workflow = SimpleNamespace(begin_turn=lambda _: None)
    recognize = AsyncMock(
        return_value=IntentResult(
            IntentCategory.ESCALATION, 0.95, UrgencyLevel.HIGH, {}, "test", 0.1
        )
    )
    monkeypatch.setattr(orch.recognizer, "recognize", recognize)
    result = await Pipeline(orch, tools, shipping_workflow=workflow).run(req)
    recognize.assert_awaited_once()
    assert "memory_recall" not in req.trace
    # The mocked classifier always says escalation. Only two messages actually
    # contain permission or a critical signal. The other four need confirmation.
    if scenario in ("urgent", "critical-ticket"):
        assert result.escalated and "handoff_confirmation" not in req.trace
    else:
        assert not result.escalated and not result.reason
        assert "handoff_confirmation" in req.trace and "未创建工单" in result.response
    client.messages.create.assert_not_called()
