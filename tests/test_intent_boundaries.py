"""Consent and business scope boundaries that are independent of Live model phrasing."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.agent_orchestrator import AgentType, OrchestratorResult, Request
from api.service import Pipeline
from core.intent_boundaries import commerce_intent, handoff_inquiry
from core.intent_recognizer import IntentCategory, IntentRecognizer
from scripts.check_handoff_consent import cases, check


@pytest.mark.parametrize("message", cases()["transfer"])
async def test_only_explicit_requests_skip_the_model_for_handoff(message):
    recognizer = IntentRecognizer("", client=SimpleNamespace(), intent_strategy="retrieval")
    assert recognizer.priority_intent(message) == IntentCategory.ESCALATION
    assert (await recognizer.recognize(message)).intent == IntentCategory.ESCALATION


@pytest.mark.parametrize("group", ["information", "decline", "other"])
async def test_dont_treat_mentions_as_consent(group):
    recognizer = IntentRecognizer("", intent_strategy="retrieval")
    for message in cases()[group]:
        assert recognizer.priority_intent(message) != IntentCategory.ESCALATION
        assert (await recognizer.recognize(message)).intent != IntentCategory.ESCALATION


async def test_committed_tickets_follow_consent():
    report = await check()
    assert report["total"] == report["passed"] == 54
    assert report["false_positive"] == report["missed"] == 0
    assert report["events"] == report["tickets"] == len(cases()["transfer"])


@pytest.mark.parametrize(
    "message,expected",
    [
        ("请转人工，我想问物流要几天", False),
        ("我想了解如何转人工", True),
        ("人工客服多少钱，给我转人工", False),
        ("How much does it cost to speak with an agent?", True),
        ("I have a question about my order number.", False),
        ("Is it possible to pay by credit card?", False),
    ],
)
def test_information_must_describe_the_handoff(message, expected):
    assert handoff_inquiry(message) == expected


@pytest.mark.parametrize(
    "text,prior,want",
    [
        ("Can I use cash on delivery?", "query", "billing"),
        ("Can I pay in four installments?", "other", "billing"),
        ("How do I apply for an exchange?", "query", "billing"),
        ("Do you deliver frozen cod fillets?", "query", "query"),
        ("Is this EMI shielding designed for industrial use?", "query", "query"),
        ("Please cancel my COD order.", "request", "request"),
        ("I'd like to place a prepaid order.", "query", "request"),
        ("Can you customize the length?", "query", "request"),
        ("I don't want a custom size.", "query", "query"),
        ("The delivery is very late.", "query", "complaint"),
        ("What if my parcel is delayed?", "query", "query"),
        ("What is the price of a replacement part?", "query", "query"),
        ("Could you recommend an alternative?", "request", "query"),
        ("Please notify me when the price changes.", "request", "request"),
        ("请给我推荐一款适合新手的产品", "request", "query"),
        ("这个订单是否也能分期付款？", "query", "billing"),
        ("帮我修改配送地址，顺便看看价格", "request", "request"),
        ("我想要两件定制尺寸的衣服", "query", "request"),
        ("The EMI form crashes the app.", "technical", "technical"),
        ("I was charged but my order is late.", "billing", "billing"),
        ("I forgot my password. Can I pay later?", "account", "account"),
        ("Can I talk to your manager about a return?", "other", "other"),
    ],
)
def test_resolve_only_clear_cross_category_conflicts(text, prior, want):
    assert commerce_intent(text, prior) == want


@pytest.mark.parametrize(
    "message", ["人工客服什么时候在线？", "不要转人工，帮我核实订单", "需要人工协助吗"]
)
async def test_model_suggestions_dont_commit_tickets(message):
    req = Request(message, "alice", "c1")
    result = OrchestratorResult(
        req.request_id,
        "建议转人工。",
        AgentType.GENERAL,
        IntentCategory.QUERY,
        escalated=True,
        reason="agent",
        agents=["general"],
    )
    orch = SimpleNamespace(recognizer=IntentRecognizer(""), run=AsyncMock(return_value=result))
    tools = SimpleNamespace(
        search_with_rewrite=AsyncMock(
            return_value=SimpleNamespace(
                success=True, data=[], direct=False, budget_stage=None, reranked=False
            )
        )
    )
    res = await Pipeline(orch, tools).run(req)
    assert not res.escalated
    assert not res.reason


async def test_default_retrieval_resolves_conflict_without_changing_entities_or_calls():
    create = AsyncMock(
        return_value=SimpleNamespace(
            content=[
                {
                    "type": "text",
                    "text": '{"intent":"query","confidence":0.91,"entities":{"product":["coat"]}}',
                }
            ]
        )
    )
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    recognizer = IntentRecognizer("", client=client, intent_strategy="retrieval")
    question = "Can I pay in installments for a coat?"
    result = await recognizer.recognize(question)
    assert result.intent == IntentCategory.BILLING and result.entities["product"] == ["coat"]
    assert result.confidence <= 0.8
    assert (await recognizer.recognize(question)) is result
    assert create.await_count == 1
