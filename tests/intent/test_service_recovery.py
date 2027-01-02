"""Contact intent, commerce scope, and the boundary between confirmation and consent."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from benchmarks.intent import intent_focus as study
from echomind.config import Settings
from echomind.evaluation.models import IntentTestCase
from echomind.intent.models import IntentCategory
from echomind.intent.recognizer import IntentRecognizer
from echomind.intent.recovery import breakdown_evidence, commerce_review, contact_intent
from echomind.intent.support import Vote
from tests.session import session


@pytest.mark.parametrize(
    "text",
    [
        "I cannot reach an operator",
        "I can't chat with a representative",
        "I'm unable to speak to a person",
        "I cannot talk with anassistant.",
        "I don't want to chat with a bot, direct me to a real person",
        "I can't get in touch with a huamn agnet",
        "Is it possible to pseak with a real person?",
        "Need help speaking to a represantative",
        "Could I chat with a specialist?",
        "人工客服一直接不通",
        "我联系不上真人客服",
        "不想跟机器人聊，请转给客服主管",
    ],
)
async def test_indirect_request_requires_confirmation_even_without_a_model(text):
    assert contact_intent(text)
    rec = IntentRecognizer("", intent_strategy="retrieval", client=Mock())
    assert not rec.permits_handoff(text)
    result = await rec.recognize(text)
    assert result.intent == IntentCategory.ESCALATION
    assert result.confidence < 1 and not rec.client.mock_calls


@pytest.mark.parametrize(
    "text",
    [
        "Please do not put me through to an operator",
        "I don't need to speak with an agnet.",
        "I never want a person",
        "I am unable to talk to a doctor",
        "Can't talk to somebody tomorrow",
        "Can I reach a person if it happens again?",
        "I already contacted a representative",
        "I can't speak to an agent. Don't transfer me.",
        "I don't want to talk to a bot or a human",
        "Can you get me the operator's phone number?",
        "Do you have a way to call customer service?",
        "What is the fee to reach a live assistant?",
        "I need assistance writing a comment about this agent",
        "I am trying to contact a travel agent",
        "我不需要真人客服，别联系人工客服",
        "如果人工客服联系不上怎么办",
        "我昨天联系不上人工客服",
        "如何联系人工客服",
        "联系不上人工智能助手",
        "想看看人工智能的演示",
        "A" * 400 + " can't talk to a person",
    ],
)
def test_contact_boundary(text):
    assert not contact_intent(text)


@pytest.mark.parametrize(
    "text,previous,expected",
    [
        ("Help me reach customer support", "other", "query"),
        ("I need tips on contacting customer service", "other", "query"),
        ("I want to contact support to cancel my order", "request", "request"),
        ("I want to buy some office chairs", "request", "query"),
        ("I want to buy it now and place the order", "request", "request"),
        ("If I place an order, will delivery be available?", "request", "query"),
        ("Could I get delivery before noon?", "query", "request"),
        ("Can you tell me the cost of a custom size?", "query", "query"),
        ("Is a trial offered on a custom size?", "query", "query"),
        ("Can I get delivery by Friday if I order today?", "query", "query"),
        ("Can I add two things to my order?", "other", "request"),
        ("Please help me with posting my feedback", "query", "feedback"),
        ("Help me with sending my complaint", "complaint", "complaint"),
        ("Is someone reviewing my payment?", "billing", "billing"),
        ("能帮我预约送货吗", "query", "request"),
        ("如何预约送货", "query", "query"),
        ("请告诉我怎么联系客服中心", "other", "query"),
    ],
)
def test_business_priority(text, previous, expected):
    assert commerce_review(text, previous) == expected


@pytest.mark.parametrize(
    "text",
    [
        "I am unhappy with this service",
        "My product is useless",
        "Your website is unusable and useless",
        "The tracking number for my parcel is useless",
        "I'd like a refund, your service is pathetic",
        "I am filing a complaint about your pathetic service",
        "Please don't hand me over, service is hopeless",
        "Do you think this support chat is unhelpful?",
        "This is an unacceptable delivery delay",
        "Your service is not useless",
        "Complaint",
    ],
)
def test_ordinary_complaints_are_not_contact(text):
    assert not breakdown_evidence(text, "complaint")


async def test_breakdown_requires_support_and_is_reversible(monkeypatch):
    text = "Your support is absolutely useless."
    assert breakdown_evidence(text, "complaint")
    assert not breakdown_evidence(text, "query")
    bank = Mock(contrasts=None)
    for share, sim, enabled, label in [
        (0.95, 0.82, True, "escalation"),
        (0.89, 0.85, True, "complaint"),
        (0.99, 0.66, True, "complaint"),
        (0.96, 0.91, False, "complaint"),
    ]:
        bank.vote.return_value = Vote("escalation", share, sim)
        rec = IntentRecognizer(
            "", intent_strategy="retrieval", support=bank, service_recovery=enabled
        )
        monkeypatch.setattr(
            rec, "_vote_with_confidence", lambda *_: (IntentCategory.COMPLAINT, 0.92)
        )
        assert (await rec.recognize(text)).intent.value == label
        assert not rec.permits_handoff(text)
        assert (
            await rec.recognize(text, [{"role": "user", "content": "Previous"}])
        ).intent.value == "complaint"


async def test_contact_pair_reuses_identical_live_request_and_counts_skipped_call():
    reply = SimpleNamespace(
        content=[dict(type="text", text='{"intent":"other","confidence":0.86}')]
    )
    provider = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=reply)))
    case = IntentTestCase("I can't speak to an operator", "escalation")
    for index in (0, 1):
        row, confirm = await study.classify(provider, "test", case, index, None, current=True)
        assert row[1] == "escalation" and confirm
        assert row[2:4] == [True, False] and row[-1] == "completed"
    assert provider.messages.create.await_count == 2


async def test_switch_and_consent_at_http_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHOMIND_INTENT_SERVICE_RECOVERY", "false")
    assert not Settings.from_env().intent_service_recovery
    async with session(Settings(data_dir=tmp_path, intent_service_recovery=True)) as (
        http,
        runtime,
    ):
        assert runtime.chat.pipeline.orch.recognizer.service_recovery
        assert runtime.evaluator()._intent_evaluator._recognizer.service_recovery

        async def send(text):
            resp = await http.post("/chat", json={"message": text, "conv_id": "help"})
            return resp.raise_for_status().json()

        first = await send("我一直联系不上人工客服")
        assert not first["ticket_id"] and "handoff_confirmation" in first["trace"]
        assert not (await send("今天不用了，不要转人工"))["ticket_id"]
        with runtime.tickets.connection() as db:
            assert db.execute("select count(*) from ticket").fetchone()[0] == 0
        number = (await send("转人工"))["ticket_id"]
        assert number and (await send("转人工"))["ticket_id"] == number
