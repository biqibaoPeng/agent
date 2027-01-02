"""Independent topic, authorization and persisted-event assertions for support requests."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from benchmarks.intent import intent_focus as focus
from benchmarks.service.check_handoff_consent import cases, check, service_match, validate
from echomind.agents.models import Request
from echomind.agents.orchestrator import AgentOrchestrator
from echomind.config import Settings
from echomind.evaluation.models import IntentTestCase
from echomind.intent.models import IntentCategory, IntentResult, UrgencyLevel
from echomind.intent.recognizer import IntentRecognizer
from echomind.intent.service import (
    incomplete_contact,
    qualified_contact,
    service_label,
    wants_person,
)
from echomind.intent.support import Vote
from echomind.providers.openai_responses import ResponsesError
from tests.session import session


@pytest.mark.parametrize("review,fast", [(True, False), (False, True)])
async def test_rollbacks_are_independent_in_chat_and_evaluation(
    tmp_path, monkeypatch, review, fast
):
    monkeypatch.setenv("ECHOMIND_INTENT_SERVICE_REVIEW", str(review))
    monkeypatch.setenv("ECHOMIND_KNOWLEDGE_FAST_SEARCH", str(fast))
    config = Settings.from_env()
    assert config.intent_service_review is review and config.knowledge_fast_search is fast
    async with session(
        Settings(data_dir=tmp_path, intent_service_review=review, knowledge_fast_search=fast)
    ) as (http, runtime):
        assert runtime.kb.fast_search is fast
        assert runtime.chat.pipeline.orch.recognizer.service_review is review
        assert runtime.evaluator()._intent_evaluator._recognizer.service_review is review
        res = await http.post("/chat", json={"message": "Help me chat with an operator"})
        res.raise_for_status()
        assert ("handoff_confirmation" in res.json()["trace"]) == review
        assert not res.json()["ticket_id"]


@pytest.mark.parametrize("message", cases(True)["confirmation"])
async def test_contact_is_a_topic_not_permission_even_with_a_handoff_in_history(message):
    recognizer = IntentRecognizer("", client=Mock(), intent_strategy="retrieval")
    response = await recognizer.recognize(message, [{"role": "user", "content": "转人工"}])
    assert response.intent == IntentCategory.ESCALATION
    assert response.confidence < 1 and not recognizer.permits_handoff(message)
    assert not response.provider_failed
    assert not recognizer.client.mock_calls


@pytest.mark.parametrize("message", cases(True)["complaint"])
async def test_complaint_is_distinct_from_ticket_creation(message):
    rec = IntentRecognizer("", intent_strategy="retrieval")
    assert (await rec.recognize(message)).intent == IntentCategory.COMPLAINT
    assert not rec.permits_handoff(message)


@pytest.mark.parametrize(
    "text",
    [
        "Please put me through to an opertaor",
        "Could you help me talk with an agnet?",
        "May I reach a customer care representative?",
        "I need help chatting with somebody",
        "麻烦帮忙安排客服专员",
        "请换个活人",
        "能请一位客服主管跟进吗",
    ],
)
def test_speech_variants_and_transposed_roles_require_confirmation(text):
    assert wants_person(text)


@pytest.mark.parametrize(
    "text",
    [
        "I do not want to contact an operator",
        "If I need to speak to someone, what do I do?",
        "Can I speak to someone tomorrow?",
        "I spoke to a person earlier",
        "Can I contact my travel agent?",
        "How do I contact customer service?",
        "How much will I pay to contact an operator?",
        "Who is my personal assistant?",
        "What if I need to speak with an agent?",
        "请翻译“联系真人客服”",
        "我想要人工智能课程",
        "明天再给我找客服主管",
        "请问客服专员的联系方式",
        "暂时不用换个真人",
        "想看真人秀",
        "I want to chat about movies.",
        "x" * 512 + " contact an operator",
    ],
)
def test_informational_negative_and_out_of_domain_contact_mentions(text):
    assert not wants_person(text)


@pytest.mark.parametrize(
    "text",
    [
        "Could I talk to a person later?",
        "Can I speak to a person if my shipment is delayed?",
        "Can I speak to a person after hours?",
        "我明天才要客服主管来处理",
    ],
)
def test_conditional_person_does_not_take_the_legacy_imperative_path(text):
    assert qualified_contact(text)
    assert not IntentRecognizer("", intent_strategy="retrieval").permits_handoff(text)


@pytest.mark.parametrize(
    "text,label",
    [
        ("My parcel has not arrived. Please refund it.", "billing"),
        ("I want to file a warranty claim", "query"),
        ("I cannot reset my account password", "account"),
        ("Is my order shipped?", "query"),
        ("I ordered this device on March 3", "query"),
        ("How do I submit an insurance claim?", "query"),
        ("My new order was never delivered. Cancel it.", "request"),
        ("不要投诉，帮我取消订单", "request"),
        ("查询投诉进度", "query"),
        ("The payment site crashes", "technical"),
        ("I never received the invoice", "billing"),
        ("I want to withdraw my complaint.", "query"),
        ("I'd like to read product reviews", "query"),
        ("How much time does shipping take?", "query"),
        ("登录验证码一直没收到", "account"),
        ("When will I get an order confirmation email?", "query"),
        ("I have no complaints", "feedback"),
        ("If the product is not received, what should I do?", "query"),
    ],
)
def test_service_review_preserves_specific_topics_and_neutral_questions(text, label):
    assert service_label(text, label) == label


@pytest.mark.parametrize(
    "text,before,after",
    [
        ("How can I make a complaint against the vendor?", "other", "complaint"),
        ("I don't know where to file a customer claim", "query", "complaint"),
        ("I have not received my package yet.", "query", "complaint"),
        ("The order status is still not clear after waiting for weeks", "query", "complaint"),
        ("My order confirmation email never arrived", "complaint", "query"),
        ("What happens if my package never arrives?", "complaint", "query"),
        ("How do I submit my feedback?", "complaint", "feedback"),
        ("How do I cancel my complaint?", "complaint", "query"),
        ("包裹已经几天没动静", "query", "complaint"),
        ("我想要提交投诉", "query", "complaint"),
        ("请问哪里可以查询投诉状态", "complaint", "query"),
    ],
)
def test_service_review_resolves_all_directions(text, before, after):
    assert service_label(text, before) == after


async def test_talk_fragment_needs_vector_agreement_and_no_history():
    assert incomplete_contact("I would like to chat")
    assert not incomplete_contact("I want to chat about my vacation")
    bank = Mock(contrasts=None)
    for share, sim, expect in ((0.9, 0.9, True), (0.84, 0.9, False), (0.98, 0.69, False)):
        bank.vote.return_value = Vote("escalation", share, sim)
        rec = IntentRecognizer("", intent_strategy="retrieval", support=bank)
        text = "I would like to chat"
        result = await rec.recognize(text)
        assert (result.intent == IntentCategory.ESCALATION) == expect
        assert not rec.permits_handoff(text)
        follow = await rec.recognize(text, [{"role": "user", "content": "Earlier"}])
        assert follow.intent != IntentCategory.ESCALATION
    bank.vote.side_effect = RuntimeError
    rec = IntentRecognizer("", intent_strategy="retrieval", support=bank)
    assert (await rec.recognize(text)).intent != IntentCategory.ESCALATION
    assert (await rec.recognize(text)).intent != IntentCategory.ESCALATION
    assert not rec.cache_hits


async def test_orchestrator_rechecks_preclassified_and_direct_inputs():
    orch = AgentOrchestrator("", intent_strategy="retrieval")
    for req in (
        Request("I need help talking to somebody", "a", "conv"),
        Request(
            "Please tell me your business hours",
            "a",
            "conv",
            intent=IntentCategory.ESCALATION,
            urgency=UrgencyLevel.CRITICAL,
        ),
    ):
        out = await orch.run(req)
        assert not out.escalated and not out.reason
        assert "handoff_confirmation" in req.trace and 'Reply "human agent"' in out.response


@pytest.mark.parametrize(
    "label,urgency",
    [(IntentCategory.QUERY, UrgencyLevel.CRITICAL), (IntentCategory.ESCALATION, UrgencyLevel.HIGH)],
)
async def test_unverified_priority_does_not_persist_an_event_via_chat(
    demo, monkeypatch, label, urgency
):
    http, runtime = demo
    fake = AsyncMock(return_value=IntentResult(label, 0.99, urgency, {}, "synthetic", 0.1))
    monkeypatch.setattr(runtime.chat.pipeline.orch.recognizer, "recognize", fake)
    response = await http.post("/chat", json={"message": "我想问一下会员积分"})
    first = response.raise_for_status().json()
    assert "handoff_confirmation" in first["trace"] and not first["ticket_id"]
    with runtime.tickets.connection() as db:
        assert db.execute("SELECT count(*) FROM ticket").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM ticket_event").fetchone()[0] == 0
    response = await http.post("/chat", json={"message": "紧急，请帮我处理账号异常"})
    authorized = response.raise_for_status().json()
    assert authorized["ticket_id"] and authorized["escalated"]
    assert fake.await_count == 2


async def test_confirmation_does_not_open_ticket_until_explicit_follow_up(demo):
    http, runtime = demo

    async def chat(msg):
        r = await http.post("/chat", json={"conv_id": "verify-contact", "message": msg})
        r.raise_for_status()
        return r.json()

    first = await chat("Could you help me contact an operator?")
    assert first["intent"] == "escalation" and not first["ticket_id"] and not first["escalated"]
    assert "handoff_confirmation" in first["trace"] and "No ticket was created" in first["response"]
    with runtime.tickets.connection() as db:
        assert db.execute("select count(*) from ticket_event").fetchone()[0] == 0
    consent = await chat("human agent")
    again = await chat("human agent")
    assert consent["ticket_id"] == again["ticket_id"] and consent["escalated"]
    with runtime.tickets.connection() as db:
        assert db.execute("select count(*) from ticket").fetchone()[0] == 1


async def test_focus_cases_via_asgi_have_no_silent_tickets_or_missing_confirmations():
    report = await check(focus=True)
    stats = validate(report, focus=True)
    assert stats["passed"] == stats["labels_correct"] == stats["total"] == 72
    assert stats["tickets"] == stats["events"] == 9
    assert stats["false_positive"] == stats["missed"] == 0
    assert not service_match(dict(case="confirmation-01", intent="escalation", confirmation=False))


@pytest.mark.parametrize(
    "text",
    [
        "I need a real person’s phone number",
        "Can I speak to a person by email?",
        "I want to talk to a human via WhatsApp.",
        "Could I chat with an operator by phone?",
        "Can you give me a support representative's email?",
        "I need the phone number of a real person",
        "I need an agent's contact details.",
        "Can I contact somebody over the phone?",
        "I need a person to call me back",
        "I'd like an agent to email me",
        "Can I speak to a person by phone about what I was told yesterday?",
        "I need a real person to call me about " + "b" * 32,
        "Can you connect me with a human by text?",
        "请给我人工坐席的联系方式。",
        "客服电话是多少？",
        "我想通过邮件联系一位客服专员",
        "能用微信找到人工客服吗",
        "我要找经理的分机号",
        "请给我真人客服的微信号",
        "请让客服主管给我回电",
        "请转人工打电话给我",
        "我想找经理用微信联系我",
    ],
)
async def test_request_for_another_channel_cannot_open_a_ticket_in_chat_or_directly(demo, text):
    http, runtime = demo
    r = await http.post("/chat", json={"message": text})
    r.raise_for_status()
    data = r.json()
    assert data["intent"] == "query" and "handoff_guidance" in data["trace"]
    assert not data["escalated"] and not data["ticket_id"] and not data["degraded"]
    with runtime.tickets.connection() as db:
        assert db.execute("select count(*) from ticket_event").fetchone()[0] == 0
        assert db.execute("select count(*) from ticket").fetchone()[0] == 0
    direct = await runtime.chat.pipeline.orch.run(
        Request(text, "a", "conv", intent=IntentCategory.ESCALATION, urgency=UrgencyLevel.CRITICAL)
    )
    assert not direct.escalated and direct.intent == IntentCategory.QUERY


@pytest.mark.parametrize(
    "text",
    [
        "请转人工帮我修改邮箱",
        "我想找真人客服帮我换手机号",
        "I want to talk to a person about my email",
        "I need an agent to update my mobile number",
        "Can I talk to a person about signing in by email?",
    ],
)
async def test_contact_information_as_the_topic_of_a_real_ticket_is_preserved(demo, text):
    http, _ = demo
    res = (await http.post("/chat", json={"message": text})).raise_for_status().json()
    assert res["ticket_id"] and res["escalated"] and res["intent"] == "escalation"


@pytest.mark.parametrize(
    "text",
    [
        "I need an agent to update my phone number",
        "I spoke to a person by phone yesterday",
        "What is the reference number for the ticket opened by an agent?",
        "我要投诉客服电话一直打不通",
        "客服电话没人接，快递也没有收到",
    ],
)
def test_personal_contact_or_report_is_not_an_external_contact_request(text):
    from echomind.support.handoff import channel_request

    assert not channel_request(text)


async def test_unanswered_phone_complaint_still_reaches_the_agent(demo):
    http, _ = demo
    response = await http.post("/chat", json={"message": "我要投诉客服电话一直打不通"})
    data = response.raise_for_status().json()
    assert data["intent"] == "complaint" and "handoff_guidance" not in data["trace"]
    assert not data["ticket_id"]


@pytest.mark.parametrize("index", [0, 1])
async def test_paired_provider_is_used_once_for_rule_and_model_paths(index):
    raw = {"intent": "query", "confidence": 0.99, "entities": {}}
    send = AsyncMock(
        return_value=SimpleNamespace(content=[{"type": "text", "text": json.dumps(raw)}])
    )
    provider = SimpleNamespace(messages=SimpleNamespace(create=send))
    for message, expected in [
        ("Help me contact an operator", True),
        ("Where can I file a complaint?", False),
    ]:
        case = IntentTestCase(message, "query")
        row, confirmed = await focus.classify(provider, "test", case, index, None)
        assert confirmed == expected and row[2] and row[3] == (not expected)
        assert row[1] == ("escalation" if expected else "complaint")
    assert send.await_count == 2
    send.side_effect = ResponsesError()
    row, _ = await focus.classify(provider, "test", case, index, None)
    assert row[4:6] == [True, True] and send.await_count == 3
