"""Consent and business scope boundaries that are independent of Live model phrasing."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.service.check_handoff_consent import cases, check
from echomind.agents.models import AgentType, OrchestratorResult, Request
from echomind.application.pipeline import Pipeline
from echomind.intent.boundaries import commerce_intent, handoff_inquiry
from echomind.intent.models import IntentCategory
from echomind.intent.recognizer import IntentRecognizer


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


@pytest.mark.parametrize(
    "message,kind",
    [
        ("人工客服昨天说可以退款，怎么还没到账？", "billing"),
        ("我想知道人工客服给我的退款方案", "billing"),
        ("我刚转人工未成功，帮我解释一下", "query"),
        ("Can I speak to an agent if it gets worse?", "query"),
        ("Can I speak to an agent about my email?", "escalation"),
        ("请转人工帮我修改邮箱", "escalation"),
        ("我不需要你转人工，如何退款", "billing"),
        ("请别急着转人工，快递有没有到？", "query"),
        ("请问人工客服有吗", "query"),
        ("我想联系你们的真人客服", "escalation"),
        ("申请转人工处理", "escalation"),
        ("我订单丢了帮我转人工", "escalation"),
        ("有人能帮忙转一下人工吗？", "escalation"),
        ("快递需要多少运费？", "query"),
        ("人工客服怎么收费？", "query"),
        ("能不能帮我转接一个人工客服", "escalation"),
        ("请转到人工服务", "escalation"),
        ("物流转人工", "escalation"),
        ("售后问题转接人工", "escalation"),
        ("我希望和人工客服联系", "escalation"),
        ("我希望能够联系人工客服", "escalation"),
        ("请马上帮我对接真人客服", "escalation"),
        ("我需要和人工交流", "escalation"),
        ("转接到人工客服", "escalation"),
        ("转人工是自动的吗", "query"),
        ("转人工要等多久", "query"),
        ("转人工申请会被记录吗", "query"),
        ("转人工可以查物流吗", "query"),
        ("创建工单代表有人接听吗", "query"),
        ("如果明天还没收到包裹，帮我转人工", "query"),
        ("If it happens again, transfer me to a supervisor", "query"),
    ],
)
async def test_handoff_preserves_the_user_s_actual_topic(message, kind):
    item = await IntentRecognizer("", intent_strategy="retrieval").recognize(message)
    assert item.intent.value == kind


@pytest.mark.parametrize(
    "message",
    [
        "不要给我创建工单，立刻解决充值失败。",
        "不想转人工，紧急找回密码",
        "No need to talk to an agent. Urgent.",
    ],
)
async def test_declining_a_ticket_even_for_urgent_questions(demo, message):
    http, runtime = demo
    reply = await http.post("/chat", json={"message": message})
    reply.raise_for_status()
    row = reply.json()
    assert not row["escalated"] and not row["ticket_id"]
    assert "handoff_declined" in row["trace"] and "未创建工单" in row["response"]
    assert "create_ticket" not in row["trace"]
    with runtime.tickets.connection() as db:
        assert db.execute("SELECT count(*) FROM ticket").fetchone()[0] == 0


@pytest.mark.parametrize(
    "message",
    [
        "需要创建工单有哪些步骤？",
        "人工客服什么时候在线？",
        "转人工要多久？",
        "What is your customer service phone number?",
        "If my parcel is still missing tomorrow, please connect me to a human.",
    ],
)
async def test_how_to_get_support_is_read_only_and_does_not_require_a_ticket_number(demo, message):
    http, runtime = demo
    reply = await http.post("/chat", json={"message": message})
    reply.raise_for_status()
    row = reply.json()
    assert row["intent"] == "query" and not row["ticket_id"]
    assert row["trace"] == ["intent", "handoff_guidance"]
    answer = row["response"]
    command = "human agent" if message.isascii() else "转人工"
    assert command in answer and ("未创建工单" in answer or "No ticket was created" in answer)
    assert "请提供" not in answer
    second = await http.post("/chat", json={"message": command, "conv_id": row["conv_id"]})
    second.raise_for_status()
    ticket = second.json()["ticket_id"]
    assert ticket and "create_ticket" in second.json()["trace"]
    progress = await http.post(
        "/chat", json={"message": "查询工单 " + ticket, "conv_id": row["conv_id"]}
    )
    progress.raise_for_status()
    assert "open" in progress.json()["response"] and not progress.json()["ticket_id"]
    with runtime.tickets.connection() as db:
        assert db.execute("SELECT count(*) FROM ticket").fetchone()[0] == 1


def test_archived_consent_audit_counts_real_writes_and_misses():
    import json

    from benchmarks.service.check_handoff_consent import CASES, validate

    archive = CASES.parents[1] / "docs/evidence/handoff_consent.json"
    data = json.loads(archive.read_bytes())
    before, after = (validate(data[key]) for key in ("before", "after"))
    assert (before["passed"], before["false_positive"], before["missed"]) == (37, 16, 1)
    assert after["passed"] == after["total"] == 54
    assert after["tickets"] == after["events"] == 12
    data["after"]["rows"][0]["committed"] = False
    with pytest.raises(ValueError, match="record"):
        validate(data["after"])


def test_live_archive_checks_every_request_and_all_committed_tickets():
    import json

    from benchmarks.service.check_handoff_consent import CASES, validate

    data = json.loads((CASES.parents[1] / "docs/evidence/handoff_live.json").read_bytes())
    assert validate(data["before"])["passed"] == 37
    assert validate(data["after"])["passed"] == 54
    for arm in data.values():
        assert arm["live"]["models"] == [arm["live"]["model"]]
        assert all(not row["degraded"] for row in arm["rows"])
    assert data["before"]["live"]["model"] == data["after"]["live"]["model"]
    assert [data[k]["live"]["completed"] for k in ("before", "after")] == [85, 72]
    how = [r for r in data["after"]["rows"] if r["case"].startswith("information-")]
    assert len(how) == 18 and all(r["guidance"] and not r["requests"] for r in how)
    data["after"]["live"]["requests"] += 1
    with pytest.raises(ValueError, match="provider"):
        validate(data["after"])
