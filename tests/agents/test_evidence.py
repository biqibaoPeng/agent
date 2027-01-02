"""Protocol, routing and fail-closed tests for single-agent answer evidence."""

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from benchmarks.grounding.evidence_benchmark import (
    ARMS,
    PairClient,
    evaluate_answer,
    load_cases,
    token_f1,
)
from echomind.agents.models import Request
from echomind.agents.orchestrator import AgentOrchestrator
from echomind.config import Settings
from echomind.evidence import EVIDENCE_INSTRUCTION, validate_answer
from echomind.intent.models import IntentCategory, UrgencyLevel
from echomind.support.shipping import ShippingGuide
from tests.session import session

DOCS = [
    {"title": "会员", "content": "积分有效期为一年。"},
    {"title": "退货", "content": "退货运费由用户承担，除非是商品质量问题。"},
]
QUOTE = {"index": 1, "quote": "退货运费由用户承担，除非是商品质量问题。"}
VALID = {"sufficient": True, "answer": "非质量问题由用户承担。", "evidence": [QUOTE]}
DECLINED = {"sufficient": False, "answer": "", "evidence": []}


def test_only_selected_passages_are_exposed_and_candidates_are_intact():
    data = VALID | {"evidence": [QUOTE, QUOTE | {"quote": "除非是商品质量问题。"}]}
    decision = validate_answer(json.dumps(data), "退货的运费呢？", DOCS)
    assert decision.event == "evidence_supported" and decision.content == VALID["answer"]
    assert decision.sources == [DOCS[1]] and len(DOCS) == 2
    assert validate_answer(json.dumps(DECLINED), "How much?", DOCS).content == "I don't know."


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        VALID | {"unknown": 2},
        VALID | {"answer": "  "},
        VALID | {"answer": "根据《虚构规则》可退。"},
        VALID | {"sufficient": "true"},
        VALID | {"evidence": []},
        VALID | {"evidence": [QUOTE] * 4},
        DECLINED | {"answer": "已提交退款，需转人工。"},
        DECLINED | {"evidence": [QUOTE]},
        *[VALID | {"evidence": [QUOTE | {"index": i}]} for i in (-1, 0, True, 2, "1", 1.0)],
        *[
            VALID | {"evidence": [QUOTE | {"quote": q}]}
            for q in ("    ", "运费", "退货运费永远免费", "退货运费…质量问题", "积分有效期为一年。")
        ],
        VALID | {"evidence": [QUOTE, {"index": 0, "quote": "未写明的费用"}]},
    ],
)
def test_wrong_document_wrong_quote_extra_fields_or_mixed_refusal_cannot_escape(bad):
    result = validate_answer(json.dumps(bad), "如何退货？", DOCS)
    assert result.event == "evidence_invalid"
    assert "资料不足" in result.content and "转人工" not in result.content and not result.sources


class Provider:
    def __init__(self):
        self.messages = self
        self.calls = []
        self.output = ""
        self.requests = self.completed = 0
        self.usage = {}

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        self.requests += 1
        self.completed += 1
        if "system" in kwargs:
            result = self.output
        elif "客服意图分析专家" in kwargs["messages"][0]["content"]:
            result = '{"intent":"query","confidence":0.99,"entities":{}}'
        else:
            result = "[]"
        return SimpleNamespace(content=[result])


def test_settings_reject_unknown_policy(monkeypatch):
    monkeypatch.delenv("ECHOMIND_EVIDENCE_POLICY", raising=False)
    assert Settings.from_env().evidence_policy == Settings().evidence_policy == "verified"
    monkeypatch.setenv("ECHOMIND_EVIDENCE_POLICY", "verified")
    assert Settings.from_env().evidence_policy == "verified"
    monkeypatch.setenv("ECHOMIND_EVIDENCE_POLICY", "legacy")
    assert Settings.from_env().evidence_policy == "legacy"
    with pytest.raises(ValidationError):
        Settings(evidence_policy="unknown")


@pytest.mark.parametrize("policy", ARMS)
async def test_chat_and_evaluator_share_policy_and_do_not_create_a_ticket(
    tmp_path, policy, local_embeddings
):
    client = Provider()
    settings = Settings(
        data_dir=tmp_path,
        mode="live",
        evidence_policy=policy,
        model="test",
        users={"owner": "a" * 24},
        api_key="test",
        admin_key="b" * 24,
        allowed_hosts=["test"],
    )
    async with session(settings, client) as (http, runtime):

        async def ask(output):
            client.output = output
            return (
                (
                    await http.post(
                        "/chat",
                        headers={"Authorization": "Bearer " + settings.users["owner"]},
                        json={"message": "会员积分有效期是多久？"},
                    )
                )
                .raise_for_status()
                .json()
            )

        active = policy == "verified"
        assert runtime.evaluator()._orchestrator.orch._verify_evidence == active
        if not active:
            legacy = await ask("会员积分有效期为一年。")
            assert legacy["knowledge_used"] and not legacy["degraded"]
            assert EVIDENCE_INSTRUCTION not in client.calls[-1]["system"]
            return

        denied = await ask(json.dumps(DECLINED))
        assert not denied["degraded"] and not denied["knowledge_used"] and not denied["sources"]
        assert denied["trace"][-1] == "evidence_insufficient" and "资料不足" in denied["response"]
        assert EVIDENCE_INSTRUCTION in client.calls[-1]["system"]
        assert sum("system" in call for call in client.calls) == 1

        valid = await ask(
            json.dumps(
                {
                    "sufficient": True,
                    "answer": "积分有效期为一年。",
                    "evidence": [{"index": 0, "quote": "积分有效期为 1 年，过期自动清零。"}],
                }
            )
        )
        assert valid["knowledge_used"] and valid["trace"][-1] == "evidence_supported"
        assert [doc["title"] for doc in valid["sources"]] == ["会员与积分"]
        assert "quote" not in valid["response"] and "content" not in valid["sources"][0]
        malformed = await ask("已完成退款，需转人工")
        assert malformed["degraded"] and malformed["trace"][-1] == "evidence_invalid"
        assert not malformed["knowledge_used"] and "已完成退款" not in malformed["response"]
        assert all(not r["ticket_id"] and not r["escalated"] for r in (denied, valid, malformed))


@pytest.mark.parametrize("kind", ["shipping", "ticket", "mixed", "critical", "flag_only", "empty"])
async def test_other_workflows_keep_their_authority_and_prompt(kind):
    client = Provider()
    client.output = "业务回复"
    orch = AgentOrchestrator(api_key="", client=client, evidence_policy="verified")
    req = Request("会员积分", "u", "c", intent=IntentCategory.QUERY, knowledge=DOCS)
    if kind == "shipping":
        req.shipping = ShippingGuide("查件", "请联系客服查件。")
    elif kind == "ticket":
        req.message = "工单"
    elif kind in ("critical", "flag_only"):
        req.urgency = UrgencyLevel.CRITICAL
        if kind == "critical":
            req.message = "紧急，会员积分被盗用了"
    elif kind == "mixed":
        req.message = "登录失败并且退款不到账"
    else:
        req.knowledge = []
    result = await orch.run(req)
    assert not req.verify_evidence
    assert not any(EVIDENCE_INSTRUCTION in c.get("system", "") for c in client.calls)
    if kind == "critical":
        assert result.escalated and result.reason == "urgent" and not client.calls
    elif kind == "flag_only":
        # The same priority flag without a user urgency signal cannot authorize a write.
        assert not result.escalated and not result.reason and not client.calls
        assert "handoff_confirmation" in req.trace
    elif kind == "mixed":
        assert len(result.agents) == 2


async def test_unreceived_parcel_does_not_imply_advance_refund():
    provider = Provider()
    provider.output = json.dumps(DECLINED)
    orch = AgentOrchestrator(
        api_key="",
        client=provider,
        evidence_policy="verified",
        skill_manager=SimpleNamespace(prompt_for=lambda *_: ""),
    )
    req = Request(
        "能先申请退款吗",
        "u",
        "c",
        intent=IntentCategory.BILLING,
        history=[{"role": "user", "content": "包裹没收到"}],
        knowledge=DOCS,
    )
    result = await orch.run(req)
    assert "物流延误本身不能证明退款资格" in provider.calls[-1]["system"]
    assert "资料不足" in result.response and "是否已发货" in result.response
    assert req.trace[-1] == "evidence_insufficient" and not req.citations


@pytest.mark.parametrize("kind", ["complete", "partial", "missing_condition", "fabricated"])
async def test_restrict_refund_claim_to_the_complete_retrieved_condition(kind):
    client = Provider()
    rule = "如果商品已发货，需要先退货再办理退款。"
    quote = rule
    docs = [{"title": "售后流程", "content": rule + "退款申请通常在工作日受理。"}]
    if kind == "partial":
        quote = rule[4:]
    elif kind == "missing_condition":
        quote = "退款申请通常在工作日受理。"
    elif kind == "fabricated":
        quote = "商品已发货，允许无需退货直接退款。"
    client.output = json.dumps(
        {
            "sufficient": True,
            "answer": "已为您退款，申请肯定会通过。",
            "evidence": [{"index": 0, "quote": quote}],
        }
    )
    orch = AgentOrchestrator(api_key="", client=client, evidence_policy="verified")
    req = Request(
        "我能先申请退款吗",
        "u",
        "c",
        intent=IntentCategory.BILLING,
        history=[{"role": "user", "content": "物流一直延误"}],
        knowledge=docs,
    )
    response = await orch.run(req)
    assert "已为您退款" not in response.response and "肯定" not in response.response
    assert "核验以下子问题" in client.calls[-1]["system"] and len(client.calls) == 1
    if kind == "complete":
        assert req.visible_sources == docs and "先退货再办理退款" in response.response
        assert "不足以确认" in response.response and req.trace[-1] == "evidence_supported"
    else:
        assert not req.visible_sources
        assert req.provider_failed == (kind == "fabricated")


@pytest.mark.parametrize(
    "question", ["配送延误的赔付标准是什么？", "快递丢件理赔金额怎么算？", "包裹保价上限是多少？"]
)
async def test_claim_policy_requires_evidence_even_with_shipping_advice(question):
    client = Provider()
    client.output = json.dumps(DECLINED)
    orch = AgentOrchestrator(api_key="", client=client, evidence_policy="verified")
    req = Request(
        question,
        "u",
        "c",
        intent=IntentCategory.QUERY,
        knowledge=DOCS,
        shipping=ShippingGuide("查件", "请向客服核实"),
    )
    await orch.run(req)
    assert req.verify_evidence and not req.visible_sources
    assert req.trace[-1] == "evidence_insufficient"


async def test_ordered_return_terms_use_retrieved_conditions_and_reject_incomplete_policy_quotes():
    terms = [
        "若订单已发货，需要先退货才能办理退款。",
        "下单后十天内可申请无理由退款。",
        "超过期限申请退款须提供质量问题证据。",
    ]
    docs = [{"title": "商家规则", "content": "".join(terms)}]
    client = Provider()
    orch = AgentOrchestrator(api_key="", client=client, evidence_policy="verified")
    for truncated in (False, True):
        q = terms.copy()
        if truncated:
            q[-1] = q[-1][4:]
        client.output = json.dumps(
            {
                "sufficient": True,
                "answer": "退款已完成。",
                "evidence": [{"index": 0, "quote": s} for s in q],
            }
        )
        req = Request(
            "能先退款吗",
            "u",
            "c",
            intent=IntentCategory.BILLING,
            history=[{"role": "user", "content": "没有收到货"}],
            knowledge=docs,
        )
        result = await orch.run(req)
        assert "退款已完成" not in result.response
        if truncated:
            assert not req.visible_sources and "十天" not in result.response
        else:
            assert req.visible_sources == docs and all(s in result.response for s in terms)
            assert result.response.index("十天") < result.response.index("先退货")
            assert "7 天" not in result.response


async def test_pairing_reuses_identical_prefix_only_and_accounts_for_real_calls():
    provider = Provider()
    pair = PairClient(provider)
    prompt = [{"role": "user", "content": "会员积分"}]
    await pair.create(messages=prompt)
    await pair.create(messages=prompt, system="agent")
    pair.start_arm()
    await pair.create(messages=prompt)
    await pair.create(messages=prompt, system="agent")
    await pair.create(messages=prompt, model="changed")
    assert pair.stats()["real"]["requests"] == 2 and pair.stats()["reused"]["requests"] == 1
    assert len(provider.calls) == 4


def test_frozen_cases_and_text_grading_are_separate_from_citations():
    cases = load_cases("faq")
    assert len({c["id"] for c in cases}) == 48 and sum(c["abstain"] for c in cases) == 24
    assert len(load_cases("boundary")) == 48
    marked = evaluate_answer(cases[0], "一般审核需 1–3 个工作日。", ["订单查询"], None)
    assert marked["fact"] and not marked["expected_source"]
    assert evaluate_answer(cases[4], "资料没有给出次数。", ["退款政策"], None)["abstained"]
    assert token_f1("The light blue.", "blue") == pytest.approx(2 / 3)
    assert token_f1("", "answer") == 0
    assert token_f1("The city", "city") == 1
