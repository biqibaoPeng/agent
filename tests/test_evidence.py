"""Protocol, routing and fail-closed tests for single-agent answer evidence."""

import json
from types import SimpleNamespace

import pytest
from conftest import session
from pydantic import ValidationError

from agents.agent_orchestrator import AgentOrchestrator, Request
from core.evidence import EVIDENCE_INSTRUCTION, validate_answer
from core.intent_recognizer import IntentCategory, UrgencyLevel
from core.settings import Settings
from core.shipping import ShippingGuide
from scripts.evidence_benchmark import ARMS, PairClient, evaluate_answer, load_cases, token_f1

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


@pytest.mark.parametrize("kind", ["shipping", "ticket", "mixed", "critical", "empty"])
async def test_other_workflows_keep_their_authority_and_prompt(kind):
    client = Provider()
    client.output = "业务回复"
    orch = AgentOrchestrator(api_key="", client=client, evidence_policy="verified")
    req = Request("会员积分", "u", "c", intent=IntentCategory.QUERY, knowledge=DOCS)
    if kind == "shipping":
        req.shipping = ShippingGuide("查件", "请联系客服查件。")
    elif kind == "ticket":
        req.message = "工单"
    elif kind == "critical":
        req.urgency = UrgencyLevel.CRITICAL
    elif kind == "mixed":
        req.message = "登录失败并且退款不到账"
    else:
        req.knowledge = []
    result = await orch.run(req)
    assert not req.verify_evidence
    assert not any(EVIDENCE_INSTRUCTION in c.get("system", "") for c in client.calls)
    if kind == "critical":
        assert result.escalated and not client.calls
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
