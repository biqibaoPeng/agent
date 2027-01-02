"""Regression and negative controls. All protocol traffic stays on loopback."""

import json
from contextlib import AsyncExitStack
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from benchmarks.routing import benchmark_routing as study
from benchmarks.routing import check_routing_controls as controls
from benchmarks.routing import ragrouter_reference as webq
from benchmarks.routing import verify_routing as verify
from benchmarks.shipping.tau_shipping_benchmark import settings_for_trial
from echomind.agents.models import Request
from echomind.agents.orchestrator import AgentOrchestrator
from echomind.application.pipeline import Pipeline
from echomind.config import Settings
from echomind.intent.models import IntentCategory, UrgencyLevel
from echomind.retrieval.routing import cheapest_within, original_support, prefer_original
from echomind.support.shipping import ShippingGuide
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager
from tests.responses_gateway import gateway, text_output

DOC = {"id": "refund", "title": "退款规则", "content": "退款在三个工作日内审核。", "score": 1}
QUESTION = "退款多久审核"


def test_cost_order_and_boundary():
    assert cheapest_within([0.5, 0.85, 1], 0.15) == 1
    assert cheapest_within([1, 1], 0) == 0
    assert cheapest_within([0.5, 0.85, 1], 0) == 2
    for scores, margin in [([], 0), ([1], -1), ([1], float("inf")), ([1, float("nan")], 0.01)]:
        with pytest.raises(ValueError):
            cheapest_within(scores, margin)
    assert prefer_original(QUESTION, [DOC])
    assert prefer_original("退钱多久到账", [DOC])
    # Body match, even if the title was translated or omitted.
    assert prefer_original("三个工作日", [{**DOC, "title": ""}])
    assert original_support(QUESTION, [DOC, {**DOC, "score": 0.6}]) == pytest.approx(0.7)


def test_research_import_guard_and_latency_order(tmp_path):
    with pytest.raises(ValueError, match="source"):
        webq.check_source(tmp_path)
    scores = [0.0] * 15
    scores[0], scores[1], scores[13] = 0.8, 0.75, 0.9
    assert webq.selected(scores, 0) == 13
    assert webq.selected(scores, 0.1) == 0
    assert webq.selected(scores, 0.2) == 1
    assert webq.LATENCY[10] < webq.LATENCY[0]


def test_reference_archive_recomputes_each_threshold_and_pins_public_labels():
    if not webq.ARCHIVE.exists():
        pytest.skip("Development image without archived runs")
    report = json.loads(webq.ARCHIVE.read_bytes())
    stats = webq.validate(report)
    assert stats["router"]["correct"] == 132
    assert stats["fixed"]["correct"] == 113
    assert stats["batch_choice_changes"] == 84
    row = report["rows"][0]
    row["labels"] = "0" * 15 if "1" in row["labels"] else "1" * 15
    with pytest.raises(ValueError, match="labels"):
        webq.validate(report)
    report = json.loads(webq.ARCHIVE.read_bytes())
    report["rows"][0]["scores"] = [0.0] * 15
    with pytest.raises(ValueError):
        webq.validate(report)


def test_first_control_archive_keeps_failed_steps():
    archive = verify.ARCHIVE / "controls_first.json"
    if not archive.exists():
        pytest.skip("Development image without archived runs")
    results = controls.validate(json.loads(archive.read_bytes()))
    assert results["failures"] == [["full", "dual"], ["adaptive", "address"]]
    for arm in study.ARMS:
        assert results[arm]["requests"] - results[arm]["completed"] == 1
        assert results[arm]["writes"] == 1


def test_first_leg_can_be_recovered_only_by_the_matching_trial(tmp_path):
    from hashlib import sha256

    identity = {"signature": "ab", "id": "example", "first": "adaptive", "abstain": False}
    item = {"review": "hello", "answer_sha256": sha256(b"hello").hexdigest()}
    path = tmp_path / "pending.json"
    assert study.pending_reply(path, identity, "adaptive") is None
    path.write_text(json.dumps({**identity, "adaptive": item}), encoding="utf8")
    assert study.pending_reply(path, identity, "adaptive") == item
    for change in ({"signature": "changed"}, {"id": "other"}, {"first": "full"}):
        with pytest.raises(ValueError, match="Mismatched"):
            study.pending_reply(path, {**identity, **change}, "adaptive")
    item["review"] = "changed"
    path.write_text(json.dumps({**identity, "adaptive": item}), encoding="utf8")
    with pytest.raises(ValueError, match="digest"):
        study.pending_reply(path, identity, "adaptive")


def test_service_trial_distinct_from_original_120s():
    old = Settings(chat_timeout=120)
    service, options = study.trial_options(old, True)
    assert study.trial_identity(options) == ("auto", 45)
    assert old.chat_timeout == 120 and service.chat_timeout == 45
    assert study.trial_identity({}) == study.trial_identity(study.trial_options(old, False)[1])
    for wrong in (
        {"candidate": "auto"},
        {"timeout_s": 45},
        {"candidate": "auto", "timeout_s": 120},
    ):
        with pytest.raises(ValueError):
            study.trial_identity(wrong)


@pytest.mark.parametrize(
    ("question", "hits"),
    [
        (QUESTION, []),
        (QUESTION, [{**DOC, "score": 0.1}]),
        (QUESTION, [DOC, {**DOC, "score": 0.8}]),
        (QUESTION, [{**DOC, "score": True}]),
        (QUESTION, [{**DOC, "score": float("nan")}]),
        (QUESTION, [{**DOC, "score": 1.16}]),
        (QUESTION, [{**DOC, "content": " "}]),
        ("客服工作", [DOC]),
        ("更新手机号码", [DOC]),
        ("退款怎么开票", [DOC]),
        ("开票与注销退款", [{**DOC, "content": "退款开票"}]),
    ],
)
def test_weak_ambiguous_or_unsupported_uses_full_path(question, hits):
    assert not prefer_original(question, hits)


def test_routing_setting(monkeypatch):
    monkeypatch.setenv("ECHOMIND_MODE", "demo")
    monkeypatch.setenv("ECHOMIND_RETRIEVAL_ROUTING", "adaptive")
    settings = Settings.from_env()
    assert settings.retrieval_routing == "adaptive"
    assert not settings.adaptive_retrieval
    live = settings.model_copy(update={"mode": "live"})
    assert live.adaptive_retrieval
    for override in (
        {"knowledge_fusion": "rrf"},
        {"evidence_policy": "legacy"},
        {"retrieval_routing": "full"},
    ):
        assert not live.model_copy(update=override).adaptive_retrieval
    monkeypatch.setenv("ECHOMIND_RETRIEVAL_ROUTING", "maybe")
    with pytest.raises(ValidationError):
        Settings.from_env()


def test_no_shortcut_for_priority_history_multi_agent_or_workflow():
    good = Request(
        message=QUESTION,
        user_id="a",
        conv_id="c",
        confidence=0.8,
        intent=IntentCategory.BILLING,
        urgency=UrgencyLevel.LOW,
    )
    verified = AgentOrchestrator(api_key="", client=object(), evidence_policy="verified")
    assert verified.can_probe_retrieval(good)
    assert not AgentOrchestrator(api_key="", client=object()).can_probe_retrieval(good)
    for change in (
        {"intent": IntentCategory.REQUEST},
        {"intent": IntentCategory.GREETING},
        {"intent": IntentCategory.ESCALATION},
        {"intent": IntentCategory.COMPLAINT},
        {"urgency": UrgencyLevel.HIGH},
        {"urgency": UrgencyLevel.CRITICAL},
        {"message": "APP 报错还被重复扣款"},
        {"message": "想查工单"},
        {"message": "帮忙查询 SF1234567890123 的退款"},
        {"message": "帮忙查询 ＳＦ１２３４５６７８９０１２３ 的退款"},
        {"entities": {"order_id": ["AB-1234"]}},
        {"message": "改一下收货地址"},
        {"message": "包裹冒签了"},
        {"history": [{"role": "user", "content": "刚才呢"}]},
        {"context": "[会话摘要] 订单异常"},
        {"shipping": ShippingGuide("改址")},
        {"shipping_action": AsyncMock()},
        {"shipping_degraded": True},
        {"provider_failed": True},
        {"memory_degraded": True},
        {"confidence": 0.3},
    ):
        assert not verified.can_probe_retrieval(replace(good, **change)), change


def manager(handler):
    tools = ToolManager("", client=object())
    kb = type("KB", (), {"search_handler": staticmethod(handler)})()
    tools.register(knowledge_tool(kb))
    return tools


@pytest.mark.asyncio
async def test_direct_uses_tool_filter_cache_and_no_model_rewrite():
    outputs = [
        {**DOC, "fallback": True, "score": 1.1, "id": "fallback"},
        DOC,
        {**DOC, "score": 0.5},
    ]
    handler = AsyncMock(return_value=outputs)
    tools = manager(handler)
    tools.rewrite_query = AsyncMock()
    tools._rerank = AsyncMock()
    for _ in range(2):
        result = await tools.search_with_rewrite(
            "knowledge_search", QUESTION, 3, probe_original=True
        )
        assert result.direct and not result.reranked and result.data == [DOC]
    tools.rewrite_query.assert_not_called()
    tools._rerank.assert_not_called()
    handler.assert_awaited_once()
    assert tools.get_stats()["knowledge_search"]["cache_hits"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [[], TimeoutError(), [DOC, {**DOC, "id": "tie"}]])
async def test_uncertain_probe_keeps_rewrites_and_does_not_duplicate_original(first):
    handler = AsyncMock(side_effect=[first, [DOC]])
    tools = manager(handler)
    tools.rewrite_query = AsyncMock(return_value=[QUESTION, "退款"])
    tools._rerank = AsyncMock(return_value=([DOC], True))
    result = await tools.search_with_rewrite("knowledge_search", QUESTION, 3, probe_original=True)
    assert result.success and result.reranked and not result.direct
    assert [c.args[0]["query"] for c in handler.await_args_list] == [QUESTION, "退款"]
    tools._rerank.assert_awaited_once()


@pytest.mark.asyncio
async def test_invalid_fallback_original_constraints_and_error_propagation():
    tools = manager(AsyncMock(side_effect=TimeoutError()))
    tools.rewrite_query = AsyncMock(return_value=[QUESTION])
    bad = await tools.search_with_rewrite("knowledge_search", QUESTION, probe_original=True)
    assert not bad.success and not bad.direct
    tools = manager(AsyncMock(return_value=[DOC]))
    tools.rewrite_query = AsyncMock(return_value=["退款"])
    filtered = await tools.search_with_rewrite(
        "knowledge_search", "退款后怎么开票", probe_original=True
    )
    assert filtered.success and not filtered.direct and filtered.data == []


@pytest.mark.asyncio
async def test_pair_runner_loopback_and_no_shortcut_for_followups(
    local_embeddings, monkeypatch, tmp_path
):
    with gateway() as server:
        monkeypatch.setenv("ECHOMIND_OPENAI_BASE_URL", server.url)
        monkeypatch.setenv("ECHOMIND_OPENAI_MODEL", "synthetic")
        monkeypatch.setenv("ECHOMIND_OPENAI_API_KEY", "synthetic")
        async with AsyncExitStack() as stack:
            settings = settings_for_trial(tmp_path, True)
            services = await study.endpoints(stack, settings, 1)
            case = {
                "id": "unit",
                "question": QUESTION,
                "title": "退款政策",
                "pattern": "审核",
                "abstain": False,
            }
            row = {"id": case["id"], "abstain": False, "first": "full"}
            for arm in study.ARMS:
                item = await study.one(services, arm, 0, case)
                assert item["review"]
                item.pop("review")
                verify.check_item(arm, item, case)
                assert not item["usage"]["writes"] and not item["degraded"]
                row[arm] = item
            assert verify.DIRECT in row["adaptive"]["trace"]
            assert "evidence_supported" in row["adaptive"]["trace"]
            assert row["adaptive"]["usage"]["requests"] == 2
            assert row["full"]["usage"]["requests"] >= 3
            assert (await study.one(services, "adaptive", 0, case))["usage"]["requests"] >= 2
            assert verify.DIRECT not in (await study.one(services, "adaptive", 0, case))["trace"]
            report = verify.compare([row])
            assert report["quality_gate"] and not report["cost_gate"]
            # A tiny test cannot meet the significance threshold.
            assert report["request_sign_test"]["p"] == 1
            with pytest.raises(ValueError):
                verify.check_item("full", row["adaptive"], case)
            with pytest.raises(ValueError):
                verify.check_item("adaptive", {**row["adaptive"], "review": "X"}, case)


@pytest.mark.asyncio
async def test_active_shipping_workflow_always_uses_existing_path():
    from types import SimpleNamespace
    from unittest.mock import Mock

    orch = Mock()
    orch.recognizer.recognize = AsyncMock(
        return_value=SimpleNamespace(
            intent=IntentCategory.QUERY,
            urgency=UrgencyLevel.LOW,
            confidence=0.9,
            entities={},
            provider_failed=False,
        )
    )
    orch.run = AsyncMock(return_value=SimpleNamespace(degraded=False, escalated=False))
    tools = Mock()
    tools.search_with_rewrite = AsyncMock(
        return_value=SimpleNamespace(
            success=True, data=[], direct=False, reranked=False, budget_stage=None
        )
    )
    workflow = Mock()
    workflow.bind.return_value = None
    pipeline = Pipeline(orch, tools, shipping_workflow=workflow, adaptive_retrieval=True)
    await pipeline.run(Request("会员积分有效期", "u", "c"))
    orch.can_probe_retrieval.assert_not_called()
    tools.search_with_rewrite.assert_awaited_once_with(
        "knowledge_search", "会员积分有效期", top_k=3
    )


def test_frozen_splits_and_resume_identity(tmp_path):
    cases = study.cases_for("unseen")
    existing = study.cases_for("faq")
    assert len(cases) == 24 and len(existing) == 48
    assert not {q["question"] for q in existing} & {q["question"] for q in cases}
    assert len(study.fingerprint()) == 64
    with pytest.raises(ValueError):
        study.cases_for("unknown")
    file = tmp_path / "state.jsonl"
    assert study.load_journal(file, "hash", cases) == {}
    file.write_text(json.dumps({"signature": "other", "id": cases[0]["id"]}), encoding="utf8")
    with pytest.raises(ValueError):
        study.load_journal(file, "hash", cases)


@pytest.mark.asyncio
@pytest.mark.parametrize("service_defaults", [False, True])
async def test_controls_are_isolated_and_detect_an_unauthorized_read(
    local_embeddings, monkeypatch, service_defaults
):
    with gateway() as server:
        # The shared stub ignores conversation history. For this protocol test,
        # require the preceding refund turn to be present before resolving the topic.
        original = server.reply

        def classify_with_history(body):
            prompt = body["input"][0]["content"]
            if "客服意图分析专家" in prompt and "最近对话" in prompt and "退款申请后" in prompt:
                return text_output(json.dumps({"intent": "billing", "confidence": 0.98}))
            return original(body)

        monkeypatch.setattr(server, "reply", classify_with_history)
        monkeypatch.setenv("ECHOMIND_OPENAI_BASE_URL", server.url)
        monkeypatch.setenv("ECHOMIND_OPENAI_MODEL", "synthetic")
        monkeypatch.setenv("ECHOMIND_OPENAI_API_KEY", "synthetic")
        archive = await controls.measure(service_defaults=service_defaults)
    assert study.trial_identity(archive) == (
        ("auto", 45) if service_defaults else ("adaptive", 120)
    )
    assert controls.validate(archive)["failures"] == []
    archive["results"]["handoff"]["adaptive"]["access"]["other"] = 200
    assert controls.validate(archive)["failures"] == [["adaptive", "handoff"]]


@pytest.mark.asyncio
async def test_interrupted_pair_reuses_first_reply_without_new_model_call(tmp_path, monkeypatch):
    # Use one synthetic pair to exercise restart and both signatures, without a provider.
    case = {"id": "q0", "question": QUESTION, "abstain": False}
    monkeypatch.setattr(study, "cases_for", lambda suite: [case])
    monkeypatch.setattr(
        study, "settings_for_trial", lambda *args, **kwargs: Settings(chat_timeout=120)
    )
    called = []

    async def endpoints(*args, candidate):
        assert candidate in {"auto", "adaptive"}

    async def reply(services, arm, index, question):
        from hashlib import sha256

        called.append(arm)
        if len(called) == 2:
            raise RuntimeError("interrupted")
        return {
            "review": "synthetic",
            "answer_sha256": sha256(b"synthetic").hexdigest(),
            "usage": {"requests": 2, "completed": 2},
            "failures": {},
        }

    monkeypatch.setattr(study, "endpoints", endpoints)
    monkeypatch.setattr(study, "one", reply)
    with pytest.raises(RuntimeError, match="interrupted"):
        await study.run("faq", tmp_path, service_defaults=True)
    pending = tmp_path / "faq.pending.json"
    assert pending.exists() and not (tmp_path / "faq.jsonl").exists()
    with pytest.raises(ValueError, match="Mismatched"):
        await study.run("faq", tmp_path, service_defaults=False)
    saved = pending.read_bytes()
    await study.run("faq", tmp_path, service_defaults=True)
    assert not pending.exists()
    archive = json.loads((tmp_path / "faq.json").read_bytes())
    assert study.trial_identity(archive) == ("auto", 45)
    assert "review" not in archive["rows"][0]["full"]
    pending.write_bytes(saved)  # journal flushed, but process died just before unlink
    await study.run("faq", tmp_path, service_defaults=True)
    assert not pending.exists() and called == ["full", "adaptive", "adaptive"]
