"""Requests for a specific service need supporting text, even after rewrites."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from echomind.agents.models import Request
from echomind.agents.orchestrator import AgentOrchestrator
from echomind.application.pipeline import Pipeline
from echomind.config import Settings
from echomind.lexicon import knowledge_requirements, supports_operation
from echomind.support.shipping import shipping_guide
from echomind.tools.contracts import ToolResult
from tests.session import session


@pytest.mark.parametrize(
    "q,correct,wrong",
    [
        ("能不能刷脸进入账户？", "可开启人脸识别登录。", "建议定期更新账户密码。"),
        ("可以把订单分成两包裹吗？", "本店可申请拆单寄出。", "订单状态可以在线查询。"),
        ("如何下载上月账单记录？", "对账单支持导出。", "可查看已付款账单。"),
        ("能用礼品卡买东西吗？", "本店支持使用购物卡。", "请确认银行卡余额。"),
        ("退回的代金券还能用吗？", "优惠券退回后仍然有效。", "可以申请无理由退款。"),
        ("积分能换现金吗？", "不支持积分提现。", "每年末积分到期。"),
    ],
)
def test_operation_needs_related_evidence(q, correct, wrong):
    operations = knowledge_requirements(q)
    assert (
        operations
        and supports_operation(operations, correct)
        and not supports_operation(operations, wrong)
    )


@pytest.mark.parametrize(
    "q",
    [
        "不用问开票，只想知道退款多久到账。",
        "不需要问发票，想看一下订单状态。",
        "不是问转赠积分，只问积分有没有有效期。",
        "用优惠券下单了，退款几天能退到原账户？",
        "我不考虑拆单，请问订单需要多长时间更新？",
    ],
)
def test_explicit_exclusion_does_not_require_a_policy(q):
    assert not knowledge_requirements(q)


def test_negative_questions_and_paraphrased_sources_keep_the_service_in_scope():
    assert knowledge_requirements("现在不需要开发票了吗？")
    assert knowledge_requirements("不问发票但是发票在哪里申请？")
    assert knowledge_requirements("用了优惠券下单，能申请退券吗？")
    assert supports_operation(
        knowledge_requirements("可以拆单吗？"), "符合条件可以拆成多个包裹寄出。"
    )


def test_coverage_checks_do_not_disable_actual_tracking_or_disputes():
    guide = shipping_guide("我的包裹显示签收，但我没收到，能查签收照片吗？", [])
    assert guide and guide.advice and "代收" in guide.advice


class Provider:
    def __init__(self):
        self.messages = self
        self.answers = 0

    async def create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        if "system" in kwargs:
            self.answers += 1
            result = json.dumps(
                dict(
                    sufficient=True,
                    answer="店铺券退回后当天可用。",
                    evidence=[dict(index=0, quote="店铺券退回后当天可用。")],
                )
            )
        elif "客服意图分析专家" in prompt:
            result = '{"intent":"query","confidence":0.99,"entities":{}}'
        elif "查询改写" in prompt:
            result = '["退款","会员折扣"]'
        else:
            result = "[]"
        return SimpleNamespace(content=[result])


async def test_chat_distinguishes_unsupported_operations_from_imported_evidence(
    tmp_path, local_embeddings
):
    client = Provider()
    settings = Settings(
        data_dir=tmp_path,
        mode="live",
        model="test",
        api_key="test",
        admin_key="b" * 24,
        allowed_hosts=["test"],
        users={"u": "x" * 24},
        evidence_policy="verified",
    )
    async with session(settings, client) as (http, runtime):

        async def ask(conv):
            response = await http.post(
                "/chat",
                headers={"Authorization": "Bearer " + "x" * 24},
                json={"message": "退款后优惠券什么时候可以用？", "conv_id": conv},
            )
            return response.raise_for_status().json()

        for conv in ("a", "b"):
            reply = await ask(conv)
            assert "policy_uncovered" in reply["trace"] and not reply["degraded"]
            assert (
                "资料不足" in reply["response"] and not reply["sources"] and not reply["ticket_id"]
            )
            assert client.answers == 0
        await runtime.ingest([{"title": "售后券规则", "content": "店铺券退回后当天可用。"}])
        supported = await ask("after-import")
        assert client.answers == 1
        assert supported["response"] == "店铺券退回后当天可用。"
        assert [doc["title"] for doc in supported["sources"]] == ["售后券规则"]
        assert (
            "evidence_supported" in supported["trace"]
            and "policy_uncovered" not in supported["trace"]
        )


async def test_search_failure_is_still_visible_and_does_not_pass_as_a_known_gap():
    client = Provider()
    orch = AgentOrchestrator(
        api_key="", client=client, evidence_policy="verified", intent_strategy="retrieval"
    )
    tools = SimpleNamespace(
        search_with_rewrite=AsyncMock(
            return_value=ToolResult(False, [], "knowledge_search", error="timeout")
        )
    )
    req = Request("退款后优惠券还能用吗？", "u", "c")
    result = await Pipeline(orch, tools).run(req)
    assert result.degraded and "knowledge_unavailable" in req.trace
    assert not req.uncovered_policy and "policy_uncovered" not in req.trace


def test_knowledge_scope_archive_preserves_supported_queries_and_pairs():
    from benchmarks.retrieval.check_policy_scope import ARCHIVE, validate

    data = json.loads(ARCHIVE.read_bytes())
    for record in data.values():
        validate(record)
    for mode in ("ngram", "minilm"):
        before, after = (data[key][mode] for key in ("before", "after"))
        assert (
            before["boundary"]["metrics"]["rejected"] == 6
            and after["boundary"]["metrics"]["rejected"] == 12
        )
        assert before["pairs"]["both"] == 0 and after["pairs"]["both"] == 24
        assert all(group["metrics"]["hit@1"] == 1 for group in after.values())
