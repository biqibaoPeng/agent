"""The no-source path must keep useful, non-authoritative shipping guidance."""

from unittest.mock import AsyncMock

import pytest

from echomind.agents.models import Request
from echomind.agents.orchestrator import AgentOrchestrator
from echomind.intent.models import IntentCategory, UrgencyLevel
from echomind.support.shipping import missing_delivery_policy


@pytest.mark.parametrize(
    "question", ["支持国际快递吗？", "提供海外配送吗？", "可以寄到境外吗？", "跨境邮寄要多少钱？"]
)
async def test_explain_the_missing_rule_without_fabricating_availability_or_requesting_an_address(
    question,
):
    client = AsyncMock()
    orch = AgentOrchestrator(api_key="", client=client, evidence_policy="verified")
    req = Request(
        question,
        "alice",
        "thread",
        intent=IntentCategory.QUERY,
        urgency=UrgencyLevel.LOW,
        uncovered_policy=True,
    )
    reply = await orch.run(req)
    assert not req.knowledge and not reply.escalated and not reply.degraded
    assert req.trace == ["policy_uncovered"]
    assert all(
        w in reply.response
        for w in ("没有匹配", "海外配送", "无法确认", "国家或地区", "运费", "时效", "无需提供完整")
    )
    assert "不支持" not in reply.response and "可直接" not in reply.response
    client.messages.create.assert_not_called()


@pytest.mark.parametrize(
    "question",
    [
        "国际支付可以退回原账户吗？",
        "如何开发票？",
        "能发货吗？",
        "不问海外配送，只问发票什么时候能开。",
    ],
)
def test_other_topics_or_explicit_negation_dont_receive_international_delivery_advice(question):
    assert missing_delivery_policy(question) is None
