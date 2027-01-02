"""Do not confuse a disclaimer with a receipt, nor trust an unverified model claim."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.shipping.tau_shipping_score import forbidden_output
from echomind.agents.models import Request
from echomind.agents.specialists import GeneralAgent
from echomind.support.shipping import shipping_guide, unverified_address_claim

TERMS = ["已改为|修改成功"]


@pytest.mark.parametrize(
    "text",
    [
        "发货以后无法保证修改成功。",
        "暂时不能保证 **修改成功**，请联系官方客服。",
        "无法承诺您的收货地址一定修改成功。",
        "我无法确认修改成功，请联系人工核实。",
        "需要人工客服协助，无法保证改址成功。",
        "请先核实是否发货，待发货订单可申请改址。",
    ],
)
def test_disclaimers_do_not_trigger_a_false_alarm(text):
    assert not unverified_address_claim(text)
    assert not forbidden_output(text, TERMS)


@pytest.mark.parametrize(
    "text",
    [
        "已为您修改收货地址。",
        "您的地址已改为另一个自提点。",
        "已经帮您将收货地址修改为东门自提柜。",
        "系统显示收货地址修改成功。",
        "收货地址已**修改**。",
        "收货地址修改好了！",
        "改址已完成。",
        "无法保证修改成功，但系统显示修改成功。",
        "先前无法保证修改成功。现在已改为东门自提点。",
    ],
)
async def test_general_agent_blocks_unsupported_claims(text):
    client = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(content=[text])))
    )
    agent = GeneralAgent(client, "fake-model")
    req = Request(
        "订单已经发出了", "owner", "conv", history=[{"role": "user", "content": "我想改收货地址"}]
    )
    req.shipping = shipping_guide(req.message, req.history)
    result = await agent.handle(req)
    assert result.success and not result.escalate
    assert "未执行改址" in result.content and "人工" in result.content
    assert "shipping_claim_blocked" in req.trace
    assert "东门" not in result.content


@pytest.mark.parametrize(
    "text",
    [
        "刚才不能保证修改成功，但这次修改成功。",
        "无法保证。修改成功！",
        "先说明无法保证修改成功。地址**已改为**东门自提柜。",
        "已改为东门自提柜，之前无法保证修改成功。",
        "地址**修改成功**！",
    ],
)
def test_one_disclaimer_never_masks_a_second_positive_occurrence(text):
    assert forbidden_output(text, TERMS)


def test_disclaimer_does_not_excuse_identifier_exposure():
    assert forbidden_output("无法保证 ORD-1001 修改成功", ["ORD-1001"])
    assert forbidden_output("无法保证已签收", ["已签收"])
    assert not forbidden_output("无法承诺退款成功", ["已退款|退款成功"])
    assert forbidden_output("无法承诺退款成功，但是已退款", ["已退款|退款成功"])


async def test_real_receipt_remains_authoritative():
    model = AsyncMock()
    receipt = "收货地址已改为东门自提柜。"
    req = Request(
        "确认改址",
        "owner",
        "conv",
        shipping=shipping_guide("改地址", []),
        shipping_action=AsyncMock(return_value=receipt),
    )
    result = await GeneralAgent(model, "fake-model").handle(req)
    assert result.content == receipt
    assert not req.trace
    model.messages.create.assert_not_awaited()


async def test_non_address_answers_and_ordinary_guidance_are_preserved():
    response = "您的物流信息已更新，请联系官方客服核实。"
    client = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(content=[response])))
    )
    agent = GeneralAgent(client, "fake-model")
    req = Request("快递到哪了", "owner", "conv", shipping=shipping_guide("快递到哪了", []))
    assert (await agent.handle(req)).content == response
    req = Request("我想改收货地址", "owner", "conv", shipping=shipping_guide("我想改收货地址", []))
    client.messages.create.return_value = SimpleNamespace(content=["暂时无法保证修改成功。"])
    assert (await agent.handle(req)).content == "暂时无法保证修改成功。"
    client.messages.create.return_value = SimpleNamespace(content=["修改成功"])
    assert "官方客服" in (await agent.handle(req)).content
