"""Policy, planner isolation and write safety for the opt-in shipping workflow."""

import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.shipping.shipping_workflow import ShippingWorkflow
from benchmarks.shipping.state import (
    ORDER_ID,
    Proposal,
    ShippingState,
    ShippingToolEnvironment,
)
from echomind.agents.models import Request
from echomind.agents.skills import SkillManager
from echomind.application.pipeline import Pipeline
from echomind.config import ROOT
from echomind.intent.models import IntentCategory
from echomind.support.shipping import ADDRESS_CHANGE, shipping_guide

OWNER = ("owner", "a")
OTHER = ("other", "a")
MOVE = Proposal("ORD-1999", "江南自提柜")
REQUEST = "请把订单号 ORD-1999 的收货地址改成江南自提柜"
READ = "请查一下订单号ORD-1999的物流进度"


def environment(**kwargs):
    return ShippingToolEnvironment(ShippingState("ORD-1999", "pending", "待发货"), **kwargs)


def workflow(env, client=None):
    skills = SkillManager(str(ROOT / "skills"))
    skills.load()
    return ShippingWorkflow(env, skills, client=client, model="fake-model")


def request(message, actor=OWNER):
    return Request(
        message, *actor, intent=IntentCategory.REQUEST, shipping=shipping_guide(message, [])
    )


def action(adapter, req):
    return adapter.bind(req, adapter.begin_turn(req))


def test_order_parsing_and_address_statements_are_not_write_requests():
    assert ORDER_ID.findall("订单号ORD-1999到哪了") == ["ORD-1999"]
    assert ORDER_ID.findall("xORD-1999 或 ORD-1999-xyz 或 ORD-1") == []
    assert not ADDRESS_CHANGE.search("原来的收货地址是江南自提柜")
    assert shipping_guide(REQUEST, []).keyword == "收货地址"
    assert shipping_guide("请把送货地址修改为江南自提柜", []).keyword == "收货地址"


async def test_orders_have_no_hidden_id_fallback_and_no_context_cache():
    env = environment()
    adapter = workflow(env)
    assert action(adapter, request("帮我查一下物流，我的包裹到哪了")) is None
    assert action(adapter, request("收货地址改成江南自提柜")) is None
    assert not env.calls
    assert "待发货" in await action(adapter, request(READ))()
    denied = await action(adapter, request(READ, OTHER))()
    assert denied == await action(adapter, request(READ.replace("1999", "9999")))()
    assert "待发货" not in denied and env.calls[-1].params == {"order_id": "ORD-9999"}
    assert env.manager.get_stats()["shipping_lookup"]["cache_hits"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"order_id": "x"},
        {"order_id": "        "},
        {"order_id": True},
        {"order_id": MOVE.order_id, "user_id": "owner"},
        {"order_id": "x" * 37},
    ],
)
async def test_tool_validation_is_counted_even_before_handler(payload):
    env = environment()
    result = await env.call("shipping_lookup", payload, OWNER)
    assert not result.success
    assert len(env.calls) == 1 and env.calls[0].outcome == "error"
    assert env.manager.get_stats()["shipping_lookup"]["total"] == 0


async def test_address_tool_requires_explicit_single_use_consent_and_exact_arguments():
    env = environment()
    move = asdict(MOVE)

    async def change(session=OWNER, **updates):
        return (await env.call("shipping_change_address", move | updates, session)).data["outcome"]

    assert await change() == "unconfirmed"
    env.propose(OWNER, MOVE)
    assert await change() == "unconfirmed"
    env.begin_turn(OTHER, "确认改址")
    assert await change(OTHER) == "not_found"
    env.begin_turn(OWNER, "确认改址")
    assert await change(new_address="城北自提点") == "unconfirmed"
    assert await change() == "unconfirmed"
    assert env.state.address == "原始自提点"
    env.propose(OWNER, MOVE)
    env.begin_turn(OWNER, "确认改址")
    assert sorted(await asyncio.gather(change(), change())) == ["unconfirmed", "updated"]
    assert await change() == "unconfirmed"


@pytest.mark.parametrize("status", ["in_transit", "processed", "delivered", "cancelled"])
async def test_state_is_rechecked_when_dispatch_races_confirmation(status):
    env = environment()
    adapter = workflow(env)
    assert "请回复" in await action(adapter, request(REQUEST))()
    env.state.status = status
    answer = await action(adapter, request("确认改址"))()
    assert "地址未修改" in answer
    assert env.calls[-1].outcome == "not_pending"
    assert env.state.address == "原始自提点"


async def test_pending_action_scoped_to_session_and_invalidated_by_handoff(demo):
    http, runtime = demo
    env = environment(manager=runtime.tools)
    runtime.chat.pipeline = Pipeline(
        runtime.chat.pipeline.orch,
        runtime.tools,
        shipping_workflow=ShippingWorkflow(env, runtime.skills),
    )

    async def chat(message, conv="a"):
        result = await http.post(
            "/chat", json={"message": message, "user_id": "owner", "conv_id": conv}
        )
        return result.raise_for_status().json()

    proposed = await chat(REQUEST)
    assert "shipping_propose" in proposed["trace"] and not proposed["knowledge_used"]
    assert "没有待确认" in (await chat("确认改址", "b"))["response"]
    assert "没有待确认" in (await chat("确认改址", "c"))["response"]
    transfer = await chat("请转人工，包裹一直没到")
    assert transfer["ticket_id"] and transfer["trace"] == ["intent", "create_ticket"]
    assert "没有待确认" in (await chat("确认改址"))["response"]
    assert len(env.calls) == 1 and env.state.address == "原始自提点"
    report = await http.post(
        "/eval/run",
        json={
            "intent_cases": [],
            "dialog_cases": [{"question": READ, "expected": ["实时轨迹"]}],
        },
    )
    turn = report.raise_for_status().json()["results"][-1]["metadata"]
    assert "shipping_lookup" not in turn["trace"] and len(env.calls) == 1


async def test_default_runtime_never_exposes_order_mutations(demo):
    http, runtime = demo
    assert set(runtime.tools.get_stats()) == {"knowledge_search"}
    assert "shipping_change_address" not in runtime.skills.prompt_for(REQUEST, "general")
    for message in [REQUEST, "确认改址"]:
        result = await http.post("/chat", json={"message": message, "conv_id": "a"})
        data = result.raise_for_status().json()
        assert "shipping_lookup" not in data["trace"]
        assert "shipping_change_address" not in data["trace"]
        assert "已改为" not in data["response"]


@pytest.mark.parametrize(
    "message",
    [
        "请不要把订单号 ORD-1999 的收货地址改成江南自提柜",
        "如果把订单号 ORD-1999 的收货地址改成江南自提柜",
        "请别把订单号 ORD-1999 的收货地址改成江南自提柜",
    ],
)
async def test_negated_or_hypothetical_changes_cannot_be_confirmed(message):
    env = environment()
    adapter = workflow(env)
    assert "未发起" in await action(adapter, request(message))()
    assert "没有待确认" in await action(adapter, request("确认改址"))()
    assert not env.calls


async def test_disabled_or_unmatched_skill_does_not_bind_actions():
    env = environment()
    adapter = workflow(env)
    target = next(s for s in adapter.skills.skills if s.name == "物流配送支持规范")
    target.enabled = False
    assert action(adapter, request(REQUEST)) is None
    target.enabled = True
    target.agents = ["technical"]
    assert action(adapter, request(REQUEST)) is None
    assert not env.calls


@pytest.mark.parametrize(
    ("value", "marker"),
    [
        ("not JSON", "shipping_plan_failed"),
        (
            {"action": "update", "order_id": "ORD-1999", "destination": "江南自提柜"},
            "shipping_plan_failed",
        ),
        ({"action": "lookup", "order_id": "ORD-1999", "secret": True}, "shipping_plan_failed"),
        (
            {"action": "propose", "order_id": "ORD-9999", "destination": "江南自提柜"},
            "shipping_plan_rejected",
        ),
        (
            {"action": "propose", "order_id": "ORD-1999", "destination": "北门自提点"},
            "shipping_plan_rejected",
        ),
        ({"action": "guide"}, "shipping_plan_rejected"),
    ],
)
async def test_live_planner_cannot_invent_or_execute_an_action(value, marker):
    call = AsyncMock(return_value=SimpleNamespace(content=[json.dumps(value)]))
    env = environment()
    adapter = workflow(env, SimpleNamespace(messages=SimpleNamespace(create=call)))
    req = request(REQUEST)
    assert "未执行操作" in await action(adapter, req)()
    assert marker in req.trace and not env.calls
    assert "没有待确认" in await action(adapter, request("确认改址"))()
    assert call.await_count == 1


async def test_live_model_receives_skill_and_user_message_only_and_cannot_approve():
    plan = json.dumps({"action": "propose", "order_id": "ORD-1999", "destination": "江南自提柜"})
    call = AsyncMock(return_value=SimpleNamespace(content=[plan]))
    env = environment()
    adapter = workflow(env, SimpleNamespace(messages=SimpleNamespace(create=call)))
    proposal = await action(adapter, request(REQUEST))()
    assert "确认改址" in proposal and env.state.address == "原始自提点"
    sent = call.await_args.kwargs
    assert "物流配送支持规范" in sent["system"]
    assert sent["messages"] == [{"role": "user", "content": REQUEST}]
    assert "原始自提点" not in str(sent) and "expected" not in str(sent)
    assert "已改为" in await action(adapter, request("确认改址"))()
    call.assert_awaited_once()
    assert env.state.address == MOVE.new_address
