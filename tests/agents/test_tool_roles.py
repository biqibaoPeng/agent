"""Authorization runs before validation, cache, fallback or any business action."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.shipping.state import Proposal, ShippingState, ShippingToolEnvironment
from echomind.tools.contracts import CircuitState, Tool
from echomind.tools.manager import ToolManager


def restricted():
    return Tool(
        "status",
        "Read one owned item",
        AsyncMock(return_value={"owner_note": "sample"}),
        {
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        cache_ttl=60,
        supports_rerank=True,
        fallback=AsyncMock(return_value={"owner_note": "backup"}),
        allowed_roles=frozenset({"support"}),
    )


@pytest.mark.parametrize("bad", ["unknown", "SUPPORT", "", None, True, ["support"]])
async def test_role_only_comes_from_the_server(bad):
    manager = ToolManager(api_key="")
    tool = restricted()
    manager.register(tool)
    for params in ({"query": "q"}, {"caller_role": "support"}, None):
        result = await manager.call(
            tool.name, params, {"role": "support", "caller_role": "support"}, caller_role=bad
        )
        assert not result.success and result.error == "工具未授权" and result.data is None
    tool.handler.assert_not_awaited()
    tool.fallback.assert_not_awaited()
    assert tool.stats.total == 0 and tool.stats.circuit_rejections == 0


async def test_role_check_before_cache_and_before_circuit_fallback():
    provider = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock()))
    manager = ToolManager(api_key="", client=provider)
    tool = restricted()
    manager.register(tool)
    params = {"query": "q"}
    for _ in range(2):
        result = await manager.call(tool.name, params, caller_role="support", rerank_top_k=1)
        assert result.success and not result.cached and result.data["owner_note"] == "sample"
    assert tool.handler.await_count == 2 and not manager._cache
    tool.breaker.state = CircuitState.OPEN
    rejected = await manager.call("status", params)
    assert not rejected.success and rejected.data is None
    assert not tool.stats.circuit_rejections
    tool.fallback.assert_not_awaited()
    blocked = await manager.search_with_rewrite("status", "local phrase")
    assert not blocked.success and blocked.data is None
    provider.messages.create.assert_not_awaited()


async def test_parallel_roles_never_share_one_result():
    manager = ToolManager(api_key="")
    tool = restricted()
    manager.register(tool)
    results = await asyncio.gather(
        *(
            manager.call("status", {"query": "same"}, caller_role=role)
            for role in ("support", "guest") * 10
        )
    )
    assert [item.success for item in results] == [True, False] * 10
    assert all(r.data is None for r in results[1::2])
    assert tool.handler.await_count == 10
    manager.register(replace(tool, allowed_roles=frozenset()))
    assert not (await manager.call("status", {"query": "same"}, caller_role="support")).success


@pytest.mark.parametrize(
    "roles", ["support", {"support"}, frozenset({None}), frozenset({""}), frozenset({" "})]
)
def test_ambiguous_role_config_never_becomes_a_public_tool(roles):
    manager = ToolManager(api_key="")
    with pytest.raises(ValueError):
        manager.register(replace(restricted(), allowed_roles=roles))


async def test_shipping_cannot_be_dispatched_without_the_workflow_role():
    state = ShippingState("ORD-X001", "pending", "待发货")
    env = ShippingToolEnvironment(state)
    session = ("owner", "thread")
    proposal = Proposal(state.order_id, "北街自提点")
    env.propose(session, proposal)
    env.begin_turn(session, "确认")
    data = {"order_id": state.order_id, "new_address": proposal.new_address}
    result = await env.manager.call("shipping_change_address", data, {"session": session})
    assert not result.success and result.data is None and state.address == "原始自提点"
    result = await env.call("shipping_change_address", data, session)
    assert result.data["outcome"] == "updated"
    assert (await env.call("shipping_change_address", data, session)).data[
        "outcome"
    ] == "unconfirmed"


async def test_protected_result_is_never_passed_to_reranking():
    manager = ToolManager(api_key="")
    rerank = AsyncMock()
    manager._rerank = rerank
    tool = restricted()
    tool.handler.return_value = [{"content": "internal response"}]
    manager.register(tool)
    result = await manager.call("status", {"query": "case"}, caller_role="support", rerank_top_k=1)
    assert result.success and result.data == tool.handler.return_value
    rerank.assert_not_awaited()
