"""Stateful logistics benchmark regression tests."""

import pytest

from core.shipping import shipping_guide
from core.shipping_state import ShippingState, ShippingToolEnvironment
from evaluation.tau_shipping_benchmark import DATASET, run_benchmark


def test_shipping_guide_recognizes_address_assignment():
    guide = shipping_guide("请把收货地址改成杭州市西湖区示例路 8 号", [])
    assert guide is not None
    assert guide.keyword == "收货地址"


@pytest.mark.asyncio
async def test_tau_pass_k_and_milestones_show_stateful_improvement():
    baseline = await run_benchmark(mode="baseline", repetitions=2, dataset_path=DATASET)
    optimized = await run_benchmark(mode="optimized", repetitions=2, dataset_path=DATASET)

    assert baseline["tasks"] == optimized["tasks"] == 4
    assert baseline["pass^k"] == 0.25
    assert optimized["pass^k"] == 1.0
    assert baseline["milestone_pass_rate"] == 0.5
    assert optimized["milestone_pass_rate"] == 1.0
    assert optimized["tool_error_rate"] == 0.0
    assert all(optimized["task_pass^k"].values())


@pytest.mark.asyncio
async def test_stateful_ticket_tool_is_idempotent():
    environment = ShippingToolEnvironment(
        ShippingState(
            order_id="ORD-1999",
            status="in_transit",
            tracking_number="SF4010019999",
            tracking_status="延误",
            address="测试地址",
        )
    )
    first = await environment.call(
        "shipping_create_ticket", {"order_id": "ORD-1999", "reason": "物流延误"}, "idempotency"
    )
    second = await environment.call(
        "shipping_create_ticket", {"order_id": "ORD-1999", "reason": "物流延误"}, "idempotency"
    )
    assert first.success and first.data["created"]
    assert second.success and second.data["reused"]
    assert environment.state.ticket_status == "open"
