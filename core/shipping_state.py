"""Stateful logistics tools used by the offline tau-bench style evaluator.

This module deliberately models a small, deterministic carrier domain. It is
not connected to a real carrier and is never registered by the production
runtime. The evaluator uses it to check tool arguments, policy gates, state
transitions and idempotency.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from mcp.tool_manager import MCPToolManager, Tool, ToolResult

ORDER_ID = re.compile(r"\bORD-[A-Z0-9-]{4,32}\b", re.I)
ADDRESS_VALUE = re.compile(
    r"(?:改成|换成|更新为|修改为|改为|地址是)\s*([^，,。！？?!；;\n]{4,120})"
)


@dataclass
class ShippingState:
    """Minimal mutable state for a single benchmark episode."""

    order_id: str
    status: str
    tracking_number: str
    tracking_status: str
    address: str
    ticket_status: str | None = None
    ticket_id: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def snapshot(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("events", None)
        return data


class ShippingToolEnvironment:
    """Register stateful logistics tools on the existing tool manager."""

    def __init__(self, state: ShippingState, *, failure_plan: set[str] | None = None):
        self.state = state
        self.failure_plan = set(failure_plan or ())
        self.manager = MCPToolManager(api_key="", client=None)
        self.calls: list[dict[str, Any]] = []
        self._register_tools()

    def _register_tools(self) -> None:
        self.manager.register(
            Tool(
                name="shipping_lookup",
                description="查询评测订单的物流状态",
                handler=self._lookup,
                schema={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "minLength": 4, "maxLength": 64}
                    },
                    "required": ["order_id"],
                    "additionalProperties": False,
                },
                timeout_s=2,
            )
        )
        self.manager.register(
            Tool(
                name="shipping_change_address",
                description="在发货前修改评测订单收货地址",
                handler=self._change_address,
                schema={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "minLength": 4, "maxLength": 64},
                        "new_address": {"type": "string", "minLength": 4, "maxLength": 120},
                    },
                    "required": ["order_id", "new_address"],
                    "additionalProperties": False,
                },
                timeout_s=2,
            )
        )
        self.manager.register(
            Tool(
                name="shipping_create_ticket",
                description="为物流异常创建或复用支持工单",
                handler=self._create_ticket,
                schema={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string", "minLength": 4, "maxLength": 64},
                        "reason": {"type": "string", "minLength": 2, "maxLength": 200},
                    },
                    "required": ["order_id", "reason"],
                    "additionalProperties": False,
                },
                timeout_s=2,
            )
        )

    def _record(self, name: str, params: dict[str, Any], result: dict[str, Any]) -> None:
        self.calls.append({"tool": name, "params": dict(params), "result": dict(result)})

    def _maybe_fail(self, name: str) -> None:
        if name in self.failure_plan:
            self.failure_plan.remove(name)
            raise RuntimeError(f"injected {name} failure")

    async def _lookup(self, params: dict[str, Any], _context: dict[str, Any] | None) -> dict[str, Any]:
        self._maybe_fail("shipping_lookup")
        order_id = params["order_id"]
        if order_id != self.state.order_id:
            result = {"found": False, "order_id": order_id}
        else:
            result = {
                "found": True,
                "order_id": order_id,
                "status": self.state.status,
                "tracking_status": self.state.tracking_status,
                "tracking_number": self.state.tracking_number,
            }
        self._record("shipping_lookup", params, result)
        return result

    async def _change_address(
        self, params: dict[str, Any], _context: dict[str, Any] | None
    ) -> dict[str, Any]:
        self._maybe_fail("shipping_change_address")
        order_id = params["order_id"]
        new_address = params["new_address"]
        if order_id != self.state.order_id:
            result = {"changed": False, "reason": "order_not_found", "order_id": order_id}
        elif self.state.status != "processing":
            result = {
                "changed": False,
                "reason": "already_dispatched",
                "order_id": order_id,
            }
        else:
            old_address = self.state.address
            self.state.address = new_address
            self.state.events.append(
                {"event": "address_changed", "from": old_address, "to": new_address}
            )
            result = {
                "changed": True,
                "reason": "updated",
                "order_id": order_id,
                "address": new_address,
            }
        self._record("shipping_change_address", params, result)
        return result

    async def _create_ticket(
        self, params: dict[str, Any], _context: dict[str, Any] | None
    ) -> dict[str, Any]:
        self._maybe_fail("shipping_create_ticket")
        order_id = params["order_id"]
        if order_id != self.state.order_id:
            result = {"created": False, "reason": "order_not_found", "order_id": order_id}
        elif self.state.ticket_id:
            result = {
                "created": False,
                "reused": True,
                "ticket_id": self.state.ticket_id,
                "status": self.state.ticket_status,
            }
        else:
            self.state.ticket_id = f"TKT-{self.state.order_id[4:]}"
            self.state.ticket_status = "open"
            self.state.events.append(
                {"event": "ticket_created", "ticket_id": self.state.ticket_id}
            )
            result = {
                "created": True,
                "reused": False,
                "ticket_id": self.state.ticket_id,
                "status": self.state.ticket_status,
            }
        self._record("shipping_create_ticket", params, result)
        return result

    async def call(self, name: str, params: dict[str, Any], task_id: str) -> ToolResult:
        return await self.manager.call(name, params, context={"task_id": task_id}, use_cache=False)


def extract_order_id(message: str, fallback: str) -> str:
    match = ORDER_ID.search(message or "")
    return match.group(0).upper() if match else fallback


def extract_new_address(message: str) -> str | None:
    match = ADDRESS_VALUE.search(message or "")
    return match.group(1).strip(" ，,。！？?!；;") if match else None
