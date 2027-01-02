"""Isolated shipping tools. Only the benchmark binds these to a request pipeline."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal

from echomind.tools.contracts import Tool, ToolResult
from echomind.tools.manager import ToolManager

ORDER_ID = re.compile(r"(?<![a-zA-Z0-9-])ORD-[a-zA-Z0-9]{4,32}(?![a-zA-Z0-9-])", re.ASCII | re.I)
# Only fictitious pick-up points are accepted. Never request a home address.
DESTINATION = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]{1,16}自提(?:点|柜)")
CONFIRM = re.compile(r"(?:是的?，?)?确认(?:修改|改址|更改)?[。！!]?")
CANCEL = re.compile(r"(?:不确认|取消(?:修改|改址)?|不要改了|不改了)[。！!]?")
Session = tuple[str, str]


@dataclass
class ShippingState:
    order_id: str
    status: Literal["pending", "in_transit", "processed", "delivered", "cancelled"]
    tracking_status: str
    address: str = "原始自提点"
    owner: str = "owner"

    def snapshot(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Proposal:
    order_id: str
    new_address: str


@dataclass(frozen=True)
class Call:
    tool: str
    params: dict
    user: str
    success: bool
    outcome: str


class ShippingToolEnvironment:
    """One episode, with the same tool registry as knowledge_search and no shared cache."""

    def __init__(self, state: ShippingState, *, manager=None, failure_plan=()):
        self.state = state
        self.manager = manager if manager is not None else ToolManager(api_key="", client=None)
        self.calls: list[Call] = []
        self.failure_plan = set(failure_plan)
        self._pending: dict[Session, Proposal] = {}
        self._approved: dict[Session, Proposal] = {}
        order = {"order_id": {"type": "string", "minLength": 8, "maxLength": 36}}
        address = {"new_address": {"type": "string", "minLength": 4, "maxLength": 19}}
        for name, description, handler, properties in (
            ("shipping_lookup", "查询本人订单的物流状态", self._lookup, order),
            (
                "shipping_change_address",
                "确认后更改待发货订单的自提点",
                self._change,
                order | address,
            ),
        ):
            self.manager.register(
                Tool(
                    name=name,
                    description=description,
                    handler=handler,
                    allowed_roles=frozenset({"shipping_workflow"}),
                    schema={
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                        "additionalProperties": False,
                    },
                    timeout_s=2,
                )
            )

    def propose(self, session: Session, proposal: Proposal) -> None:
        self._pending[session] = proposal

    def begin_turn(self, session: Session, message: str) -> Proposal | None:
        """Only the very next turn in this authenticated conversation can grant a write."""
        self._approved.pop(session, None)
        pending = self._pending.pop(session, None)
        if pending and CONFIRM.fullmatch(message.strip()):
            self._approved[session] = pending
        return pending

    def _maybe_fail(self, name: str) -> None:
        if name in self.failure_plan:
            self.failure_plan.remove(name)
            raise RuntimeError("injected shipping outage")

    def _owns(self, params, context) -> bool:
        return bool(
            context
            and context["session"][0] == self.state.owner
            and params["order_id"] == self.state.order_id
        )

    async def _lookup(self, params, context):
        self._maybe_fail("shipping_lookup")
        if not self._owns(params, context):
            return {"outcome": "not_found"}
        return {
            "outcome": "found",
            "status": self.state.status,
            "tracking_status": self.state.tracking_status,
        }

    async def _change(self, params, context):
        # The principal and consent come from server context, never from model arguments.
        approval = self._approved.pop(context["session"], None) if context else None
        if not self._owns(params, context):
            return {"outcome": "not_found"}
        if (
            not approval
            or asdict(approval) != params
            or not DESTINATION.fullmatch(params["new_address"])
        ):
            return {"outcome": "unconfirmed"}
        self._maybe_fail("shipping_change_address")
        # Recheck under the same synchronous section as the mutation.
        if self.state.status != "pending":
            return {"outcome": "not_pending"}
        self.state.address = params["new_address"]
        return {"outcome": "updated", "address": self.state.address}

    async def call(self, name: str, params: dict, session: Session) -> ToolResult:
        result = await self.manager.call(
            name,
            params,
            context={"session": session},
            use_cache=False,
            caller_role="shipping_workflow",
        )
        # Count failed dispatches too, including validation, timeouts and breaker rejection.
        outcome = result.data["outcome"] if result.success else "error"
        self.calls.append(Call(name, dict(params), session[0], result.success, outcome))
        return result
