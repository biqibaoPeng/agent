"""Receipt commands must stay local, with the caller's original access check."""

from unittest.mock import AsyncMock

import pytest

from echomind.agents.models import Request
from echomind.agents.orchestrator import AgentOrchestrator
from echomind.intent.models import IntentCategory
from echomind.support.handoff import ticket_receipt
from echomind.support.tickets import TicketRegistration

TICKET = "401" + "b" * 29


def query(message, lookup):
    return Request(message, "owner", "support", intent=IntentCategory.QUERY, ticket_lookup=lookup)


@pytest.mark.parametrize("status", ["open", "in_progress", "resolved", "未找到"])
async def test_exact_receipt_is_a_read_with_no_model_or_fake_agent(status):
    ticket = TicketRegistration(TICKET, "open", True)
    receipt = ticket_receipt("已收到", "快递未送达", ticket)
    command = next(line for line in receipt.splitlines() if line.startswith("查询工单 "))
    lookup = AsyncMock(return_value=status)
    req = query(command, lookup)
    orch = AgentOrchestrator("")
    orch._execute = AsyncMock(side_effect=AssertionError("Unexpected model dispatch"))
    reply = await orch.run(req)
    lookup.assert_awaited_once_with(TICKET)
    assert not reply.degraded and not reply.escalated and not reply.agents
    assert reply.response == "工单状态为 " + status
    assert req.trace == ["ticket_status"]


@pytest.mark.parametrize("invalid", ["", TICKET[:-1], TICKET + "e", TICKET + " 和 " + "c" * 32])
async def test_missing_or_ambiguous_receipt_never_reads(invalid):
    lookup = AsyncMock()
    req = query("查询工单 " + invalid, lookup)
    response = await AgentOrchestrator("").run(req)
    lookup.assert_not_called()
    assert "工单号" in response.response and not req.trace
    assert not response.escalated


async def test_command_without_authorized_lookup_cannot_dispatch_or_read():
    orch = AgentOrchestrator("")
    orch._execute = AsyncMock(side_effect=AssertionError("Unexpected tool dispatch"))
    req = query("查询工单 " + TICKET, None)
    response = await orch.run(req)
    assert "工单号" in response.response and not req.trace
    assert not response.escalated
