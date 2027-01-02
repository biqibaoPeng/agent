import pytest

from echomind.agents.models import AgentResponse, AgentStats, AgentType, Request
from echomind.agents.orchestrator import AgentOrchestrator
from echomind.intent.models import IntentCategory, UrgencyLevel


class FakeAgent:
    def __init__(self, agent_type, success=True):
        self.agent_type = agent_type
        self.success = success
        self.stats = AgentStats()

    async def handle(self, req):
        self.stats.total += 1
        if self.success:
            self.stats.success += 1
        return AgentResponse(
            agent_type=self.agent_type,
            content=f"handled by {self.agent_type.value}",
            success=self.success,
            escalate=False,
        )


@pytest.mark.asyncio
async def test_failed_specialist_falls_back_to_general():
    orchestrator = AgentOrchestrator(api_key="test-key", base_url="https://example.invalid")
    general = FakeAgent(AgentType.GENERAL)
    technical = FakeAgent(AgentType.TECHNICAL, success=False)
    orchestrator._pool = {AgentType.GENERAL: [general], AgentType.TECHNICAL: [technical]}

    result = await orchestrator.run(
        Request(
            message="应用报错",
            user_id="u1",
            conv_id="c1",
            intent=IntentCategory.TECHNICAL,
            urgency=UrgencyLevel.LOW,
        )
    )

    assert result.agent_type is AgentType.GENERAL
    assert "general" in result.response
    assert technical.stats.total == 1


@pytest.mark.asyncio
async def test_compound_request_runs_multiple_domains_in_parallel():
    orchestrator = AgentOrchestrator(api_key="test-key", base_url="https://example.invalid")
    orchestrator._pool = {
        AgentType.GENERAL: [FakeAgent(AgentType.GENERAL)],
        AgentType.TECHNICAL: [FakeAgent(AgentType.TECHNICAL)],
        AgentType.BILLING: [FakeAgent(AgentType.BILLING)],
    }
    result = await orchestrator.run(
        Request(
            message="登录报错，而且被重复扣款",
            user_id="u1",
            conv_id="c1",
            intent=IntentCategory.TECHNICAL,
            urgency=UrgencyLevel.LOW,
        )
    )

    assert result.agent_type is AgentType.TECHNICAL
    assert "technical" in result.response
    assert "billing" in result.response
