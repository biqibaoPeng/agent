"""Support agents for general, technical and billing requests."""

import logging

from echomind.agents.base import BaseAgent
from echomind.agents.models import AgentType, Request
from echomind.support.shipping import unverified_address_claim

logger = logging.getLogger(__name__)


class GeneralAgent(BaseAgent):
    agent_type = AgentType.GENERAL
    system_prompt = (
        "你是 EchoMind 智能客服。友好、简洁地回答用户问题。"
        "如果问题超出你的能力范围，明确说明并建议转接专业客服。"
    )

    async def _call_llm(self, req: Request) -> str:
        if req.shipping_action is not None:
            return await req.shipping_action()
        answer = await super()._call_llm(req)
        if (
            self._client is not None
            and req.shipping
            and req.shipping.keyword == "收货地址"
            and unverified_address_claim(answer)
        ):
            req.trace.append("shipping_claim_blocked")
            advice = req.shipping.advice
            if "客服" not in advice:
                advice += "如需修改，请联系官方客服核实。"
            return "当前对话未执行改址。" + advice
        return answer


class TechnicalAgent(BaseAgent):
    agent_type = AgentType.TECHNICAL
    system_prompt = (
        "你是技术支持专家。专注于：故障排查、错误诊断、系统配置。"
        "提供清晰的步骤化解决方案。遇到需要后台操作的问题，说明需要升级处理。"
    )


class BillingAgent(BaseAgent):
    agent_type = AgentType.BILLING
    system_prompt = (
        "你是账单服务专家。专注于：账单查询、退款申请、发票问题、订阅管理。"
        "对财务问题保持准确和专业。涉及实际退款操作时，说明需要人工审核。"
    )
