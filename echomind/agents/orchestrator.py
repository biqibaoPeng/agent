"""Route requests, coordinate agents and return explicit decisions for the application."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from anthropic import AsyncAnthropic

from echomind.agents.base import BaseAgent
from echomind.agents.models import AgentResponse, AgentType, OrchestratorResult, Request
from echomind.agents.specialists import BillingAgent, GeneralAgent, TechnicalAgent
from echomind.evidence import insufficient_reply
from echomind.intent.models import IntentCategory, UrgencyLevel
from echomind.intent.patterns import TICKET_ID
from echomind.intent.recognizer import IntentRecognizer
from echomind.intent.support import IntentSupport
from echomind.memory import personal_recall
from echomind.providers.client import ModelClient, before_deadline
from echomind.support import handoff
from echomind.support.shipping import (
    TRACKING_NUMBER,
    claim_policy_question,
    missing_delivery_policy,
    personal_shipping_request,
)

logger = logging.getLogger(__name__)


def channel_guidance(req: Request) -> OrchestratorResult | None:
    """The available action is a ticket. Never silently substitute it for outside contact."""
    if ("工单" in req.message and TICKET_ID.search(req.message)) or not handoff.channel_request(
        req.message
    ):
        return None
    req.intent, req.urgency, req.confidence = IntentCategory.QUERY, UrgencyLevel.LOW, 1.0
    req.trace.extend(["intent", "handoff_guidance"])
    return OrchestratorResult(
        req.request_id, handoff.handoff_guidance(req.message), AgentType.GENERAL, req.intent
    )


class AgentOrchestrator:
    """
    多 Agent 编排器。

    路由逻辑（三层）：
      1. 意图 → Agent 类型映射
      2. 同类多实例时按 routing_score() 选最优
      3. 专属 Agent 失败时降级到 GeneralAgent
    """

    # 意图 → Agent 类型的静态映射（路由表）
    _INTENT_ROUTING: Dict[IntentCategory, AgentType] = {
        IntentCategory.TECHNICAL: AgentType.TECHNICAL,
        IntentCategory.BILLING: AgentType.BILLING,
        IntentCategory.ACCOUNT: AgentType.GENERAL,
        IntentCategory.ESCALATION: AgentType.ESCALATION,
        # 其余意图 → GENERAL（默认）
    }

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        skill_manager: Optional[Any] = None,
        client: ModelClient | None = None,
        intent_strategy: str = "static",
        evidence_policy: str = "legacy",
        intent_support: IntentSupport | None = None,
        intent_service_review: bool = True,
        intent_service_recovery: bool = True,
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        client = client or (
            AsyncAnthropic(**kwargs, timeout=10, max_retries=0) if api_key else None
        )

        self._intent_recognizer = IntentRecognizer(
            api_key=api_key,
            base_url=base_url,
            model=model,
            client=client,
            intent_strategy=intent_strategy,
            support=intent_support,
            service_review=intent_service_review,
            service_recovery=intent_service_recovery,
        )
        self._skill_manager = skill_manager
        self._verify_evidence = client is not None and evidence_policy == "verified"

        # Agent 池：每种类型可有多个实例（水平扩展）
        self._pool: Dict[AgentType, List[BaseAgent]] = {
            AgentType.GENERAL: [GeneralAgent(client, model, skill_manager)],
            AgentType.TECHNICAL: [TechnicalAgent(client, model, skill_manager)],
            AgentType.BILLING: [BillingAgent(client, model, skill_manager)],
        }

    @property
    def recognizer(self):
        return self._intent_recognizer

    def set_skill_manager(self, skill_manager: Optional[Any]) -> None:
        """更新 SkillManager 引用，供运行时重载或测试替换使用。"""
        self._skill_manager = skill_manager
        for agents in self._pool.values():
            for agent in agents:
                agent._skill_manager = skill_manager

    # ── 主入口 ────────────────────────────────────────────────────────────────

    async def run(self, req: Request) -> OrchestratorResult:
        """
        处理一次请求的完整流程：
          意图识别 → 路由选 Agent → 执行 → 检查升级 → 返回结果
        """
        t0 = time.perf_counter()

        # A caller can also invoke the orchestrator without the HTTP pipeline.
        if (
            req.intent is None
            or req.intent == IntentCategory.ESCALATION
            or req.urgency == UrgencyLevel.CRITICAL
        ):
            if info := channel_guidance(req):
                return info
        # 1. 意图识别（如果调用方已识别则跳过）
        if req.intent is None:
            intent_result = await self._intent_recognizer.recognize(
                req.message, history=req.history
            )
            req.intent = intent_result.intent
            req.urgency = intent_result.urgency

        if req.intent == IntentCategory.ESCALATION or req.urgency == UrgencyLevel.CRITICAL:
            if not self._intent_recognizer.permits_handoff(req.message):
                # Re-check the user's own words here, even for a pre-classified Request.
                req.trace.append("handoff_confirmation")
                return OrchestratorResult(
                    request_id=req.request_id,
                    response=handoff.handoff_guidance(req.message),
                    agent_type=AgentType.GENERAL,
                    intent=req.intent,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
            return OrchestratorResult(
                request_id=req.request_id,
                response="已收到您的人工处理请求。",
                agent_type=AgentType.ESCALATION,
                intent=req.intent,
                escalated=True,
                reason="urgent" if req.urgency == UrgencyLevel.CRITICAL else "requested",
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        if "工单" in req.message and req.intent == IntentCategory.QUERY:
            return await self._ticket_query(req, t0)
        if req.recall_records is not None:
            # A read-only lookup never creates a ticket, including on model failure.
            req.knowledge = []
            req.context = personal_recall.render(req.recall_records)
            req.trace.append("memory_recall")
            if req.recall_unavailable:
                req.trace.append("memory_store_unavailable")
                return OrchestratorResult(
                    request_id=req.request_id,
                    intent=req.intent,
                    agent_type=AgentType.GENERAL,
                    response="暂时无法核对历史记录，请稍后重试。",
                    degraded=True,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
            response = await self._execute(req, AgentType.GENERAL, fallback_allowed=False)
            return OrchestratorResult(
                request_id=req.request_id,
                intent=req.intent,
                agent_type=AgentType.GENERAL,
                response=response.content
                if response.success
                else "暂时无法核对历史记录，请稍后重试。",
                degraded=not response.success,
                agents=["general"] if response.success else [],
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        if (
            self._verify_evidence
            and req.uncovered_policy
            and not req.knowledge
            and req.shipping_action is None
        ):
            req.trace.append("policy_uncovered")
            return OrchestratorResult(
                request_id=req.request_id,
                intent=req.intent,
                agent_type=self._route(req.intent, req.urgency),
                response=missing_delivery_policy(req.message)
                or insufficient_reply(req.message, policy_gap=True),
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        collaboration = self._collaboration_targets(req)
        if len(collaboration) > 1:
            result = await self.run_parallel(req, collaboration)
            result.latency_ms = (time.perf_counter() - t0) * 1000
            return result

        # 2. 路由：选择 Agent 类型
        agent_type = self._route(req.intent, req.urgency)
        # Limit verification to a single knowledge answer. Receipts and operational
        # shipping instructions have independent sources of authority.
        req.verify_evidence = bool(
            self._verify_evidence
            and req.knowledge
            and req.shipping_action is None
            and (not (req.shipping and req.shipping.advice) or claim_policy_question(req.message))
        )

        # 3. 执行（含降级）
        response = await self._execute(req, agent_type)

        return OrchestratorResult(
            request_id=req.request_id,
            response=response.content if response.success else "自动回复暂不可用，需要人工协助。",
            agent_type=response.agent_type,
            intent=req.intent,
            escalated=response.escalate or not response.success,
            degraded=not response.success or response.agent_type != agent_type,
            reason="failed" if not response.success else "agent" if response.escalate else "",
            agents=[response.agent_type.value] if response.success else [],
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    async def _ticket_query(self, req: Request, start: float) -> OrchestratorResult:
        """A read must never create a ticket, including when the provider fails."""
        ids = TICKET_ID.findall(req.message)
        content = "请提供一个完整的 32 位工单号，以便查询进度。"
        degraded = False
        agents = []
        if len(ids) == 1 and req.ticket_lookup:
            # The command printed on a committed receipt already names the one
            # allowed read. Both paths use the same owner-bound lookup.
            if req.message.strip() == handoff.ticket_command(ids[0]):
                content = "工单状态为 " + await req.ticket_lookup(ids[0])
                req.trace.append("ticket_status")
            else:
                reply = await self._execute(req, AgentType.GENERAL)
                if reply.success:
                    agents.append(reply.agent_type.value)
                    content = reply.content
                else:
                    degraded = True
                    content = "工单状态为 " + await req.ticket_lookup(ids[0])
                    req.trace.append("ticket_lookup_fallback")
        return OrchestratorResult(
            request_id=req.request_id,
            response=content,
            intent=req.intent,
            agent_type=AgentType.GENERAL,
            agents=agents,
            degraded=degraded,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    async def run_parallel(self, req: Request, agent_types: List[AgentType]) -> OrchestratorResult:
        """
        并行派发给多个 Agent，合并结果。
        适用于复杂问题（如同时涉及技术和账单）。
        """
        t0 = time.perf_counter()
        tasks = [self._execute(req, at, fallback_allowed=False) for at in agent_types]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        good = [r for r in responses if isinstance(r, AgentResponse) and r.success]
        degraded = len(good) < len(agent_types)
        if not good:
            fallback = await self._execute(req, AgentType.GENERAL)
            if fallback.success:
                good.append(fallback)
        escalate = (
            any(r.escalate for r in good)
            or not good
            or (degraded and good[0].agent_type != AgentType.GENERAL)
        )
        parts = [f"[{r.agent_type.value}]\n{r.content}" for r in good]
        if degraded and escalate:
            parts.append("部分问题未能自动处理，需要人工协助。")
        return OrchestratorResult(
            request_id=req.request_id,
            response="\n\n".join(parts),
            agent_type=good[0].agent_type if good else AgentType.ESCALATION,
            intent=req.intent,
            escalated=escalate,
            degraded=degraded,
            reason=("failed" if degraded else "agent") if escalate else "",
            agents=[r.agent_type.value for r in good],
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    # ── 路由逻辑 ──────────────────────────────────────────────────────────────

    def _route(
        self, intent: Optional[IntentCategory], urgency: Optional[UrgencyLevel]
    ) -> AgentType:
        """
        三层路由决策：
          1. 意图映射
          2. 紧急度覆盖（CRITICAL 直接升级）
          3. 默认 GENERAL
        """
        if urgency == UrgencyLevel.CRITICAL:
            return AgentType.ESCALATION

        if intent and intent in self._INTENT_ROUTING:
            target = self._INTENT_ROUTING[intent]
            # 如果目标类型有可用实例则使用，否则降级
            if target in self._pool and self._pool[target]:
                return target

        return AgentType.GENERAL

    def can_probe_retrieval(self, req: Request) -> bool:
        """Only the first turn of a low-risk knowledge request can take a shortcut."""
        return (
            self._verify_evidence
            and req.intent
            in {
                IntentCategory.QUERY,
                IntentCategory.TECHNICAL,
                IntentCategory.ACCOUNT,
                IntentCategory.BILLING,
            }
            and req.urgency in {UrgencyLevel.LOW, UrgencyLevel.MEDIUM}
            and req.confidence >= self.recognizer.threshold
            and not req.provider_failed
            and not req.memory_degraded
            and not req.has_prior_context
            and not req.history
            and not req.context
            and not req.shipping
            and req.shipping_action is None
            and not req.shipping_degraded
            and not req.entities.get("order_id")
            and not personal_shipping_request(req.message)
            and not TICKET_ID.search(req.message)
            and "工单" not in req.message
            and self._route(req.intent, req.urgency) != AgentType.ESCALATION
            and len(self._collaboration_targets(req)) < 2
        )

    def _collaboration_targets(self, req: Request) -> List[AgentType]:
        """
        判断是否需要多个 Agent 并行协作。

        意图识别通常只返回一个主意图；这里用领域关键词补充检测复合问题，
        例如"登录报错且被重复扣款"需要技术和账单 Agent 同时处理。
        """
        msg = TICKET_ID.sub("", TRACKING_NUMBER.sub("", req.message.lower()))
        targets: List[AgentType] = []

        technical_kws = ["崩溃", "报错", "error", "crash", "无法登录", "登录失败", "500错误", "401"]
        billing_kws = ["退款", "扣款", "发票", "账单", "支付", "订阅", "refund", "invoice"]

        if req.intent == IntentCategory.TECHNICAL or any(kw in msg for kw in technical_kws):
            targets.append(AgentType.TECHNICAL)
        if req.intent == IntentCategory.BILLING or any(kw in msg for kw in billing_kws):
            targets.append(AgentType.BILLING)
            if req.shipping and AgentType.TECHNICAL not in targets:
                targets.append(AgentType.GENERAL)

        # 保持顺序去重，并只返回当前有实例的 Agent 类型。
        deduped = list(dict.fromkeys(targets))
        return [agent_type for agent_type in deduped if self._pool.get(agent_type)]

    def _best_agent(self, agent_type: AgentType) -> Optional[BaseAgent]:
        """
        性能路由：从同类 Agent 中选 routing_score() 最高的。
        这是"基于在线表现动态调整路由"的核心。
        """
        agents = self._pool.get(agent_type, [])
        if not agents:
            return None
        return max(agents, key=lambda a: a.stats.routing_score())

    async def _execute(
        self, req: Request, agent_type: AgentType, fallback_allowed: bool = True
    ) -> AgentResponse:
        """执行 Agent，失败时降级到 GeneralAgent。"""
        agent = self._best_agent(agent_type)
        if agent is None and fallback_allowed:
            agent = self._best_agent(AgentType.GENERAL)
        if agent is None:
            return AgentResponse(
                agent_type=AgentType.GENERAL,
                content="服务暂时不可用，请稍后重试。",
                success=False,
            )

        response = await agent.handle(req)

        # 专属 Agent 失败时降级到 GeneralAgent
        if fallback_allowed and not response.success and agent.agent_type != AgentType.GENERAL:
            fallback = self._best_agent(AgentType.GENERAL)
            if fallback:
                # Both agents share a provider. A second generation must leave
                # time to return the failure and persist the conversation.
                retry = await before_deadline(req.optional_retrieval_until, fallback.handle, req)
                if retry is not None:
                    logger.warning("%s 失败，降级到 GeneralAgent", agent_type.value)
                    return retry
                req.trace.append("fallback_budget_exhausted")
                logger.warning("备用回答预算已耗尽")

        return response

    # ── 统计（供 Monitor 读取）────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        result = {}
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                result[key] = {
                    "total": agent.stats.total,
                    "success_rate": round(agent.stats.success_rate, 3),
                    "avg_ms": round(agent.stats.avg_ms, 1),
                    "monitor_penalty": round(agent.stats.monitor_penalty, 3),
                    "routing_score": round(agent.stats.routing_score(), 3),
                }
        return result

    def update_routing_penalties(self, penalties: Dict[str, float]) -> None:
        """
        接收 Monitor 的在线表现反馈，动态调整路由惩罚项。

        penalties 的 key 使用 get_stats() 中的 agent key，例如 technical_0。
        """
        for agent_type, agents in self._pool.items():
            for i, agent in enumerate(agents):
                key = f"{agent_type.value}_{i}"
                penalty = penalties.get(key, 0.0)
                agent.stats.monitor_penalty = min(max(penalty, 0.0), 0.9)
