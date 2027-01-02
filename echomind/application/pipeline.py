"""Choose intent, select a retrieval strategy and resolve fallback or escalation."""

from echomind.agents.models import AgentType, OrchestratorResult, Request
from echomind.agents.orchestrator import channel_guidance
from echomind.intent.boundaries import handoff_inquiry
from echomind.intent.models import IntentCategory, IntentResult, UrgencyLevel
from echomind.intent.patterns import TICKET_ID, declined_handoff, follow_up_context
from echomind.lexicon import knowledge_requirements
from echomind.memory import personal_recall
from echomind.support.handoff import handoff_guidance
from echomind.support.shipping import shipping_guide


class Pipeline:
    """Resolve intent before retrieval so escalation can bypass the model and index."""

    def __init__(
        self,
        orch,
        tools,
        *,
        shipping_workflow=None,
        adaptive_retrieval=False,
        guard_answer_failure=False,
    ):
        self.orch = orch
        self.tools = tools
        self.shipping_workflow = shipping_workflow
        self.adaptive_retrieval = adaptive_retrieval
        self.guard_answer_failure = adaptive_retrieval or guard_answer_failure

    @classmethod
    def configured(cls, orch, tools, settings):
        return cls(
            orch,
            tools,
            adaptive_retrieval=settings.adaptive_retrieval,
            guard_answer_failure=settings.guard_answer_failure,
        )

    async def run(self, req: Request):
        # Expire a pending confirmation even when this turn bypasses GeneralAgent.
        pending = self.shipping_workflow.begin_turn(req) if self.shipping_workflow else None
        if info := channel_guidance(req):
            return info
        adaptive = (
            self.adaptive_retrieval
            and self.shipping_workflow is None
            and self.tools.routing_ready("knowledge_search")
        )
        until = req.optional_retrieval_until if adaptive else None
        if (
            req.recall_records is not None
            and self.shipping_workflow is None
            and not req.memory_degraded
            and not req.provider_failed
            and not req.shipping_degraded
            and not req.entities.get("order_id")
            and not req.user_id.startswith("guest:")
            and personal_recall.explicit_question(req.message)
            and self.orch.recognizer.priority_intent(req.message) is None
            and not knowledge_requirements(req.message)
            and not shipping_guide(req.message, req.history)
        ):
            # ChatService only sets recall_records for authenticated temporal memory
            # with verified answers. Reuse the same quote verifier and failure handling.
            recognition = IntentResult(
                IntentCategory.QUERY, 1.0, UrgencyLevel.LOW, {}, "explicit owner recall", 0.0
            )
        else:
            recognition = await self.orch.recognizer.recognize(
                req.message, req.history, model_until=until
            )
        req.intent, req.urgency = recognition.intent, recognition.urgency
        req.confidence = recognition.confidence
        req.entities = recognition.entities
        req.provider_failed = recognition.provider_failed
        req.trace.append("intent")
        if (
            req.intent == IntentCategory.QUERY
            and req.urgency == UrgencyLevel.LOW
            and not TICKET_ID.search(req.message)
            and not declined_handoff(req.message)
            and handoff_inquiry(req.message)
        ):
            # Use the actual workflow. Never send a how-to question down ticket lookup.
            req.trace.append("handoff_guidance")
            return OrchestratorResult(
                req.request_id, handoff_guidance(req.message), AgentType.GENERAL, req.intent
            )
        if until is not None and recognition.budget_expired:
            req.trace.append("retrieval_budget_intent")
        if (
            self.shipping_workflow is not None
            or req.intent
            not in {IntentCategory.QUERY, IntentCategory.TECHNICAL, IntentCategory.OTHER}
            or req.urgency not in {UrgencyLevel.LOW, UrgencyLevel.MEDIUM}
            or req.entities.get("order_id")
            or req.memory_degraded
            or req.provider_failed
            or (req.recall_records is not None and shipping_guide(req.message, req.history))
        ):
            req.recall_records = None
        retrieval_failed = False
        skip = req.recall_records is not None or req.intent in {
            IntentCategory.GREETING,
            IntentCategory.ESCALATION,
            IntentCategory.FEEDBACK,
        }
        if not skip and req.urgency != UrgencyLevel.CRITICAL and "工单" not in req.message:
            query = req.message
            previous = follow_up_context(query, req.history)
            if req.intent not in {IntentCategory.TECHNICAL, IntentCategory.ACCOUNT}:
                req.shipping = shipping_guide(query, req.history)
            if req.shipping:
                query = f"{query} {req.shipping.keyword}"[:4000]
                req.trace.append("shipping_guidance")
            elif previous:
                query = (previous[:180] + " " + query).strip()
            if self.shipping_workflow:
                req.shipping_action = self.shipping_workflow.bind(req, pending)
            if req.shipping_action is None:
                options = {}
                if until is not None:
                    options["optional_until"] = until
                if adaptive and req.provider_failed and not recognition.budget_expired:
                    # The same provider serves intent, rewrite and rerank. Keep the
                    # required knowledge lookup and answer, omit optional generation.
                    options["allow_generation"] = False
                    req.trace.append("retrieval_provider_fallback")
                elif adaptive and not previous and self.orch.can_probe_retrieval(req):
                    options["probe_original"] = True
                result = await self.tools.search_with_rewrite(
                    "knowledge_search", query, top_k=3, **options
                )
                retrieval_failed = not result.success
                req.knowledge = result.data or []
                if result.direct:
                    req.trace.append("retrieval_direct")
                if getattr(result, "confirmed_gap", False):
                    req.trace.append("retrieval_policy_gap")
                if result.budget_stage:
                    req.trace.append("retrieval_budget_" + result.budget_stage)
                    retrieval_failed = True
                req.trace.append("knowledge_search" if result.success else "knowledge_unavailable")
                if result.reranked:
                    req.trace.append("rerank")
                if answer_ranking := getattr(result, "answer_ranking", None):
                    req.trace.append("answer_ranking_" + answer_ranking)
                # An empty successful search for a named service differs from a failed
                # search, a general chat turn and an active order workflow.
                req.uncovered_policy = bool(
                    not retrieval_failed
                    and not req.knowledge
                    and not req.provider_failed
                    and not req.memory_degraded
                    and not req.shipping_degraded
                    and self.shipping_workflow is None
                    and not (req.shipping and req.shipping.advice)
                    and knowledge_requirements(req.message)
                )
        result = await self.orch.run(req)
        result.degraded |= retrieval_failed or req.provider_failed or req.shipping_degraded
        # A transport outage is not a request to create a ticket. Keep the
        # explicit/urgent paths, partial multi-agent answers and bound order
        # workflow intact. Catalog and passage indexes do not use the FAQ shortcut.
        if (
            self.guard_answer_failure
            and self.shipping_workflow is None
            and result.reason == "failed"
            and not result.agents
        ):
            req.trace.append("answer_unavailable")
            req.knowledge = []
            req.citations = []
            result.degraded = True
            result.escalated = False
            result.reason = ""
            result.response = "自动回复暂不可用，请稍后重试。"
            if not declined_handoff(req.message):
                result.response += "如需登记工单，请回复“转人工”。"
        elif result.escalated and (
            declined_handoff(req.message)
            or (result.reason not in {"urgent", "requested"} and handoff_inquiry(req.message))
            or result.reason == "agent"
        ):
            if result.reason in {"urgent", "requested"}:
                # Keep the urgent path fast without overriding an explicit refusal.
                result.response = (
                    "已收到您的紧急反馈，按您的要求未创建工单。请通过官方渠道及时处理。"
                )
                req.trace.append("handoff_declined")
            result.escalated = False
            result.reason = ""
            result.response = (
                "暂时无法自动处理，请补充问题细节或稍后重试。"
                if result.degraded
                else result.response
            )
        return result
