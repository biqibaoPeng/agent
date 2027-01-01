"""Application services shared by HTTP endpoints, CLI and evaluation."""

import asyncio
import logging
import time
from contextlib import AsyncExitStack, asynccontextmanager

from anthropic import AsyncAnthropic

from agents.agent_orchestrator import (
    AgentOrchestrator,
    AgentType,
    OrchestratorResult,
    Request,
    channel_guidance,
)
from core import personal_recall, privacy
from core.handoff import handoff_guidance, ticket_receipt
from core.intent_boundaries import handoff_inquiry
from core.intent_recognizer import (
    TICKET_ID,
    IntentCategory,
    IntentResult,
    UrgencyLevel,
    declined_handoff,
    follow_up_context,
)
from core.intent_support import IntentSupport
from core.lexicon import knowledge_requirements, supports_operation
from core.openai_responses import OpenAIResponsesClient
from core.shipping import shipping_guide
from core.skill_loader import SkillManager
from evaluation.evaluator import EndToEndEvaluator
from mcp.knowledge_base import KnowledgeBase
from mcp.tool_manager import MCPToolManager, Tool
from memory.conversation_memory import MemoryManager
from memory.episode_subjects import linked_target, requested_path
from memory.summary_budget import SummaryBudget, is_preference_statement
from monitor.performance_monitor import PerformanceMonitor
from tools.tickets import TicketStore

logger = logging.getLogger(__name__)


def knowledge_tool(kb, *, require_calibration=False):
    return Tool(
        name="knowledge_search",
        description="检索知识库",
        handler=kb.search_handler,
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": 4000},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        cache_ttl=300,
        timeout_s=5,
        supports_rerank=True,
        local_ranker=kb if getattr(kb, "reranker", None) is not None else None,
        routing_ready=kb.calibrated_corpus if require_calibration else None,
        confirmed_gap=kb.confirmed_policy_gap if require_calibration else None,
        # Keep policy constraints from the original query through model rewrites.
        accept_result=lambda query, item: supports_operation(
            knowledge_requirements(query), item.get("title", "") + " " + item["content"]
        ),
    )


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


class ChatService:
    def __init__(self, settings, pipeline, memory, tickets, monitor):
        self.settings = settings
        self.pipeline = pipeline
        self.memory = memory
        self.tickets = tickets
        self.monitor = monitor
        self._locks = [asyncio.Lock() for _ in range(128)]
        self._profiles = {}

    async def close(self):
        pending = list(self._profiles.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    async def _profile(self, user, conv):
        try:
            await self.memory.update_profile(user, conv)
        except Exception as exc:
            logger.warning("画像更新失败 %s", type(exc).__name__)
        finally:
            self._profiles.pop(user, None)

    async def answer(self, req: Request):
        start = time.perf_counter()
        status = "error"
        reason = ""
        try:
            async with asyncio.timeout(self.settings.chat_timeout) as timer:
                # Optional retrieval and a specialist retry share an absolute deadline.
                # Reserve the last third for required answering and storage.
                # Waiting for the conversation lock counts against both deadlines.
                # A read-only recall may retry once. Lock contention and fetching history
                # consume the same budget. Leave a margin for recording the turn.
                req.recall_until = timer.when() - min(1.0, self.settings.chat_timeout / 10)
                if self.settings.adaptive_retrieval:
                    req.optional_retrieval_until = timer.when() - self.settings.chat_timeout / 3
                async with self._locks[hash((req.user_id, req.conv_id)) % len(self._locks)]:
                    budget = SummaryBudget.for_request(timer.when(), self.settings.chat_timeout)
                    response = await self._turn(req, budget)
            elapsed = time.perf_counter() - start
            reason = response.pop("reason")
            status = "degraded" if response["degraded"] else "ok"
            return {**response, "latency_ms": round(elapsed * 1000, 2)}
        except TimeoutError:
            status = "timeout"
            raise
        finally:
            self.monitor.observe(status, time.perf_counter() - start, reason, trace=req.trace)
            logger.info(
                "chat request_id=%s status=%s duration_ms=%.1f",
                req.request_id,
                status,
                (time.perf_counter() - start) * 1000,
            )

    def _attach_history(self, req, ctx):
        recent = [{"role": m.role.value, "content": m.content} for m in ctx.recent_messages[-6:]]
        if self.settings.mode != "live":
            req.history = recent
            req.context = ctx.to_prompt_text()
            return
        # Withholding old content must not turn a later turn into an initial
        # retrieval probe. Personal recall has its own, separately quoted input.
        req.has_prior_context = bool(
            recent or ctx.relevant_history or ctx.summary or ctx.user_profile
        )
        req.history = privacy.scoped_history(req.message, recent)
        preferences = privacy.display_preferences(ctx.user_profile)
        visible = []
        if preferences:
            visible.append("[表达偏好] " + "、".join(preferences))
        if req.history:
            visible.append("[最近对话]\nuser: " + req.history[0]["content"])
        req.context = "\n".join(visible)

    async def _turn(self, req, summary_budget):
        req.message = privacy.redact(req.message)
        user, conv = req.user_id, req.conv_id
        # Direct handoff must remain available during a Chroma or model outage.
        # A status lookup receives only the supplied id, not previous conversation data.
        priority = self.pipeline.orch.recognizer.priority_intent(req.message)
        ctx = None
        preference = False
        if priority is None:
            private_recall = (
                self.settings.mode == "live"
                and self.settings.memory_retrieval == "temporal"
                and self.settings.evidence_policy == "verified"
                and not user.startswith("guest:")
            )
            options = {}
            if (
                private_recall
                and self.settings.memory_links
                and self.pipeline.shipping_workflow is None
                and personal_recall.explicit_question(req.message)
                and not knowledge_requirements(req.message)
            ):
                options["links"] = True
            ctx = await self.memory.get_context(user, conv, query=req.message, **options)
            self._attach_history(req, ctx)
            req.memory_degraded = ctx.degraded
            if private_recall:
                if personal_recall.eligible(req.message):
                    req.recall_records = personal_recall.records(
                        ctx, linked=bool(options.get("links"))
                    )
                    req.recall_unavailable = ctx.history_unavailable
                    if options.get("links") and not req.recall_unavailable:
                        req.recall_target = linked_target(req.message, req.recall_records)
                        if (
                            requested_path(req.message)
                            and not ctx.recent_messages
                            and not req.recall_target
                        ):
                            # Do not expose unrelated archive records or ask a model to
                            # complete a missing property from a different object.
                            req.recall_records = []
                            req.missing_recall_path = True
                elif self.pipeline.shipping_workflow is None:
                    preference = is_preference_statement(req.message)

        async def lookup(ticket_id):
            try:
                ticket = await asyncio.to_thread(self.tickets.get, ticket_id, user)
                return ticket["status"]
            except KeyError:
                return "未找到"

        req.ticket_lookup = lookup
        if preference:
            # Acknowledge receipt only. The ordinary write below can still fail.
            req.intent, req.confidence, req.urgency = IntentCategory.OTHER, 1.0, UrgencyLevel.LOW
            req.trace.extend(["intent", "preference_acknowledged"])
            result = OrchestratorResult(req.request_id, "收到。", AgentType.GENERAL, req.intent)
        else:
            result = await self.pipeline.run(req)
        ticket_id = None
        if result.escalated:
            ticket = await asyncio.to_thread(
                self.tickets.register, user, conv, result.reason, req.message
            )
            ticket_id = ticket.ticket_id
            req.trace.append("create_ticket")
            result.response = ticket_receipt(result.response, req.message, ticket)
        memory_degraded = await self.memory.add_turn(
            user,
            conv,
            req.message,
            result.response,
            context=ctx,
            compact=priority is None,
            summary_budget=summary_budget,
        )
        if summary_budget.fallback:
            req.trace.append("memory_summary_fallback")
        if (
            self.settings.mode == "live"
            and self.settings.enable_profiles
            and len(self._profiles) < 32
            and user not in self._profiles
            and not result.escalated
            and priority is None
        ):
            self._profiles[user] = asyncio.create_task(self._profile(user, conv))
        return dict(
            request_id=req.request_id,
            conv_id=conv,
            response=result.response,
            intent=result.intent.value,
            confidence=round(req.confidence, 4),
            urgency=req.urgency.name.lower() if req.urgency else "low",
            entities=req.entities,
            agent_type=result.agent_type.value,
            agents=result.agents,
            escalated=result.escalated,
            reason=result.reason,
            ticket_id=ticket_id,
            knowledge_used=bool(req.visible_sources),
            sources=[
                {k: d[k] for k in ("id", "title", "score", "chunk")} for d in req.visible_sources
            ],
            trace=req.trace,
            degraded=result.degraded or memory_degraded,
            mode=self.settings.mode,
        )


class Runtime:
    @classmethod
    @asynccontextmanager
    async def open(cls, settings, client=None, *, chroma_client=None):
        async with AsyncExitStack() as stack:
            runtime = cls()
            runtime.settings = settings
            demo = settings.mode == "demo"
            root = settings.data_dir / settings.mode
            if demo:
                client = None
            elif client is None:
                if settings.provider == "openai":
                    client = OpenAIResponsesClient(
                        api_key=settings.api_key, base_url=settings.base_url
                    )
                else:
                    client = AsyncAnthropic(
                        api_key=settings.api_key,
                        base_url=settings.base_url,
                        timeout=10,
                        max_retries=0,
                    )
                stack.push_async_callback(client.close)
            config = dict(api_key="", client=client, model=settings.model)
            runtime.skills = SkillManager(str(settings.skills_dir), settings.max_skill_chars)
            await asyncio.to_thread(runtime.skills.load)
            encoder = None
            reranker = None
            if settings.knowledge_catalog_dir is not None:
                from mcp.knowledge_catalog import ENCODER, RERANKER, CatalogEncoder, CatalogReranker

                encoder = await asyncio.to_thread(
                    CatalogEncoder,
                    settings.knowledge_catalog_dir / ENCODER,
                    device=settings.knowledge_encoder_device,
                )
                reranker = await asyncio.to_thread(
                    CatalogReranker,
                    settings.knowledge_catalog_dir / RERANKER,
                    device=settings.knowledge_reranker_device,
                )
            elif settings.knowledge_e5_dir is not None:
                from mcp.knowledge_e5 import E5Encoder

                encoder = await asyncio.to_thread(
                    E5Encoder, settings.knowledge_e5_dir, device=settings.knowledge_encoder_device
                )
            elif settings.knowledge_bge_dir is not None:
                from mcp.knowledge_encoder import BgeEncoder

                encoder = await asyncio.to_thread(BgeEncoder, settings.knowledge_bge_dir)
            if settings.knowledge_reranker_dir is not None:
                from mcp.knowledge_reranker import BgeReranker

                reranker = await asyncio.to_thread(
                    BgeReranker,
                    settings.knowledge_reranker_dir,
                    device=settings.knowledge_reranker_device,
                )
            if reranker is not None:
                reranker.fast_search = settings.knowledge_fast_search
            knowledge_class = KnowledgeBase
            if settings.knowledge_domain_quality and settings.knowledge_fusion == "catalog":
                from mcp.catalog_identifiers import CatalogIdentifiers

                knowledge_class = CatalogIdentifiers
            elif settings.knowledge_fusion == "passage":
                from functools import partial

                from mcp.passage_layout import open_passages

                knowledge_class = partial(
                    open_passages,
                    quality=settings.knowledge_domain_quality,
                    answer_ranking=settings.knowledge_answer_ranking,
                )
            runtime.kb = await asyncio.to_thread(
                knowledge_class,
                settings.chroma_host,
                settings.chroma_port,
                settings.chroma_path or root / "chroma",
                client=chroma_client,
                local=demo,
                fusion=settings.knowledge_fusion,
                encoder=encoder,
                reranker=reranker,
                fast_search=settings.knowledge_fast_search,
            )
            stack.callback(runtime.kb.close)
            memory = await asyncio.to_thread(
                MemoryManager,
                redis_url=settings.redis_url,
                redis_password=settings.redis_password,
                enable_profiles=settings.enable_profiles,
                memory_retrieval=settings.memory_retrieval,
                memory_summary=settings.memory_summary,
                memory_links=settings.memory_links
                and not demo
                and settings.evidence_policy == "verified",
                chroma=runtime.kb.client,
                local=demo,
                **config,
            )
            stack.push_async_callback(memory.close)
            runtime.memory = memory
            runtime.tickets = await asyncio.to_thread(TicketStore, root / "tickets.sqlite3")
            runtime.tools = MCPToolManager(**config)
            runtime.tools.register(
                knowledge_tool(runtime.kb, require_calibration=settings.retrieval_routing == "auto")
            )
            runtime.intent_support = None
            if settings.intent_support_path:
                runtime.intent_support = await asyncio.to_thread(
                    IntentSupport.load,
                    settings.intent_support_path,
                    contrast=settings.intent_contrast,
                )
            orch = AgentOrchestrator(
                **config,
                skill_manager=runtime.skills,
                intent_strategy=settings.intent_strategy,
                intent_support=runtime.intent_support,
                intent_service_review=settings.intent_service_review,
                intent_service_recovery=settings.intent_service_recovery,
                evidence_policy=settings.evidence_policy,
            )
            runtime.monitor = PerformanceMonitor(
                orch,
                runtime.tools,
                settings.monitor_interval,
                settings.webhook,
                settings.prom_port or None,
            )
            stack.push_async_callback(runtime.monitor.stop)
            runtime.chat = ChatService(
                settings,
                Pipeline.configured(orch, runtime.tools, settings),
                memory,
                runtime.tickets,
                runtime.monitor,
            )
            stack.push_async_callback(runtime.chat.close)
            runtime.eval_lock = asyncio.Lock()
            runtime.import_lock = asyncio.Lock()
            runtime.config = config
            await runtime.monitor.start()
            yield runtime

    def evaluator(self):
        # Evaluation uses separate agent stats and caches, with read-only access to the same knowledge.
        orch = AgentOrchestrator(
            **self.config,
            skill_manager=self.skills,
            intent_strategy=self.settings.intent_strategy,
            intent_support=self.intent_support,
            intent_service_review=self.settings.intent_service_review,
            intent_service_recovery=self.settings.intent_service_recovery,
            evidence_policy=self.settings.evidence_policy,
        )
        tools = MCPToolManager(**self.config)
        tools.register(
            knowledge_tool(self.kb, require_calibration=self.settings.retrieval_routing == "auto")
        )
        return EndToEndEvaluator(
            Pipeline.configured(orch, tools, self.settings),
            orch.recognizer,
            **self.config,
            baseline_path=self.settings.baseline,
        )

    async def ingest(self, documents):
        async with self.import_lock:
            try:
                added = await asyncio.to_thread(self.kb.add_documents, documents)
                return {
                    "added_chunks": added,
                    "total_chunks": await asyncio.to_thread(lambda: self.kb.doc_count),
                }
            finally:
                self.tools.invalidate()
