"""Own the turn deadline, conversation lock, history and ticket side effects."""

import asyncio
import logging
import time

from echomind.agents.models import AgentType, OrchestratorResult, Request
from echomind.intent.models import IntentCategory, UrgencyLevel
from echomind.lexicon import knowledge_requirements
from echomind.memory import personal_recall, privacy
from echomind.memory.episode_subjects import linked_target, requested_path
from echomind.memory.summary_budget import SummaryBudget, is_preference_statement
from echomind.support.handoff import ticket_receipt

logger = logging.getLogger(__name__)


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
