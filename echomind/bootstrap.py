"""Application composition root and reverse-order shutdown."""

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager

from echomind.agents.orchestrator import AgentOrchestrator
from echomind.agents.skills import SkillManager
from echomind.application.chat import ChatService
from echomind.application.pipeline import Pipeline
from echomind.evaluation.evaluator import EndToEndEvaluator
from echomind.intent.support import IntentSupport
from echomind.memory.manager import MemoryManager
from echomind.observability.performance import PerformanceMonitor
from echomind.providers.factory import open_provider
from echomind.retrieval.factory import open_knowledge
from echomind.support.tickets import TicketStore
from echomind.tools.knowledge import knowledge_tool
from echomind.tools.manager import ToolManager


class Runtime:
    @classmethod
    @asynccontextmanager
    async def open(cls, settings, client=None, *, chroma_client=None):
        async with AsyncExitStack() as stack:
            runtime = cls()
            runtime.settings = settings
            demo = settings.mode == "demo"
            root = settings.data_dir / settings.mode
            client = open_provider(settings, client, stack)
            config = dict(api_key="", client=client, model=settings.model)
            runtime.skills = SkillManager(str(settings.skills_dir), settings.max_skill_chars)
            await asyncio.to_thread(runtime.skills.load)
            runtime.kb = await open_knowledge(settings, root, chroma_client=chroma_client)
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
            runtime.config = config
            runtime.tools = runtime.new_tools()
            runtime.intent_support = None
            if settings.intent_support_path:
                runtime.intent_support = await asyncio.to_thread(
                    IntentSupport.load,
                    settings.intent_support_path,
                    contrast=settings.intent_contrast,
                )
            orch = runtime.new_orchestrator()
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
            await runtime.monitor.start()
            yield runtime

    def new_tools(self):
        tools = ToolManager(**self.config)
        tools.register(
            knowledge_tool(self.kb, require_calibration=self.settings.retrieval_routing == "auto")
        )
        return tools

    def new_orchestrator(self):
        return AgentOrchestrator(
            **self.config,
            skill_manager=self.skills,
            intent_strategy=self.settings.intent_strategy,
            intent_support=self.intent_support,
            intent_service_review=self.settings.intent_service_review,
            intent_service_recovery=self.settings.intent_service_recovery,
            evidence_policy=self.settings.evidence_policy,
        )

    def evaluator(self):
        """Use fresh statistics and caches. Share read access to the knowledge store."""
        orch = self.new_orchestrator()
        tools = self.new_tools()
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
