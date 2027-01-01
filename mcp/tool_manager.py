"""In-process tool registry with validation, deadlines, circuit breaking and retrieval.

The historical class name is retained for import compatibility. This module has
no Model Context Protocol transport or remote tool discovery.
"""

import asyncio
import hashlib
import inspect
import json
import logging
import time
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Tuple
from weakref import WeakValueDictionary

from anthropic import AsyncAnthropic

from core.llm_utils import before_deadline, extract_text_content
from core.retrieval_routing import prefer_original
from mcp import answer_ranking, catalog_recall

logger = logging.getLogger(__name__)


# ── 数据结构 ──────────────────────────────────────────────────────────────────


class CircuitState(Enum):
    CLOSED = "closed"  # 正常
    OPEN = "open"  # 熔断，拒绝请求
    HALF_OPEN = "half_open"  # 探测恢复


@dataclass
class ToolResult:
    success: bool
    data: Any
    tool_name: str
    error: Optional[str] = None
    cached: bool = False
    latency_ms: float = 0.0
    reranked: bool = False  # 是否经过重排
    direct: bool = False
    budget_stage: Literal["rewrite", "rerank"] | None = None
    confirmed_gap: bool = False
    answer_ranking: Literal["local", "live", "fallback"] | None = None


@dataclass
class ToolStats:
    """工具运行时统计，供 Monitor 读取。"""

    total: int = 0
    success: int = 0
    failed: int = 0
    total_latency_ms: float = 0.0
    consecutive_fails: int = 0
    cache_hits: int = 0
    circuit_rejections: int = 0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total else 0.0


# ── 熔断器 ────────────────────────────────────────────────────────────────────


class CircuitBreaker:
    """
    三态熔断器：CLOSED → OPEN → HALF_OPEN → CLOSED

    连续失败 failure_threshold 次后打开；
    打开 recovery_s 秒后进入 HALF_OPEN 探测；
    探测成功则关闭，失败则重新打开。
    """

    def __init__(self, failure_threshold: int = 5, recovery_s: float = 60.0):
        self.threshold = failure_threshold
        self.recovery_s = recovery_s
        self.state = CircuitState.CLOSED
        self.fail_count = 0
        self.opened_at: Optional[float] = None
        self._probe_in_flight = False
        self.generation = 0

    def allow(self) -> bool:
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            if (
                self.opened_at is not None
                and time.perf_counter() - self.opened_at >= self.recovery_s
            ):
                if self._probe_in_flight:
                    return False
                self.state = CircuitState.HALF_OPEN
                self._probe_in_flight = True
                return True
            return False
        return False  # HALF_OPEN 只允许 allow() 切换时的一个探测请求

    def record_success(self) -> None:
        self.fail_count = 0
        self.state = CircuitState.CLOSED
        self.opened_at = None
        self._probe_in_flight = False

    def record_failure(self) -> None:
        self.fail_count += 1
        if self.fail_count >= self.threshold:
            self.generation += 1
            self.state = CircuitState.OPEN
            self.opened_at = time.perf_counter()
            self._probe_in_flight = False
            logger.warning(f"熔断器打开（连续失败 {self.fail_count} 次）")


# ── 工具定义 ──────────────────────────────────────────────────────────────────


class LocalRanker(Protocol):
    def ranking_enabled(self) -> bool: ...

    def rank_depth(self, top_k: int) -> int: ...

    async def candidate_handler(self, params, context) -> list[dict]: ...

    def rank_merged(self, query: str, hits: list[dict], k: int) -> list[dict]: ...


@dataclass
class Tool:
    name: str
    description: str
    handler: Callable  # async (params, context) -> Any
    schema: Dict[str, Any]  # JSON Schema
    cache_ttl: float = 0.0  # 0 = 不缓存
    timeout_s: float = 30.0
    supports_rerank: bool = False  # 是否支持结果重排
    fallback: Optional[Callable] = None  # sync/async (params, context, error) -> Any

    accept_result: Callable[[str, dict], bool] | None = None
    routing_ready: Callable[[], bool] | None = None
    # Role grants come from the application, never from generated arguments.
    # None means public. An empty set blocks all callers.
    allowed_roles: frozenset[str] | None = None
    # Only a complete calibrated corpus may rule out every possible rewrite.
    confirmed_gap: Callable[[str], bool] | None = None
    local_ranker: LocalRanker | None = None

    # 运行时状态（不参与构造）
    stats: ToolStats = field(default_factory=ToolStats, init=False)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker, init=False)


# ── MCP 工具管理器 ────────────────────────────────────────────────────────────


class MCPToolManager:
    """
    本地工具调度。

    核心优化链路（针对检索类工具）：
      用户查询 → 查询改写（多角度子查询）→ 并行召回 → 结果重排 → 返回 Top-K
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        *,
        client=None,
    ):
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = client or (
            AsyncAnthropic(**kwargs, timeout=10, max_retries=0) if api_key else None
        )
        self._generation = 0
        self._model = model
        self._tools: Dict[str, Tool] = {}
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._cache: Dict[str, tuple] = {}  # key → (result, expire_at, reranked)

    # ── 注册 / 注销 ───────────────────────────────────────────────────────────

    def register(self, tool: Tool) -> None:
        if tool.allowed_roles is not None and (
            not isinstance(tool.allowed_roles, frozenset)
            or any(
                type(r) is not str or not r.strip() or r != r.strip() for r in tool.allowed_roles
            )
        ):
            raise ValueError("Invalid tool roles")
        self.invalidate()
        self._tools[tool.name] = tool
        logger.info(f"注册工具: {tool.name}")

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)
        self.invalidate()

    def invalidate(self):
        self._generation += 1
        self._cache.clear()

    @staticmethod
    async def _invoke(handler, *args):
        if inspect.iscoroutinefunction(handler):
            return await handler(*args)
        result = await asyncio.to_thread(handler, *args)
        return await result if inspect.isawaitable(result) else result

    # ── 核心调用 ──────────────────────────────────────────────────────────────

    async def call(
        self,
        name: str,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
        *,
        caller_role: str | None = None,
        use_cache: bool = True,
        candidate_pool: bool = False,
        rerank_top_k: int = 0,  # >0 时对结果重排，取 Top-K
    ) -> ToolResult:
        """Only context-free cacheable calls share work within a generation."""
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(success=False, data=None, tool_name=name, error=f"工具不存在: {name}")

        if candidate_pool and (
            tool.allowed_roles is not None or tool.local_ranker is None or rerank_top_k
        ):
            return ToolResult(False, None, name, error="工具不支持候选集")
        if tool.allowed_roles is not None:
            if type(caller_role) is not str or caller_role not in tool.allowed_roles:
                return ToolResult(False, None, name, error="工具未授权")
            # Never share protected results or send them for a model rerank.
            use_cache = False
            rerank_top_k = 0
        try:
            self._validate_params(tool, params)
        except ValueError as exc:
            return ToolResult(False, None, name, error=str(exc))
        # Never reuse context-dependent results across callers.
        cacheable = use_cache and tool.cache_ttl > 0 and context is None
        version = self._generation
        k = rerank_top_k if rerank_top_k > 0 and tool.supports_rerank else 0
        # The wider first-stage list must never satisfy a normal top-k request.
        handler = tool.local_ranker.candidate_handler if candidate_pool else tool.handler
        cache_k = -1 if candidate_pool else k
        if not cacheable:
            return await self._execute(tool, params, context, k, handler)
        # A waiting caller can be cancelled without cancelling the running lookup.
        key = f"{version}:{self._cache_key(name, params, cache_k)}"
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            if (cached := self._get_cache(name, params, cache_k)) is not None:
                tool.stats.cache_hits += 1
                return ToolResult(True, deepcopy(cached[0]), name, cached=True, reranked=cached[1])
            result = await self._execute(tool, params, context, k, handler)
            if result.success and not result.error and version == self._generation:
                self._set_cache(
                    name, params, deepcopy(result.data), tool.cache_ttl, cache_k, result.reranked
                )
            return result

    async def _execute(self, tool: Tool, params, context, k: int, handler) -> ToolResult:
        name = tool.name
        if not tool.breaker.allow():
            tool.stats.circuit_rejections += 1
            return await self._fallback_result(tool, params, context, "工具熔断中")
        generation = tool.breaker.generation
        t0 = time.perf_counter()
        try:
            data = await asyncio.wait_for(self._invoke(handler, params, context), tool.timeout_s)
        except asyncio.CancelledError:
            if (
                tool.breaker.state == CircuitState.HALF_OPEN
                and generation == tool.breaker.generation
            ):
                tool.breaker.record_failure()
            raise
        except Exception as exc:
            tool.stats.total += 1
            tool.stats.failed += 1
            tool.stats.total_latency_ms += (time.perf_counter() - t0) * 1000
            if generation == tool.breaker.generation:
                tool.stats.consecutive_fails += 1
                tool.breaker.record_failure()
            logger.warning("工具 %s 失败 %s", name, type(exc).__name__)
            error = "执行超时" if isinstance(exc, TimeoutError) else "执行失败"
            return await self._fallback_result(tool, params, context, error)
        latency = (time.perf_counter() - t0) * 1000
        tool.stats.total += 1
        tool.stats.success += 1
        tool.stats.total_latency_ms += latency
        if generation == tool.breaker.generation:
            tool.stats.consecutive_fails = 0
            tool.breaker.record_success()
        reranked = False
        if k and isinstance(data, list):
            data, reranked = await self._rerank(params.get("query", ""), data, k)
        return ToolResult(True, data, name, latency_ms=latency, reranked=reranked)

    async def _fallback_result(
        self,
        tool: Tool,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]],
        error: str,
    ) -> ToolResult:
        """工具不可用时返回降级结果，而不是把空错误直接暴露给调用方。"""
        if tool.fallback is None:
            return ToolResult(success=False, data=None, tool_name=tool.name, error=error)
        try:
            data = await asyncio.wait_for(
                self._invoke(tool.fallback, params, context, error), tool.timeout_s
            )
            return ToolResult(
                success=True,
                data=data,
                tool_name=tool.name,
                error=error,
            )
        except Exception as ex:
            logger.error(f"工具降级失败: {tool.name} — {type(ex).__name__}")
            return ToolResult(success=False, data=None, tool_name=tool.name, error="降级失败")

    # ── 查询改写（解决召回不全）────────────────────────────────────────────────

    async def rewrite_query(self, query: str, n: int = 3) -> List[str]:
        """
        用 LLM 将原始查询改写为 n 个不同角度的子查询。

        目的：单一查询往往只能召回某一角度的文档，
        多角度子查询并行检索后合并，保留原始查询。

        示例：
          原始: "退款流程"
          改写: ["如何申请退款", "退款需要多少天", "退款政策是什么"]
        """
        if self._client is None:
            return [query]
        prompt = f"""将以下用户查询改写为 {n} 个不同角度的搜索子查询，用于检索知识库。
要求：每个子查询角度不同，覆盖原始问题的不同方面。
原始查询: "{query}"
返回 JSON 数组，例如: ["子查询1", "子查询2", "子查询3"]"""
        prompt = self._clean_text(prompt)
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=256,
                temperature=0.3,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("["), raw.rfind("]") + 1
            queries = json.loads(raw[s:e])
            if not isinstance(queries, list):
                raise ValueError("查询改写结果必须是数组")
            queries = [
                self._clean_text(q).strip()
                for q in queries
                if isinstance(q, str) and q.strip() and len(q) <= 500
            ]
            # 原始查询也保留，去重
            return list(dict.fromkeys([self._clean_text(query).strip()] + queries))[
                : max(1, min(n + 1, 10))
            ]
        except Exception as ex:
            logger.warning(f"查询改写失败，使用原始查询: {type(ex).__name__}")
            return [query]

    def routing_ready(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool is not None and (tool.routing_ready is None or tool.routing_ready())

    async def search_with_rewrite(
        self,
        tool_name: str,
        query: str,
        top_k: int = 5,
        context: Optional[Dict[str, Any]] = None,
        *,
        probe_original: bool = False,
        optional_until: float | None = None,
        allow_generation: bool = True,
    ) -> ToolResult:
        """Optionally try the original query, otherwise rewrite, merge and rank."""
        # A search request has no role grant. Check before calling the rewriter.
        tool = self._tools.get(tool_name)
        if tool is not None and tool.allowed_roles is not None:
            return ToolResult(False, None, tool_name, error="工具未授权")
        recall_k = max(top_k, 5)
        ranker = tool.local_ranker if tool is not None else None
        if ranker is not None and not ranker.ranking_enabled():
            ranker = None
        answer_until = optional_until
        if ranker is not None or not self.routing_ready(tool_name):
            probe_original, optional_until = False, None

        async def recall(text):
            if ranker is not None:
                return await self.call(
                    tool_name, {"query": text, "top_k": top_k}, context, candidate_pool=True
                )
            return await self.call(
                tool_name, {"query": text, "top_k": recall_k}, context, use_cache=True
            )

        # A timeout or a weak hit always goes through the full path. An ordinary
        # miss does too, unless every document would fail the original policy filter.
        initial = []
        original = self._clean_text(query).strip()
        answer_mode = "off"
        if tool_name == "knowledge_search" and hasattr(type(ranker), "answer_mode"):
            answer_mode = ranker.answer_mode(original)
        if (
            allow_generation
            and probe_original
            and tool_name == "knowledge_search"
            and self._client is not None
        ):
            version = self._generation
            initial = await asyncio.gather(recall(original), return_exceptions=True)
            if version != self._generation:
                # Ingestion invalidated the original while it was in flight.
                initial = []
            candidates = self._merge_hits(tool_name, query, initial)
            if not self.routing_ready(tool_name):
                optional_until = None
            elif (
                initial
                and candidates == []
                and initial[0].data == []
                and tool.confirmed_gap is not None
                and tool.confirmed_gap(query)
            ):
                return ToolResult(True, [], tool_name, confirmed_gap=True)
            elif candidates and prefer_original(query, candidates):
                return ToolResult(True, candidates[:top_k], tool_name, direct=True)

        # Share an absolute deadline between both optional calls. Actual knowledge
        # lookup still uses its tool timeout and the enclosing chat deadline.
        if self._client is None:
            optional_until = None
        variants = None
        if answer_mode in {"local", "live"}:
            # Both E5 instructions use the original question. Don't mix rewrite
            # scores or spend an additional provider request on paraphrases.
            sub_queries = [original]
        elif (
            allow_generation
            and self._client is not None
            and tool_name == "knowledge_search"
            and getattr(ranker, "catalog_probe", False) is True
            and catalog_recall.product_probe(original)
        ):
            # Resolve literal SKUs locally first. Unsupported tools never reach here.
            version = self._generation
            initial = await asyncio.gather(recall(original), return_exceptions=True)
            if version != self._generation:
                initial = []
            if self._merge_hits(tool_name, query, initial) == []:
                variants = await catalog_recall.aliases(self._client, self._model, original)
            sub_queries = [original, *(variants or [])]
        else:
            sub_queries = (
                await before_deadline(optional_until, self.rewrite_query, query, n=3)
                if allow_generation
                else [original]
            )
        budget_stage = None
        if sub_queries is None:
            sub_queries, budget_stage = [query], "rewrite"
        if initial:
            sub_queries = [s for s in sub_queries if s not in (original, query)]
        logger.debug("召回分支数 %d", len(sub_queries))
        results = await asyncio.gather(*(recall(q) for q in sub_queries), return_exceptions=True)
        recalls = [*initial, *results]
        candidates = self._merge_hits(tool_name, query, recalls)
        if candidates is None:
            return ToolResult(
                False, [], tool_name, error="知识检索不可用", budget_stage=budget_stage
            )
        if variants is not None:
            candidates = [h for h in candidates if catalog_recall.alias_match(h, variants)]
        if ranker is not None and len(candidates) >= 2:
            # Score once against the user's original intent, after filtering every
            # branch. Reserve original hits so rewrite scores cannot crowd them out.
            original_hits = self._merge_hits(tool_name, query, recalls[:1]) or []
            reserved = original_hits[:top_k]
            keys = {self._hit_key(hit) for hit in reserved}
            pool = reserved + [hit for hit in candidates if self._hit_key(hit) not in keys]
            try:
                ranked = await asyncio.wait_for(
                    asyncio.to_thread(
                        ranker.rank_merged,
                        " ".join([query, *variants])
                        if variants
                        else (original if answer_mode != "off" else query),
                        pool[: ranker.rank_depth(top_k)],
                        top_k,
                    ),
                    timeout=tool.timeout_s,
                )
            except Exception as exc:
                logger.warning("知识重排回退 %s", type(exc).__name__)
                return ToolResult(True, pool[:top_k], tool_name)
            result = ToolResult(True, ranked, tool_name, reranked=True)
            if answer_mode in {"local", "live"}:
                result.answer_ranking = "local"
            if answer_mode == "live" and allow_generation and self._client is not None:
                slate = answer_ranking.shortlist(ranked, pool)
                order = await answer_ranking.vote(
                    self._client, self._model, original, slate, top_k, until=answer_until
                )
                if order is not None:
                    positions = answer_ranking.result_order(order, top_k)
                    result.data = [slate[i - 1] for i in positions]
                    result.answer_ranking = "live"
                else:
                    result.answer_ranking = "fallback"
            return result
        if ranker is None and budget_stage is None and allow_generation:
            deadline = optional_until if len(candidates) > top_k else None
            ranking = await before_deadline(deadline, self._rerank, query, candidates, top_k)
            if ranking is not None:
                ranked, reordered = ranking
                if reordered or deadline is None:
                    return ToolResult(True, ranked, tool_name, reranked=reordered)
            else:
                budget_stage = "rerank"
            # Scores across different queries are not comparable. If the ranker
            # is unavailable, protect original hits from high-scoring rewrites.
            # rewrite_query always puts the original first, as does the probe.
            original_hits = self._merge_hits(tool_name, query, recalls[:1]) or []
            seen = {self._hit_key(item) for item in original_hits}
            candidates = original_hits + [
                item for item in candidates if self._hit_key(item) not in seen
            ]
        return ToolResult(True, candidates[:top_k], tool_name, budget_stage=budget_stage)

    @staticmethod
    def _hit_key(item):
        return item.get("id") or (item.get("title"), item["content"])

    def _merge_hits(self, tool_name, query, results):
        """Filter identically on both paths. None signals failure, [] a genuine miss."""
        merged = {}
        tool = self._tools.get(tool_name)
        available = False
        for r in results:
            if (
                not isinstance(r, ToolResult)
                or not r.success
                or r.error
                or not isinstance(r.data, list)
            ):
                continue
            available = True
            for item in r.data:
                if not isinstance(item, dict) or item.get("fallback") or not item.get("content"):
                    continue
                if tool and tool.accept_result and not tool.accept_result(query, item):
                    continue
                key = self._hit_key(item)
                if key not in merged or item.get("score", 0) > merged[key].get("score", 0):
                    merged[key] = item
        if not available:
            return None
        return sorted(merged.values(), key=lambda x: -x.get("score", 0))

    # ── 结果重排（解决召回不好）──────────────────────────────────────────────

    async def _rerank(self, query: str, items: List[Any], top_k: int) -> tuple[List[Any], bool]:
        """
        用 LLM 对召回结果重新打分排序。

        解决问题：向量检索的相似度分数不等于"对用户有用"，
        模型返回候选索引。无效索引会被跳过，遗漏项保留原有顺序。
        """
        if self._client is None or len(items) <= top_k:
            return items[:top_k], False

        # 将结果序列化为文本供 LLM 评分
        items_text = "\n".join(
            f"{i}. {json.dumps(item, ensure_ascii=False)[:200]}" for i, item in enumerate(items)
        )
        prompt = f"""根据用户查询，对以下检索结果按相关性打分（0-10），返回 JSON 数组。
用户查询: "{query}"
检索结果:
{items_text}

返回格式（按相关性降序排列的索引列表）: [最相关的索引, ..., 最不相关的索引]
只返回 JSON 数组，不要其他文字。"""
        prompt = self._clean_text(prompt)

        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=256,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("["), raw.rfind("]") + 1
            order: List[int] = json.loads(raw[s:e])
            if not isinstance(order, list):
                raise ValueError("invalid rank format")
            reranked = []
            seen = set()
            for i in order:
                if type(i) is int and 0 <= i < len(items) and i not in seen:
                    reranked.append(items[i])
                    seen.add(i)
            reranked.extend(item for i, item in enumerate(items) if i not in seen)
            return reranked[:top_k], bool(seen)
        except Exception as ex:
            logger.warning(f"重排失败，返回原始顺序: {type(ex).__name__}")
            return items[:top_k], False

    # ── 缓存 ──────────────────────────────────────────────────────────────────

    def _cache_key(self, name: str, params: Dict, rerank_top_k: int = 0) -> str:
        payload = {"params": params, "rerank_top_k": rerank_top_k}
        try:
            encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode(
                "utf-8"
            )
        except (TypeError, ValueError):
            encoded = repr(payload).encode("utf-8", errors="replace")
        return f"{name}:{hashlib.sha256(encoded).hexdigest()}"

    def _get_cache(
        self, name: str, params: Dict, rerank_top_k: int = 0
    ) -> Optional[Tuple[Any, bool]]:
        key = self._cache_key(name, params, rerank_top_k)
        if key in self._cache:
            data, expire_at, reranked = self._cache[key]
            if time.perf_counter() < expire_at:
                return data, reranked
            del self._cache[key]
        return None

    def _set_cache(
        self,
        name: str,
        params: Dict,
        data: Any,
        ttl: float,
        rerank_top_k: int = 0,
        reranked: bool = False,
    ) -> None:
        if len(self._cache) >= 5000:
            # 清掉最旧的 1/4
            for k in list(self._cache)[:1250]:
                del self._cache[k]
        self._cache[self._cache_key(name, params, rerank_top_k)] = (
            data,
            time.perf_counter() + ttl,
            reranked,
        )

    # ── 参数校验 ──────────────────────────────────────────────────────────────

    _TYPE_MAP = {
        "string": str,
        "number": (int, float),
        "integer": int,
        "boolean": bool,
        "array": list,
        "object": dict,
    }

    def _validate_params(self, tool: Tool, params: Dict[str, Any]) -> None:
        """根据工具的 JSON Schema 校验参数，不合法时抛出 ValueError。"""
        schema = tool.schema
        required = schema.get("required", [])
        properties = schema.get("properties", {})

        if not isinstance(params, dict):
            raise ValueError("参数必须是对象")
        if schema.get("additionalProperties") is False and params.keys() - properties.keys():
            raise ValueError("未知参数")
        for required_field in required:
            if required_field not in params:
                raise ValueError(f"工具 {tool.name} 缺少必需参数: {required_field}")

        for key, value in params.items():
            if key in properties:
                rule = properties[key]
                if isinstance(value, str) and (
                    not value.strip()
                    or len(value) < rule.get("minLength", 0)
                    or len(value) > rule.get("maxLength", len(value))
                ):
                    raise ValueError("无效字符串")
                if isinstance(value, (int, float)) and not rule.get(
                    "minimum", value
                ) <= value <= rule.get("maximum", value):
                    raise ValueError("数值超出边界")
                expected_type = rule.get("type")
                if expected_type and expected_type in self._TYPE_MAP:
                    expected = self._TYPE_MAP[expected_type]
                    invalid_bool_for_number = expected_type in {"number", "integer"} and isinstance(
                        value, bool
                    )
                    if invalid_bool_for_number or not isinstance(value, expected):
                        raise ValueError(
                            f"工具 {tool.name} 参数 {key} 类型错误: 期望 {expected_type}，实际 {type(value).__name__}"
                        )

    @staticmethod
    def _clean_text(value: Any) -> str:
        """移除 Unicode 代理字符，避免 LLM 请求编码失败。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    # ── 统计 ──────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        return {
            name: {
                "total": t.stats.total,
                "success_rate": round(t.stats.success_rate, 3),
                "avg_latency_ms": round(t.stats.avg_latency_ms, 1),
                "consecutive_fails": t.stats.consecutive_fails,
                "cache_hits": t.stats.cache_hits,
                "circuit_rejections": t.stats.circuit_rejections,
                "circuit_state": t.breaker.state.value,
            }
            for name, t in self._tools.items()
        }
