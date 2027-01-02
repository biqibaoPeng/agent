"""In-process tool lifecycle, permission checks, caching and error handling."""

import asyncio
import hashlib
import inspect
import json
import logging
import time
from copy import deepcopy
from typing import Any, Dict, Optional, Tuple
from weakref import WeakValueDictionary

from anthropic import AsyncAnthropic

from echomind.tools.contracts import CircuitState, Tool, ToolResult

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Validate and run tools with per-key locks, timeouts, circuit breaking and caching."""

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
