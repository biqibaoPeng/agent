"""Tool definition, typed results, health counters and circuit transitions."""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Literal, Optional, Protocol

logger = logging.getLogger(__name__)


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
