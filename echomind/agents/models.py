"""Turn input, agent responses, routing scores and the orchestration result."""

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from echomind.intent.models import IntentCategory, UrgencyLevel
from echomind.support.shipping import ShippingGuide


class AgentType(Enum):
    GENERAL = "general"  # 通用客服
    TECHNICAL = "technical"  # 技术支持
    BILLING = "billing"  # 账单/退款
    ESCALATION = "escalation"  # 后端登记工单


@dataclass
class AgentStats:
    """Agent 运行时统计，供 Monitor 和路由决策使用。"""

    total: int = 0
    success: int = 0
    total_ms: float = 0.0
    monitor_penalty: float = 0.0

    @property
    def success_rate(self) -> float:
        return self.success / self.total if self.total else 1.0

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.total if self.total else 0.0

    def routing_score(self) -> float:
        """路由评分：成功率高、延迟低的 Agent 得分高。"""
        latency_score = 1.0 / (1.0 + self.avg_ms / 1000)
        base_score = self.success_rate * 0.7 + latency_score * 0.3
        return base_score * max(0.0, 1.0 - self.monitor_penalty)


@dataclass
class AgentResponse:
    agent_type: AgentType
    content: str
    success: bool
    confidence: float = 1.0
    latency_ms: float = 0.0
    escalate: bool = False  # 是否需要升级


@dataclass
class Request:
    message: str
    user_id: str
    conv_id: str
    context: str = ""  # 来自 MemoryManager 的格式化上下文
    history: Optional[List[Dict[str, str]]] = None  # 对话历史，传给意图识别
    intent: Optional[IntentCategory] = None
    urgency: Optional[UrgencyLevel] = None
    confidence: float = 0.0
    entities: Dict[str, List[str]] = field(default_factory=dict)
    provider_failed: bool = False
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    knowledge: List[Dict[str, Any]] = field(default_factory=list)
    ticket_lookup: Any = None
    trace: list[str] = field(default_factory=list)
    shipping: ShippingGuide | None = None
    # A server-bound action may supply a verified receipt. Never populated from chat JSON.
    shipping_action: Callable[[], Awaitable[str]] | None = None
    shipping_degraded: bool = False
    verify_evidence: bool = False
    citations: list[dict] = field(default_factory=list)
    memory_degraded: bool = False
    # Event-loop time. Set by ChatService only, never accepted from JSON.
    optional_retrieval_until: float | None = None
    recall_until: float | None = None
    recall_records: list[str] | None = None
    has_prior_context: bool = False
    uncovered_policy: bool = False
    recall_target: tuple[int, str] | None = field(default=None, repr=False)
    missing_recall_path: bool = False
    recall_unavailable: bool = False

    @property
    def visible_sources(self) -> list[dict]:
        return self.citations if self.verify_evidence else self.knowledge


@dataclass
class OrchestratorResult:
    request_id: str
    response: str
    agent_type: AgentType
    intent: Optional[IntentCategory]
    escalated: bool = False
    degraded: bool = False
    reason: str = ""
    agents: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
