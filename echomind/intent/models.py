"""Intent and urgency labels returned by every classification strategy."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List


class IntentCategory(Enum):
    QUERY = "query"  # 查询信息
    COMPLAINT = "complaint"  # 投诉不满
    REQUEST = "request"  # 请求操作
    GREETING = "greeting"  # 问候
    ESCALATION = "escalation"  # 要求升级/转人工
    TECHNICAL = "technical"  # 技术问题
    BILLING = "billing"  # 账单/退款
    ACCOUNT = "account"  # 账户管理
    FEEDBACK = "feedback"  # 正面反馈
    OTHER = "other"


class UrgencyLevel(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class IntentResult:
    intent: IntentCategory
    confidence: float
    urgency: UrgencyLevel
    entities: Dict[str, List[str]]  # 从消息中提取的实体
    reasoning: str
    latency_ms: float
    provider_failed: bool = False
    budget_expired: bool = False
