"""Inputs, weighted quality scores and evaluation results."""

import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class IntentTestCase:
    message: str
    expected_intent: str
    context: Optional[Dict[str, Any]] = None


@dataclass
class QualityScores:
    """LLM-as-Judge 评分结果。"""

    relevance: float  # 相关性：回答是否针对问题
    accuracy: float  # 准确性：信息是否正确
    completeness: float  # 完整性：是否完整解决问题
    helpfulness: float  # 有用性：用户是否能据此行动
    judge_failed: bool = False
    error: Optional[str] = None

    @property
    def overall(self) -> float:
        return statistics.mean([self.relevance, self.accuracy, self.completeness, self.helpfulness])


@dataclass
class EvalResult:
    test_id: str
    passed: bool
    scores: Dict[str, float]
    detail: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalReport:
    """评测报告。"""

    timestamp: str
    total: int
    passed: int
    pass_rate: float
    avg_scores: Dict[str, float]
    regressions: List[str]  # 相比基线退化的指标
    recommendations: List[str]
    results: List[EvalResult]
