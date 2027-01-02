"""Ask a blinded judge for scores without exposing gold answers."""

import json
import logging
from typing import Any, Optional

from echomind.evaluation.models import QualityScores
from echomind.providers.client import ModelClient, extract_text_content

logger = logging.getLogger(__name__)


class LLMJudge:
    """Model-based grading is noisy. Validate with human annotations before relying on it."""

    JUDGE_PROMPT = """你是一个客服质量评估专家。请对以下客服响应进行评分。

用户问题: {question}
Agent 响应: {response}
{context_section}

请从以下四个维度评分（0.0-1.0），返回 JSON：
- relevance: 响应是否直接针对用户问题（0=完全无关，1=完全相关）
- accuracy: 信息是否准确无误（0=明显错误，1=完全正确）
- completeness: 是否完整解决了用户需求（0=完全没解决，1=完全解决）
- helpfulness: 用户能否据此采取行动（0=毫无帮助，1=非常有帮助）

只返回 JSON，例如: {{"relevance": 0.9, "accuracy": 0.8, "completeness": 0.7, "helpfulness": 0.85}}"""

    def __init__(self, client: ModelClient, model: str):
        self._client = client
        self._model = model

    async def judge(
        self,
        question: str,
        response: str,
        context: Optional[str] = None,
    ) -> QualityScores:
        ctx_section = f"背景信息: {context}" if context else ""
        prompt = self.JUDGE_PROMPT.format(
            question=question,
            response=response,
            context_section=ctx_section,
        )
        prompt = self._clean_text(prompt)
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=256,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = extract_text_content(resp.content)
            s, e = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[s:e])
            fields = ("relevance", "accuracy", "completeness", "helpfulness")
            if any(type(data[k]) not in (float, int) or not 0 <= data[k] <= 1 for k in fields):
                raise ValueError("invalid judge score")
            return QualityScores(**{k: data[k] for k in fields})
        except Exception as ex:
            logger.warning("LLM Judge 失败 %s", type(ex).__name__)
            return QualityScores(
                0,
                0,
                0,
                0,
                judge_failed=True,
                error=type(ex).__name__,
            )

    @staticmethod
    def _clean_text(value: Any) -> str:
        """移除 Unicode 代理字符，避免 LLM 请求编码失败。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")
