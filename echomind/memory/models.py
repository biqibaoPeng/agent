"""Conversation messages, working snapshots and prompt-safe rendering."""

import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List
from uuid import uuid4


class MsgRole(Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class Message:
    role: MsgRole
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Stable across storage retries. Independent HTTP requests get new IDs.
    message_id: str = field(default_factory=lambda: uuid4().hex, repr=False)


@dataclass
class MemoryContext:
    """传给 Agent 的完整上下文。"""

    recent_messages: List[Message]  # 工作记忆：最近对话
    relevant_history: List[str]  # 情景记忆：语义相关的历史片段
    user_profile: Dict[str, Any]  # 用户画像：偏好、常用实体
    summary: str  # 当前会话摘要（压缩后）
    degraded: bool = False
    history_unavailable: bool = False

    @staticmethod
    def _clean(text: str) -> str:
        """移除 Unicode 代理字符，防止编码错误。"""
        return text.encode("utf-8", errors="ignore").decode("utf-8")

    def to_prompt_text(self) -> str:
        """将记忆上下文格式化为 LLM 可用的文本。"""
        parts = []
        if self.summary:
            parts.append(f"[会话摘要]\n{self._clean(self.summary)}")
        if self.relevant_history:
            parts.append(
                "[相关历史]\n" + "\n".join(f"- {self._clean(h)}" for h in self.relevant_history[:3])
            )
        if self.user_profile:
            parts.append(f"[用户画像]\n{json.dumps(self.user_profile, ensure_ascii=True)}")
        if self.recent_messages:
            parts.append("[最近对话]")
            for m in self.recent_messages:
                parts.append(f"{m.role.value}: {self._clean(m.content)}")
        return "\n\n".join(parts)[-10000:]


@dataclass
class WorkingState:
    expires: float = 0
    messages: list[Message] = field(default_factory=list)
    summary: str = ""
    pending: list[Message] = field(default_factory=list)
