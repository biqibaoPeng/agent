"""Conversation storage. Redis holds newest-first lists, prompts read oldest first."""

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List

import redis.asyncio as redis
from redis.exceptions import RedisError

from core.llm_utils import extract_text_content
from mcp.knowledge_base import collection, connect_chroma

logger = logging.getLogger(__name__)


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


@dataclass
class MemoryContext:
    """传给 Agent 的完整上下文。"""

    recent_messages: List[Message]  # 工作记忆：最近对话
    relevant_history: List[str]  # 情景记忆：语义相关的历史片段
    user_profile: Dict[str, Any]  # 用户画像：偏好、常用实体
    summary: str  # 当前会话摘要（压缩后）
    degraded: bool = False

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


class MemoryManager:
    WORKING_MAX = 20
    COMPRESS_AT = 16
    KEEP = 6
    TTL = 86400
    LOCAL_LIMIT = 512

    def __init__(
        self,
        redis_url=None,
        chroma_host="",
        chroma_port=8000,
        chroma_path="./data/chroma",
        api_key="",
        base_url=None,
        model="",
        *,
        client=None,
        chroma=None,
        local=False,
        redis_password=None,
        enable_profiles=False,
    ):
        self._model = model
        if not client and api_key:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(api_key=api_key, base_url=base_url, timeout=10, max_retries=0)
        self._client = client
        self._redis = (
            redis.from_url(
                redis_url,
                decode_responses=True,
                password=redis_password or None,
                socket_connect_timeout=1,
                socket_timeout=2,
            )
            if redis_url
            else None
        )
        self.enable_profiles = enable_profiles
        self._local_working: OrderedDict[str, WorkingState] = OrderedDict()
        self._chroma = chroma or connect_chroma(chroma_host, chroma_port, chroma_path)
        self._episodic = collection(self._chroma, "episodic", local)
        self._profile = collection(self._chroma, "user_profile", local)
        self.prefix = "demo:" if local else "live:"
        self.degraded = False

    async def close(self):
        if self._redis is not None:
            await self._redis.aclose()

    async def ping(self):
        if self._redis is not None:
            await self._redis.ping()
        await asyncio.to_thread(self._chroma.heartbeat)

    def _wm_key(self, user, conv):
        return self.prefix + "wm:" + hashlib.sha256(json.dumps([user, conv]).encode()).hexdigest()

    @staticmethod
    def _encode(msg):
        return json.dumps(
            dict(
                role=msg.role.value,
                content=msg.content,
                ts=msg.timestamp.isoformat(),
                metadata=msg.metadata,
            )
        )

    @staticmethod
    def _decode(raws):
        messages = []
        for raw in reversed(raws):
            try:
                d = json.loads(raw)
                if not isinstance(d["content"], str):
                    raise ValueError()
                messages.append(
                    Message(
                        MsgRole(d["role"]),
                        d["content"],
                        datetime.fromisoformat(d["ts"]),
                        d.get("metadata", {}),
                    )
                )
            except (ValueError, KeyError, TypeError):
                logger.warning("跳过无法解析的消息")
        return messages

    def _local(self, key):
        now = time.monotonic()
        while self._local_working and next(iter(self._local_working.values())).expires <= now:
            self._local_working.popitem(last=False)
        return self._local_working.get(key, WorkingState())

    def _remember(self, key, messages, summary, pending):
        self._local_working[key] = WorkingState(
            time.monotonic() + self.TTL,
            messages[-self.WORKING_MAX :],
            summary,
            pending[-self.WORKING_MAX :],
        )
        self._local_working.move_to_end(key)
        if len(self._local_working) > self.LOCAL_LIMIT:
            self._local_working.popitem(last=False)

    async def _snapshot(self, key):
        cached = self._local(key)
        if self._redis is None:
            return list(cached.messages), cached.summary, False
        try:
            async with self._redis.pipeline() as pipe:
                pipe.lrange(key, 0, self.WORKING_MAX - 1)
                pipe.get(key + ":summary")
                rows, stored = await pipe.execute()
            messages = self._decode(rows)
            # A timeout after EXEC can mean that a pending turn is already stored.
            # Merge only unacknowledged messages, even after a cold process start.
            known = {self._encode(m) for m in messages}
            messages.extend(m for m in cached.pending if self._encode(m) not in known)
            self.degraded = False
            return messages, stored or "", False
        except (RedisError, OSError):
            self.degraded = True
            return list(cached.messages), cached.summary, True

    async def _get_working_memory(self, user_id, conv_id):
        return (await self._snapshot(self._wm_key(user_id, conv_id)))[0]

    async def add_message(self, user_id, conv_id, role, content, metadata=None):
        await self._append(
            user_id,
            conv_id,
            [
                Message(
                    role,
                    self._safe_text(content),
                    metadata=self._safe_metadata_value(metadata or {}),
                )
            ],
        )

    async def add_turn(self, user_id, conv_id, question, answer, *, context=None, compact=True):
        return await self._append(
            user_id,
            conv_id,
            [Message(MsgRole.USER, question), Message(MsgRole.ASSISTANT, answer)],
            context=context,
            allow_compaction=compact,
        )

    async def _append(self, user_id, conv_id, incoming, *, context=None, allow_compaction=True):
        # ChatService holds the same conversation lock from read through write.
        key = self._wm_key(user_id, conv_id)
        if context is None:
            messages, summary, offline = await self._snapshot(key)
        else:
            messages = list(context.recent_messages)
            summary, offline = context.summary, context.degraded
        pending = self._local(key).pending
        messages.extend(incoming)
        if offline:
            self._remember(key, messages, summary, pending + incoming)
            return True
        compact = allow_compaction and len(messages) >= self.COMPRESS_AT
        if compact:
            older = messages[: -self.KEEP]
            messages = messages[-self.KEEP :]
            summary = await self._compress(user_id, conv_id, older, summary)
        failed = False
        if self._redis is not None:
            try:
                async with self._redis.pipeline(transaction=True) as pipe:
                    if compact or pending:
                        pipe.delete(key)
                    # LPUSH with several arguments puts the last argument at the head.
                    pipe.lpush(
                        key,
                        *(self._encode(m) for m in (messages if compact or pending else incoming)),
                    )
                    pipe.ltrim(key, 0, self.WORKING_MAX - 1)
                    pipe.expire(key, self.TTL)
                    if summary:
                        pipe.setex(key + ":summary", self.TTL, summary)
                    await pipe.execute()
                self.degraded = False
            except (RedisError, OSError):
                failed = self.degraded = True
                logger.warning("Redis unavailable, retaining bounded local snapshot")
        self._remember(key, messages, summary, pending + incoming if failed else [])
        return failed

    async def _compress(self, user, conv, older, previous):
        text = "\n".join(f"{m.role.value}: {m.content[:500]}" for m in older)
        summary = text[:800]
        if self._client:
            try:
                resp = await self._client.messages.create(
                    model=self._model,
                    max_tokens=256,
                    temperature=0,
                    messages=[
                        {
                            "role": "user",
                            "content": "总结对话的已知事实，排除密码等敏感信息\n" + text,
                        }
                    ],
                )
                summary = extract_text_content(resp.content).strip()[:800] or summary
            except Exception:
                logger.warning("摘要服务不可用，保留截断历史")
        try:
            key = hashlib.sha256(
                json.dumps([user, conv, older[-1].timestamp.isoformat()]).encode()
            ).hexdigest()
            await asyncio.to_thread(
                self._episodic.upsert,
                ids=[key],
                documents=[summary],
                metadatas=[{"user_id": user, "conv_id": conv}],
            )
        except Exception:
            logger.warning("情景记忆归档失败")
        return (previous + "\n" + summary).strip()[-1600:]

    async def _search_episodic(self, user, query):
        if not query:
            return []
        try:
            rows = await asyncio.to_thread(
                self._episodic.query, query_texts=[query], n_results=3, where={"user_id": user}
            )
            return (rows.get("documents") or [[]])[0]
        except Exception:
            logger.warning("历史检索不可用")
            return []

    async def _get_profile(self, user):
        try:
            rows = await asyncio.to_thread(self._profile.get, ids=[self._profile_id(user)])
            return json.loads(rows["documents"][0]) if rows.get("documents") else {}
        except Exception:
            logger.warning("画像读取不可用")
            return {}

    @staticmethod
    def _profile_id(user):
        return hashlib.sha256(user.encode()).hexdigest()

    async def update_profile(self, user_id, conv_id):
        if not self._client:
            return
        messages = await self._get_working_memory(user_id, conv_id)
        text = "\n".join(m.content for m in messages[-10:] if m.role == MsgRole.USER)
        if not text:
            return
        resp = await self._client.messages.create(
            model=self._model,
            max_tokens=256,
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": '提取明确表达的非敏感偏好，返回 JSON {"preferences":[]}。资料\n'
                    + text[:4000],
                }
            ],
        )
        prefs = json.loads(extract_text_content(resp.content))["preferences"]
        if not isinstance(prefs, list):
            raise ValueError("preferences must be a list")
        prefs = [p[:100] for p in prefs if isinstance(p, str)][:5]
        if prefs:
            await asyncio.to_thread(
                self._profile.upsert,
                ids=[self._profile_id(user_id)],
                documents=[json.dumps({"preferences": prefs}, ensure_ascii=False)],
                metadatas=[{"user_id": user_id}],
            )

    async def get_context(self, user_id, conv_id, query=""):
        reads = [
            self._snapshot(self._wm_key(user_id, conv_id)),
            self._search_episodic(user_id, query),
        ]
        if self.enable_profiles:
            reads.append(self._get_profile(user_id))
        (recent, summary, degraded), history, *profiles = await asyncio.gather(*reads)
        return MemoryContext(recent, history, profiles[0] if profiles else {}, summary, degraded)

    @staticmethod
    def _safe_text(value: Any) -> str:
        """转成 ChromaDB 可接受的普通 UTF-8 字符串。"""
        if value is None:
            return ""
        if not isinstance(value, str):
            value = str(value)
        return value.encode("utf-8", errors="ignore").decode("utf-8")

    @classmethod
    def _safe_metadata_value(cls, value: Any) -> Any:
        """递归清洗 metadata，避免 Redis/ChromaDB 后续读写遇到非法 UTF-8。"""
        if isinstance(value, str):
            return cls._safe_text(value)
        if isinstance(value, dict):
            return {cls._safe_text(k): cls._safe_metadata_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._safe_metadata_value(v) for v in value]
        return value
