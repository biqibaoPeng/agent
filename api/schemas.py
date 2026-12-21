"""HTTP contracts and cost limits."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from core.intent_recognizer import IntentCategory

Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Identifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=128, pattern=r"^[\p{L}\p{N}_.@-]+$"
    ),
]


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ChatRequest(StrictInput):
    message: Message
    user_id: Identifier = "anonymous"
    conv_id: Identifier | None = None

    @model_validator(mode="after")
    def validate_message(self):
        if any(ord(ch) < 32 and ch not in "\n\r\t" for ch in self.message):
            raise ValueError("不支持控制字符")
        return self


class Source(BaseModel):
    id: str
    title: str
    chunk: int
    score: float


class ChatResponse(BaseModel):
    request_id: str
    conv_id: str
    response: str
    intent: str
    confidence: float = Field(ge=0.0, le=1.0)
    urgency: str
    entities: dict[str, list[str]]
    agent_type: str
    agents: list[str]
    escalated: bool
    ticket_id: str | None
    latency_ms: float
    knowledge_used: bool
    sources: list[Source]
    trace: list[str]
    degraded: bool
    mode: str


class DocInput(StrictInput):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=200_000)


class BatchDocInput(StrictInput):
    documents: list[DocInput] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def limit_total(self):
        if sum(len(d.content) for d in self.documents) > 500_000:
            raise ValueError("文档总长度超过 50 万字符")
        return self


class Turn(StrictInput):
    role: Literal["user", "assistant"]
    content: Message


class IntentContext(StrictInput):
    history: list[Turn] = Field(default_factory=list, max_length=6)


class EvalIntentInput(StrictInput):
    message: Message
    expected_intent: IntentCategory
    context: IntentContext | None = None


class EvalDialogInput(StrictInput):
    question: Message | None = None
    turns: list[Message] | None = Field(default=None, min_length=1, max_length=6)
    user_id: Identifier | None = None
    conv_id: Identifier | None = None
    expected: list[Message] | None = Field(default=None, min_length=1, max_length=6)

    @model_validator(mode="after")
    def validate_turns(self):
        if bool(self.question) == bool(self.turns):
            raise ValueError("请选择 question 或 turns")
        if self.expected and len(self.expected) != len(self.turns or [self.question]):
            raise ValueError("每轮需一个 expected 关键词")
        return self


class EvalRunInput(StrictInput):
    intent_cases: list[EvalIntentInput] | None = Field(default=None, max_length=30)
    dialog_cases: list[EvalDialogInput] | None = Field(default=None, max_length=10)


class Change(StrictInput):
    status: Literal["in_progress", "resolved"]
    version: int = Field(ge=1, le=3, strict=True)
