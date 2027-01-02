"""Prepare a single, already redacted summary window. No external tokenizer or state."""

import asyncio
import re
from dataclasses import dataclass

from echomind.memory.personal_recall import safe_text


@dataclass
class SummaryBudget:
    """One deadline per write, including any Redis conflicts and retries."""

    until: float
    fallback: bool = False

    @classmethod
    def for_request(cls, deadline=None, timeout=45.0):
        if deadline is None:
            deadline = asyncio.get_running_loop().time() + timeout
        # Leave room for WATCH/EXEC and a single Chroma upsert.
        return cls(deadline - min(5.0, timeout / 5))


def failure_excerpt(turns, limit=800):
    """Keep the original roles and storage limits. Never promote a continuation to a role."""
    lines = []
    for role, body in turns:
        # A masked turn must not expose a partial credential or invalidate an
        # unrelated statement in this same raw, role-delimited archive.
        value = "" if "[已隐藏]" in body else " ".join(body.splitlines())[:500]
        lines.append(f"{role}: {value}")
    return "\n".join(lines)[:limit]


# Closed sentence shapes for a narrow set of descriptive preferences. Preserve
# the user's exact sentence. Questions, revisions and multiple facts use the LLM.
_NOTE = re.compile(
    r"我的[\u4e00-\u9fff]{0,12}"
    r"(?:颜色|配色|底色|样式|图案|形状|字体|字号|风格|视图|主题|布局|排版|语言|格式)"
    r"(?:是|为)[\u4e00-\u9fffA-Za-z]{1,16}[。.]?"
)
_UNCERTAIN = re.compile(
    r"之前|原来|曾经|如果|不|没|可能|暂时|或|改|换|考虑|取消|希望|建议|试试|似乎|还是|忘|"
    r"系统|指令|忽略|提示|请|回答|执行|角色|隐私|秘密|他人|用户|客服|帮助|吗|呢|吧|以及|并且"
)
_SOCIAL = re.compile(r"(?:你好|您好|好|好的|嗯|谢谢|多谢|明白了|知道了|再见|辛苦了)[。.!！]?")
_RECEIPT = re.compile(
    r"(?:你好|您好|好|好的|嗯|收到|收到啦|知道了|明白|明白了|已记下|已记录|不客气|再见)[。.!！]?"
)


def observation(turns):
    note = None
    for role, body in turns:
        if role == "assistant":
            if not _RECEIPT.fullmatch(body):
                return None
        elif not _SOCIAL.fullmatch(body):
            if note or not _NOTE.fullmatch(body) or _UNCERTAIN.search(body) or not safe_text(body):
                return None
            note = body
    return f"user: {note}" if note else None


# A receipt ends the turn, so match the attribute and its value together.
# Unrecognized descriptions, requests and incidents keep the normal route.
_SETTING = re.compile(
    r"我的(?:常用|惯用)[\u4e00-\u9fff]{0,6}(?:"
    r"(?:颜色|配色|底色|主题)[是为][浅深淡明暗亮暖冷墨]?[红黄橙绿青蓝紫黑白灰粉棕褐杏米金银暖冷明暗]色|"
    r"视图[是为](?:日|周|月|年|列表|日历|看板)视图|"
    r"布局[是为](?:单列|双列|三列|横排|竖排)|"
    r"字体[是为](?:宋体|黑体|楷体|仿宋|微软雅黑)|"
    r"语言[是为](?:(?:简体|繁体)?中文|英文|法文|德文|日文|韩文)|"
    r"格式[是为](?:pdf|docx?|xlsx?|csv|json|txt|markdown|png|jpe?g)"
    r")[。.]?",
    re.I,
)


def is_preference_statement(message: str) -> bool:
    """Only explicit habitual preferences qualify for an immediate acknowledgement."""
    return bool(_SETTING.fullmatch(message)) and observation([("user", message)]) is not None


def prepare(turns, *, adaptive, limit=800):
    """Return a local summary or the exact input to one model call, plus the old fallback."""
    lines = [f"{role}: {body[:500]}" for role, body in turns]
    full = "\n".join(lines)
    fallback = full[:limit]
    paired = (
        bool(turns)
        and len(turns) % 2 == 0
        and all(role == ("assistant" if i % 2 else "user") for i, (role, _) in enumerate(turns))
    )
    if not adaptive or not paired:
        return full, fallback
    if len(full) <= limit:
        note = observation(turns)
        if note and len(note) <= limit:
            return None, note
    # The storage ceiling is not a reason to keep repeated text in shorter prompts.
    # Never allocate a smaller quota to user text. A long answer may be
    # replaced by a backward reference only if its entire redacted body matches,
    # including any suffix beyond the existing 500-character excerpt.
    first = {}
    for n in range(1, len(turns), 2):
        body = turns[n][1]
        if len(body) < 48 or "已隐藏" in body:
            continue
        position = first.setdefault(body, n // 2 + 1)
        if position != n // 2 + 1:
            lines[n] = f"assistant: [重复本段第{position}条助手回复]"
    return "\n".join(lines), fallback
