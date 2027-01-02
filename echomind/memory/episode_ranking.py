"""Choose time-relevant summaries within one user's semantic neighbors."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date

from echomind.lexicon import terms

POOL = 24
LIMIT = 3
_DAY = re.compile(r"(?<!\d)(\d{4})(?:年|[-/.])(\d{1,2})(?:月|[-/.])(\d{1,2})日?(?!\d)")
_CURRENT = re.compile(
    r"最新|现在|目前|如今|最近|当前|最终|最后|改成|更改后|调整后|\b(now|current|latest|currently)\b",
    re.I,
)
_PAST = re.compile(
    r"最早|最初|原来|曾经|之前|以前|先前|最开始|过去|原先|历次|分别|对比|比较|有哪些|"
    r"\b(previous|previously|historical|first|earlier|before|originally|changes)\b",
    re.I,
)
_SEPARATOR = re.compile(r"[:：=]|(?:改为|改成|换成|变为|设为|调整为|是|为)")
_EN_PREDICATE = re.compile(r"\b(?:is|was|are|were|of|in|for|from|by|to|at|as|with)\s+", re.I)


@dataclass(frozen=True)
class Episode:
    text: str
    order: int = 0
    day: str = ""

    @classmethod
    def from_record(cls, text, metadata):
        stamp = metadata.get("window_us")
        day = metadata.get("window_day")
        if type(stamp) is not int or stamp <= 0 or not isinstance(day, str):
            return cls(text)
        try:
            valid = date.fromisoformat(day).isoformat() == day
        except ValueError:
            valid = False
        return cls(text, stamp, day) if valid else cls(text)

    def display(self):
        return f"[窗口截至 {self.day}] {self.text}" if self.day else self.text


def explicit_day(query):
    dates = _DAY.findall(query)
    if len(dates) != 1 or re.search(
        r"以前|之前|之后|以来|截至|早于|晚于|\b(before|after|since|until)\b", query, re.I
    ):
        return ""
    try:
        return date(*map(int, dates[0])).isoformat()
    except ValueError:
        return ""


def _field(text):
    """Identify a single repeated field, never collapse free-form multi-fact summaries."""
    line = unicodedata.normalize("NFKC", text).casefold().strip(" .。！!\n")
    # Strip list markup before a speaker prefix. Otherwise every "- 用户：..."
    # record collapses into the same field regardless of the actual subject.
    line = re.sub(r"^(?:[-*•]|\d+[.)、])\s*", "", line).replace("**", "")
    line = re.sub(r"^(?:the user|user|客户|用户|本人|你|我)\s*:\s*", "", line)
    line = re.sub(r"^(?:用户(?:说|表示)?|我的)\s*", "", line)
    if not line or len(line) > 200 or re.search(r"[\n。?!？;；，,]|\.\s", line):
        return ""
    match = _SEPARATOR.search(line)
    if match:
        name = line[: match.start()].strip()
        value = line[match.end() :].strip()
        if match[0] in (":", "=") and _SEPARATOR.search(value):
            # An unidentified label introducing another statement is not a field.
            return ""
        return name if len(name) >= 2 and value else ""
    tokens = list(_EN_PREDICATE.finditer(line))
    if not tokens:
        return ""
    head = line[: tokens[-1].end()].strip()
    # Require a shared subject and relation. Do not merge by entity alone.
    return head if len(head.split()) >= 3 and line[tokens[-1].end() :].strip() else ""


def select(query: str, episodes: list[Episode]) -> list[int]:
    """Return original candidate positions. Dates describe observation, not event time."""
    positions = list(range(len(episodes)))
    if not any(e.order for e in episodes):
        return positions[:LIMIT]
    day = explicit_day(query)
    if day:
        dated = [i for i in positions if episodes[i].day == day]
        # A matching date is useful only with matching content.
        topic = terms(_DAY.sub("", query))
        if any(topic & terms(episodes[i].text) for i in dated):
            return dated[:LIMIT]
    current = bool(_CURRENT.search(query))
    if day or (_PAST.search(query) and not current):
        return positions[:LIMIT]
    fields = [_field(e.text) if e.order else "" for e in episodes]
    newest = {}
    for i, key in enumerate(fields):
        if key and (key not in newest or episodes[i].order > episodes[newest[key]].order):
            newest[key] = i
    # A time word alone is not evidence of a revision. Only reconsider topic
    # order if the candidate pool actually has a repeated attribute.
    if current and len(newest) < sum(bool(key) for key in fields):
        tokens = terms(query)
        # For a time-sensitive question prefer explicit topic overlap to a newer
        # unrelated entry. Within such a group prefer the latest observation.
        positions.sort(key=lambda i: -len(tokens & terms(fields[i])))
    selected = []
    for i in positions:
        choice = newest.get(fields[i], i)
        if choice not in selected:
            selected.append(choice)
        if len(selected) == LIMIT:
            break
    return selected
