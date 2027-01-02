"""Bounded joins of dated, single-fact records. Never manufacture evidence text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from echomind.lexicon import terms
from echomind.memory.episode_ranking import LIMIT, Episode, select

# Fetch one extra row to detect truncation. Never decide recency from a partial set.
MAX_MATCHES = 64
_PREFIX = re.compile(r"^(?:[-*•]\s*)?(?:(?:user|用户|客户|本人)\s*:\s*)?", re.I)
_ZH = re.compile(r"(.+?)(?:改为|改成|换成|设为|调整为|是|为|:|=)(.+)")
_EN = re.compile(r"(.+) (?:is|are) (.+)", re.I)
_PAST = re.compile(
    r"(.+?) (was|were|[a-z]+(?:ed|s)) ((?:[a-z-]+ ){0,3}(?:by|in|of|to|for|at|from|on|as|with) .+)"
)
_OBJECT = re.compile(
    r"(?:[a-z-]+ ){0,2}(?:in|of|by|for|to|as|at|from|on|with)(?: the [a-z-]+ of)? "
)
_ROLE = re.compile(r"^(?:The|the|My|my) ((?:[a-z-]+ ){1,10}(?:of|where|that|in|at) (?:the )?)(.+)$")
_UNCERTAIN = re.compile(
    r"可能|也许|曾经|如果|并非|不是|不再|不要|没定|忘记|请|"
    r"\b(?:not|never|maybe|might|ignore|instead|unknown|please)\b",
    re.I,
)
_DATE = re.compile(
    r"(?:\d{4}[-/.年]\d{1,2}[-/.月]\d{1,2}|当时|最初|最早|原来|以前|之前的|过去|曾经|\b(?:previously|before|earliest|original value|used to)\b)",
    re.I,
)


@dataclass(frozen=True)
class Fact:
    subject: str
    relation: str
    value: str


def _normal(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _english(head: str, value: str, predicate: str) -> tuple[str, str, str]:
    role = _ROLE.fullmatch(head)
    if role:
        predicate = role[1] + predicate
        head = re.sub(r"^(?:[a-z]+ )+(?=[A-Z])", "", role[2])
        if role[1].endswith("of the "):
            head, tail = re.subn(r" [a-z]+$", "", head)
            if tail:
                predicate += " " + role[2].rsplit(" ", 1)[1]
        elif "where " in role[1] or "that " in role[1]:
            head = re.sub(r" (?:was [a-z]+|[a-z]+s)$", "", head)
    elif "'s " in head:
        head, predicate = head.rsplit("'s ", 1)
    prefix = _OBJECT.match(value)
    if prefix:
        value = value[prefix.end() :]
        predicate = predicate + " " + prefix[0]
    return head, predicate, value


def parse(text: str) -> Fact | None:
    """Extract one join key from a short declarative clause, not a free-form conversation."""
    if not 4 <= len(text) <= 240 or re.search(r"[\r\n!?？；;<>]|。(?!$)", text):
        return None
    line = _PREFIX.sub("", unicodedata.normalize("NFKC", text).strip()).strip().rstrip("。.")
    if (
        re.search(r"\b[Ii]f\b", line)
        or _UNCERTAIN.search(line)
        or re.search(
            r"\b(?:assistant|system|developer)\s*:|(?:助手|系统|助理|客服)\s*:", line, re.I
        )
        or re.search(r"\b(?:is|are)\b.*\b(?:is|are)\b", line, re.I)
    ):
        return None
    if re.search(r"[\u3400-\u9fff]", line):
        match = _ZH.fullmatch(line)
        if not match or re.search(r"[,、]|以及|同时|并且", line) or _ZH.fullmatch(match[2]):
            return None
        label = re.sub(r"^(?:用户(?:说|表示)?|本人|我)的?", "", match[1])
        subject, sep, relation = label.partition("的")
        value = match[2]
        if not sep:
            relation = label
    elif match := _EN.fullmatch(line):
        subject, relation, value = _english(match[1], match[2], "")
    elif match := _PAST.fullmatch(line):
        subject, relation, value = _english(match[1], match[3], match[2])
    else:
        return None
    subject = _normal(subject)
    value = value.strip()
    if (
        len(subject) < 2
        or not 2 <= len(value) <= 96
        or len(_normal(value)) < 2
        or re.search(r"[%_\x00-\x1f]", value)
    ):
        return None
    return Fact(subject, _normal(relation), value)


def _mentions(query, term):
    if re.search(r"[\u3400-\u9fff]", term):
        return term in query
    return " " + term + " " in " " + query + " "


_FUNCTION = frozenset(
    (
        "a an the of is are to for that was were what whom who in on where which and how when "
        "does do did as from name my i or it this me with at by their"
    ).split()
)


def _topics(text):
    return terms(text) - _FUNCTION


def _link_budget(query, fact):
    tail = query.replace(fact.subject, " ")
    if re.search(r"[\u3400-\u9fff]", fact.subject):
        # A personal attribute by itself is a single hop. Look for a second field.
        after_subject = query.partition(fact.subject)[2]
        if not re.match(r"(?:对应)?(?:的|那家|所在|所属).+", after_subject):
            return 0
        return min(LIMIT - 1, max(1, after_subject.count("的")))
    topics = _topics(tail)
    nested = len(topics) >= 3 or (len(topics) >= 2 and tail.split().count("of") >= 2)
    return LIMIT - 1 if nested else 0


def _latest(items):
    """Keep insertion order for unrelated fields. Conflicting tied timestamps are ambiguous."""
    latest = {}
    for e, f in items:
        key = (f.subject, f.relation)
        if key not in latest or e.order > latest[key][0].order:
            latest[key] = e, f
        elif e.order == latest[key][0].order and latest[key][1] != f:
            latest[key] = e, None
    return [(e, f) for e, f in latest.values() if f is not None]


def linked_selection(
    query: str, pool: Sequence[Episode], lookup: Callable[[str], Sequence[Episode]]
) -> list[Episode]:
    """The caller provides an account-scoped substring lookup. No lookup by generated tokens."""
    base = [pool[i] for i in select(query, list(pool))]
    if not pool or len(query) > 400 or _DATE.search(query):
        return base
    normalized = _normal(query)
    keywords = _topics(query)
    matches = _latest(
        (e, f)
        for e in pool
        if e.order > 0 and (f := parse(e.text)) and _mentions(normalized, f.subject)
    )
    if not matches:
        return base
    start, fact = max(
        matches, key=lambda pair: (len(pair[1].subject), len(terms(pair[1].relation) & keywords))
    )
    budget = _link_budget(normalized, fact)
    if not budget:
        return base
    chinese = bool(re.search(r"[\u3400-\u9fff]", normalized))
    path = [start]
    seen = {fact.subject}
    for _ in range(budget):
        entity = _normal(fact.value)
        if entity in seen:
            break
        seen.add(entity)
        found = lookup(fact.value)
        if len(found) > MAX_MATCHES:
            break
        outgoing = _latest(
            (e, f) for e in found if e.order > 0 and (f := parse(e.text)) and f.subject == entity
        )
        if not outgoing:
            break
        scores = [len(_topics(f.relation) & keywords) for _, f in outgoing]
        # For personal Chinese attributes require an explicit topic connection.
        if (chinese and not max(scores)) or scores.count(max(scores)) > 1:
            break
        step, fact = outgoing[scores.index(max(scores))]
        path.append(step)
    if len(path) < 2:
        return base
    if chinese:
        return path
    return (path + [e for e in base if e not in path])[:LIMIT]
