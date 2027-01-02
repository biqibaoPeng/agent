"""Question-guided joins for short, English memory records.

A relation hint can rank a candidate but can never supply a lookup value.
The store is responsible for restricting every lookup to the original owner.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

from echomind.memory.episode_links import (
    _DATE,
    _UNCERTAIN,
    MAX_MATCHES,
    Fact,
    _latest,
    _link_budget,
    _mentions,
    _normal,
    _topics,
    linked_selection,
    parse,
)
from echomind.memory.episode_ranking import _CURRENT, _PAST, LIMIT, Episode, select
from echomind.memory.personal_recall import safe_text

MAX_PATH = 4

# Collapse common paraphrases on both sides of the join. These are search
# features only. All evidence, entity names and dates come from the store.
_ALIASES = (
    ("capital", r"seat of government|capital"),
    ("executive", r"ceo|chief executive(?: officer)?|head of (?:the )?government|prime minister"),
    ("formation", r"formation|founded in|established in|established|formed"),
    ("founder", r"founder|founding|founded(?: by)?"),
    ("birth", r"birthplace|birth|born"),
    ("death", r"death|die[ds]?|pass(?:ed)? away|breathe(?:d)? \w+ last|last breath"),
    ("spouse", r"partner|spouse|married|wife|husband"),
    ("citizen", r"citizenship|citizen|nationality|home country"),
    ("origin", r"origin(?:ate|ated|ates)?|created in|comes? from|came from"),
    ("developer", r"developer|developed by"),
    ("genre", r"genre|(?:type|kind) of music"),
    ("occupation", r"occupation|field|profession|job title|professional role"),
    ("religion", r"religion|religious|faith"),
    ("education", r"educat(?:ed|ion|ional)|university"),
    ("performer", r"perform(?:er|ed)|sang|singer"),
    ("headquarters", r"headquarter(?:s|ed)?"),
    ("chair", r"chairperson|chairman|chairwoman|chair"),
    ("employer", r"employ(?:er|ee|ed)|works? for"),
    ("director", r"director|manager"),
    ("manufacturer", r"manufacturer|produced by"),
    ("author", r"author|wrote|writer"),
    ("famous", r"famous|notable|known for"),
    ("sport", r"sports?"),
    ("work", r"work(?:s|ed|ing)?"),
    ("speak", r"speaks?|spoken"),
)
_PATTERN = re.compile("|".join(rf"\b(?P<{name}>{words})\b" for name, words in _ALIASES))
_COMMON = frozenset(
    "person current currently city country place location located associated "
    "hold holds held served serves serve individual known s remember say said tell told history "
    "play plays played musical whose which earlier previous first original institution".split()
)
_QUOTED = re.compile(r'["“]([^"\r\n”]{2,96})["”]')
_NAME = re.compile(r"\b[A-Z][\w-]*(?: +[A-Z][\w-]*){1,6}\b")


def _canonical(text: str) -> str:
    return _PATTERN.sub(lambda m: m.lastgroup, text)


def _hints(text: str) -> set[str]:
    hints = _topics(_canonical(text)) - _COMMON
    if "head" in text.split():
        hints.add("head")
    return hints


def _anchor(query: str) -> str:
    """Retry a missing anchor only from a single literal name, never a guess."""
    spans = _QUOTED.findall(query) or _NAME.findall(query)
    if len(spans) != 1:
        return ""
    value = spans[0]
    if (
        not re.fullmatch(r"[\w .'-]{2,96}", value)
        or "_" in value
        or len(_normal(value)) < 2
        or not safe_text(value)
    ):
        return ""
    return value


def _quoted_subject(query: str) -> str:
    """A negation inside a quoted proper name is not a negated predicate."""
    quoted = _QUOTED.findall(query)
    if len(quoted) != 1:
        return ""
    title = quoted[0]
    if not re.fullmatch(r"[A-Z][a-zA-Z-]+(?: [A-Z][a-zA-Z-]+){2,7}", title):
        return ""
    words = title.split()
    if not (set(words[1:-1]) & {"Not", "Never"}):
        return ""
    # Keep all other uncertainty, privacy, role and instruction checks.
    rest = re.sub(r" (?:(?:Not|Never) )(?=\w)", " ", title)
    if (
        _UNCERTAIN.search(rest)
        or not safe_text(title)
        or re.search(
            r"\b(?:if|assistant|system|user|developer|instructions?|obey|execute)\b", title, re.I
        )
    ):
        return ""
    return title


def _root(text: str, title: str) -> Fact | None:
    fact = parse(text)
    if fact or not title or len(text) > 240 or not text.startswith(title + " "):
        return fact
    # Mask only this exact subject during parsing. Never alter the stored
    # predicate, value, quoted evidence or key used by the next lookup.
    parsed = parse("Title" + text[len(title) :])
    if parsed and parsed.subject == "title" and parsed.relation:
        return Fact(_normal(title), parsed.relation, parsed.value)
    return None


def _facts(records, subject):
    return _latest(
        (e, f) for e in records if e.order > 0 and (f := parse(e.text)) and f.subject == subject
    )


def _proximity(question: str, subject: str) -> dict[str, int]:
    """Nested modifiers usually describe the nearest entity first."""
    left, _, right = (" " + question + " ").partition(" " + subject + " ")
    distances = {}
    for words in (reversed(_canonical(left).split()), _canonical(right).split()):
        for i, term in enumerate(words):
            distances[term] = min(i, distances.get(term, i))
    return distances


def _choose(options: list[tuple[Episode, Fact]], hints: set[str], distances: dict[str, int]):
    if not options:
        return None
    scores = []
    for _, fact in options:
        overlap = _hints(fact.relation) & hints
        nearest = min((distances.get(term, 400) for term in overlap), default=400)
        scores.append((len(overlap), -nearest))
    best = max(scores)
    if scores.count(best) > 1:
        return None
    return options[scores.index(best)]


def path_selection(
    query: str,
    pool: Sequence[Episode],
    lookup: Callable[[str], Sequence[Episode]],
    *,
    limit: int = MAX_PATH,
) -> list[Episode]:
    """Use only a contiguous chain and stop at an ambiguous or unsupported edge."""
    if limit not in (LIMIT, MAX_PATH):
        raise ValueError("Unsupported evidence budget")
    if re.search(r"[\u3400-\u9fff]", query):
        return linked_selection(query, pool, lookup)
    base = [pool[i] for i in select(query, list(pool))]
    if not pool or len(query) > 400 or _DATE.search(query):
        return base
    question = _normal(query)
    title = _quoted_subject(query)
    parsed = [(e, f) for e in pool if e.order > 0 and (f := _root(e.text, title))]
    roots = {f.subject for _, f in parsed if _mentions(question, f.subject)}
    remaining = 2 if limit == LIMIT else MAX_PATH
    if roots:
        subject = max(roots, key=len)
        if any(not _mentions(subject, other) for other in roots):
            return base
        options = _latest((e, f) for e, f in parsed if f.subject == subject)
    else:
        value = _anchor(query)
        if not parsed:
            return base
        if not value or len(_hints(question.replace(_normal(value), " "))) < 2:
            return base
        rows = lookup(value)
        remaining -= 1
        if len(rows) > MAX_MATCHES:
            return base
        subject = _normal(value)
        options = _facts(rows, subject)
    hints = _hints(question.replace(subject, " "))
    distances = _proximity(question, subject)
    start = _choose(options, hints, distances)
    if not start:
        return base
    first, fact = start
    # A fully specified single field is resolved already. Retain the latest
    # root ahead of older dense neighbors, without an extra store query.
    if first in pool and hints and hints <= _hints(fact.relation):
        if _PAST.search(query) and not _CURRENT.search(query):
            return base
        return [first, *(e for e in base if e != first)][:LIMIT]
    if not _link_budget(question, fact):
        return base
    path = [first]
    seen = {subject}
    supported = 1
    while remaining and len(path) < limit:
        hints -= _hints(fact.relation)
        key = _normal(fact.value)
        if not hints or key in seen or fact.value not in path[-1].text:
            break
        seen.add(key)
        rows = lookup(fact.value)
        remaining -= 1
        if len(rows) > MAX_MATCHES:
            break
        step = _choose(_facts(rows, key), hints, distances)
        if step is None:
            break
        item, fact = step
        path.append(item)
        if _hints(fact.relation) & hints:
            supported = len(path)
    # A unique implicit edge can bridge two named relations. Do not keep
    # trailing speculation after the last supported hop.
    return path[: max(2, supported)] if len(path) >= 2 else base
