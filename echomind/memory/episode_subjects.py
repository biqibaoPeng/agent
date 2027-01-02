"""Versioned, owner-specific join keys for opt-in, local Chroma archives."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence

from echomind.memory.episode_links import _DATE, MAX_MATCHES, _latest, _normal, parse
from echomind.memory.episode_ranking import Episode
from echomind.memory.personal_recall import archived_body, explicit_question, safe_text

# Increment whenever normalisation, role extraction or the meaning of a subject changes.
SCHEMA = 1


def subject_key(user: str, value: str) -> str:
    # An equality tag, not anonymization or an authorization decision.
    identity = json.dumps([SCHEMA, user, _normal(value)], ensure_ascii=False).encode()
    return hashlib.sha256(identity).hexdigest()


def subject_metadata(user: str, text: str) -> dict:
    fact = parse(text) if safe_text(text) else None
    return {
        "link_schema": SCHEMA,
        "link_subject": subject_key(user, fact.subject) if fact else "-",
    }


# Use the literal field names only when the question explicitly spells out a
# two- or three-part path. Do not infer relation names from a free-form request.
_FIELD = r"[\u3400-\u9fffA-Za-z0-9]{2,24}"
_PATH = re.compile(
    r"^[^的，,。?？！!\n]{0,12}我[^的，,。?？！!\n]{0,16}的"
    r"(?P<path>[\u3400-\u9fffA-Za-z0-9]{5,74}?)"
    r"(?:是|叫|在|有)?(?:什么|哪|多少|多久|几|谁|何时|星期几|礼拜几|周几)"
)


def requested_path(question: str) -> tuple[str, ...]:
    """Prefer exact owner-scoped reads for a narrow, literal personal question."""
    if (
        not explicit_question(question)
        or _DATE.search(question)
        or re.search(
            r"现在|实际|依然|还在|能去|还开|今天|明天|是否|对比|分别|还是|以及|最新|最初", question
        )
    ):
        return ()
    match = _PATH.match(question)
    if not match:
        return ()
    fields = tuple(match["path"].split("的"))
    if not 2 <= len(fields) <= 3 or not all(re.fullmatch(_FIELD, s) for s in fields):
        return ()
    return fields


def exact_history(
    fields: tuple[str, ...], lookup: Callable[[str], Sequence[Episode]]
) -> list[Episode]:
    """Select at most one unambiguous record for each explicitly named attribute."""
    if not 2 <= len(fields) <= 3:
        return []
    path = []
    entity = fields[0]
    seen = set()
    for label in fields:
        key = _normal(entity)
        if key in seen:
            return []
        seen.add(key)
        candidates = lookup(entity)
        if len(candidates) > MAX_MATCHES:
            return []
        matches = _latest(
            (e, f)
            for e in candidates
            if e.order > 0
            and safe_text(e.text)
            and (f := parse(e.text))
            and f.subject == key
            and f.relation == _normal(label)
            and f.value in e.text
        )
        if len(matches) != 1:
            return []
        record, fact = matches[0]
        path.append(record)
        entity = fact.value
    return path


def linked_target(question: str, items: list[str]) -> tuple[int, str] | None:
    """Use the more specific reader only for a fully quoted, contiguous field path."""
    if not 2 <= len(items) <= 3 or not explicit_question(question):
        return None
    facts = []
    for item in items:
        body = archived_body(item)
        fact = parse(body)
        if not fact or not fact.relation or fact.value not in body:
            return None
        if facts and _normal(facts[-1].value) != fact.subject:
            return None
        facts.append(fact)
    if len({f.subject for f in facts}) != len(facts):
        return None
    labels = (facts[0].subject, *(f.relation for f in facts[1:]))
    requested = requested_path(question)
    if requested:
        if facts[0].relation != labels[0] or labels != tuple(map(_normal, requested)):
            return None
        return len(items) - 1, facts[-1].value
    path = "的".join(labels)
    if not re.search(
        re.escape(path) + r"(?:是|叫|在|有)?(?:什么|哪|多少|多久|几|谁|何时)", question
    ):
        return None
    return len(items) - 1, facts[-1].value


class RequestFilter:
    """Lazy same-owner filter. Discard its schema check after each recall."""

    def __init__(self, collection, user: str, question: str, *, indexed: bool):
        self.collection = collection
        self.user = user
        self.indexed = indexed
        self.checked = False
        self.current_only = False if re.search(r"[\u3400-\u9fff]", question) else None

    def __call__(self, value: str) -> dict:
        if not self.indexed:
            return {"user_id": self.user}
        if self.current_only is None:
            # Check legacy rows just once. Fetch at most one ID and no content.
            result = self.collection.get(
                where={"$and": [{"link_schema": {"$ne": SCHEMA}}, {"user_id": self.user}]},
                limit=1,
                include=[],
            )
            self.checked = True
            self.current_only = isinstance(result, dict) and result.get("ids") == []
        if self.current_only:
            return {
                "$and": [{"link_subject": subject_key(self.user, value)}, {"user_id": self.user}]
            }
        return subject_filter(self.user, value)


def subject_filter(user: str, value: str) -> dict:
    # Embedded Chroma 0.6.3 includes missing metadata in $ne. Restrict BOTH
    # branches to the owner. A legacy or previous-schema record is still a
    # candidate, subject to the same literal match and post-read checks.
    return {
        "$and": [
            {"user_id": user},
            {
                "$or": [
                    {"link_subject": subject_key(user, value)},
                    {"link_schema": {"$ne": SCHEMA}},
                ]
            },
        ]
    }
