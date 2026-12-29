"""Versioned, owner-specific join keys for opt-in, local Chroma archives."""

from __future__ import annotations

import hashlib
import json
import re

from core.personal_recall import archived_body, explicit_question, safe_text
from memory.episode_links import _normal, parse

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
    path = "的".join([facts[0].subject, *[f.relation for f in facts[1:]]])
    if not re.search(
        re.escape(path) + r"(?:是|叫|在|有)?(?:什么|哪|多少|多久|几|谁|何时)", question
    ):
        return None
    return len(items) - 1, facts[-1].value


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
