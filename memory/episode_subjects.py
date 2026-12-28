"""Versioned, owner-specific join keys for opt-in, local Chroma archives."""

from __future__ import annotations

import hashlib
import json

from core.personal_recall import safe_text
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
