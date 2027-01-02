"""A new class-stratified Bitext sample, independent of public training and V4 tests."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict

from benchmarks.intent import intent_consensus as v3
from benchmarks.intent import intent_revision as v4
from benchmarks.intent.intent_boundary_benchmark import require
from benchmarks.intent.live_intent_benchmark import digest
from echomind.evaluation.models import IntentTestCase
from echomind.intent.contrast import _TOPICS
from echomind.intent.support import normalize
from echomind.intent.templates import _TEMPLATES

FOCUS = "bitext_focus"
QUOTAS = {
    "complaint": 100,
    "contact_human_agent": 100,
    "contact_customer_service": 100,
    "review": 100,
    "track_order": 20,
    "delivery_period": 20,
    "get_refund": 20,
    "payment_issue": 20,
    "change_order": 20,
}
FOCUS_SHA = "b9b815c266fa562ef67cea85ee97ed7dd13aba325db597fb4e64c69e85b8d107"


def inputs():
    previous = v4.inputs()
    excluded = {normalize(c.message) for group in previous.values() for c in group}
    excluded.update(text for text, _ in v3.public_examples())
    excluded.update(normalize(t) for _, *items in _TOPICS.values() for t in items)
    excluded.update(normalize(t) for items in _TEMPLATES.values() for t in items)
    source = v3.ROOT / "data/benchmarks/bitext-v11.csv"
    require(hashlib.sha256(source.read_bytes()).hexdigest() == v3.BITEXT_SHA, "Changed Bitext data")
    grouped = defaultdict(dict)
    labels = defaultdict(set)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = normalize(row["instruction"])
            if key and key not in excluded:
                label = row["intent"]
                labels[key].add(label)
                grouped[label].setdefault(key, row["instruction"].strip())
    sample = []
    for label, n in QUOTAS.items():
        pool = [k for k in grouped[label] if len(labels[k]) == 1]
        require(len(pool) >= n, "Incomplete focus group")
        # Use a different, fixed ordering from both V4 transfer samples.
        ordered = sorted(pool, key=lambda k: hashlib.sha256(("focus-v1:" + k).encode()).digest())
        sample.extend(IntentTestCase(grouped[label][k], v3.MAPPING[label]) for k in ordered[:n])
    require(len({normalize(c.message) for c in sample}) == 500, "Unexpected overlap")
    require(digest(sample) == FOCUS_SHA, f"Unexpected focus sample {digest(sample)}")
    return previous | {FOCUS: sample}
