"""Predeclared service and commerce holdout. Never used for prompt or threshold selection."""

import csv
import hashlib
from collections import defaultdict

from benchmarks.intent import intent_consensus as v3
from benchmarks.intent import intent_focus_split as v5
from benchmarks.intent.intent_boundary_benchmark import require
from benchmarks.intent.live_intent_benchmark import digest
from echomind.evaluation.models import IntentTestCase
from echomind.intent.contrast import _TOPICS
from echomind.intent.support import normalize
from echomind.intent.templates import _TEMPLATES

NEW = "bitext_service"
QUOTAS = {
    "contact_human_agent": 100,
    "contact_customer_service": 100,
    "complaint": 60,
    "review": 40,
    "place_order": 50,
    "change_order": 50,
    "cancel_order": 50,
    "delivery_period": 50,
    "delivery_options": 50,
    "track_order": 50,
}
SIGNATURE = "851e084f7c29ad477e6c15d62bfc4830f4ae16395dfecd6eaf55fe17177ca32f"


def inputs():
    previous = v5.inputs()
    excluded = {normalize(c.message) for group in previous.values() for c in group}
    excluded.update(text for text, _ in v3.public_examples())
    excluded.update(normalize(t) for _, *items in _TOPICS.values() for t in items)
    excluded.update(normalize(t) for items in _TEMPLATES.values() for t in items)
    source = v3.ROOT / "data/benchmarks/bitext-v11.csv"
    require(hashlib.sha256(source.read_bytes()).hexdigest() == v3.BITEXT_SHA, "Changed Bitext")
    groups = defaultdict(dict)
    labels = defaultdict(set)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = normalize(row["instruction"])
            if key and key not in excluded:
                label = row["intent"]
                labels[key].add(label)
                groups[label].setdefault(key, row["instruction"].strip())
    sample = []
    for label, count in QUOTAS.items():
        eligible = [s for s in groups[label] if len(labels[s]) == 1]
        require(len(eligible) >= count, "Not enough unseen service cases")
        keys = sorted(eligible, key=lambda s: hashlib.sha256(("service-v2:" + s).encode()).digest())
        sample.extend(IntentTestCase(groups[label][s], v3.MAPPING[label]) for s in keys[:count])
    require(len({normalize(c.message) for c in sample}) == 600, "Overlapping samples")
    require(digest(sample) == SIGNATURE, f"Changed holdout {digest(sample)}")
    return previous | {NEW: sample}
