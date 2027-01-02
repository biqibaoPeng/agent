"""Build a local, text-free MiniLM bank from reviewed JSONL or pinned benchmark train splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from echomind.intent.models import IntentCategory
from echomind.intent.support import DIM, FORMAT, IntentSupport, K, normalize
from echomind.retrieval.encoders.compact_minilm import compact_minilm


def clean(rows, blocked=()):
    """Remove punctuation/case overlaps across all splits and conflicting annotations."""
    groups = defaultdict(set)
    excluded = {normalize(m) for m in blocked}
    for message, label in rows:
        text = normalize(message)
        if text and text not in excluded:
            groups[text].add(IntentCategory(label).value)
    return [(m, next(iter(g))) for m, g in sorted(groups.items()) if len(g) == 1]


def public_examples():
    from benchmarks.intent.dynamic_label_benchmark import load_dataset
    from benchmarks.intent.intent_boundary_benchmark import ORDER, expected, split
    from benchmarks.intent.live_intent_benchmark import digest

    blocked = []
    for name in ORDER:
        test = split(name)
        if digest(test) != expected(name)[0]:
            raise ValueError("Changed test split")
        blocked.extend(item.message for item in test)
    examples = []
    for name in ("fineec", "curekart", "sofmattress"):
        _, training, _ = load_dataset(name, True)
        examples.extend((row.message, row.expected_intent) for row in training)
    return clean(examples, blocked)


def digest_examples(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def build(rows, output, encoder):
    if not K <= len(rows) <= 50_000:
        raise ValueError("Expected 8 to 50000 distinct unambiguous examples")
    messages, names = zip(*rows, strict=True)
    vectors = np.empty((len(rows), DIM), dtype=np.float32)
    for start in range(0, len(rows), 64):
        vectors[start : start + 64] = encoder(list(messages[start : start + 64]))
    labels = np.array(names)
    IntentSupport(vectors, labels, encoder)  # Validate before writing a deployable artifact.
    digest = digest_examples(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, format=FORMAT, vectors=vectors, labels=labels, digest=digest)
    print("examples", len(rows), "training_sha256", digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--public", action="store_true")
    source.add_argument("--jsonl", type=Path, help="One object with message and intent per line")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.public:
        rows = public_examples()
    else:
        with args.jsonl.open(encoding="utf-8-sig") as stream:
            data = (json.loads(line) for line in stream if line.strip())
            rows = clean((r["message"], r["intent"]) for r in data)
    build(rows, args.output, compact_minilm())


if __name__ == "__main__":
    main()
