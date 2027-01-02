"""Simulate local votes on final Live labels. No provider calls or score selection.

The archive has final decisions only. In the service a handoff safeguard runs
after the vote. Report disagreement with the observed arm, even on ambiguous
cross-domain messages. Never replace the measured predictions with simulations.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.intent.dynamic_label_benchmark import paired, score
from benchmarks.intent.intent_consensus import ARCHIVE, BANK, SPLITS, inputs, require, summarize
from echomind.intent.patterns import declined_handoff
from echomind.intent.recognizer import IntentRecognizer
from echomind.intent.support import IntentSupport, K, Vote, eligible, normalize


def variants(message, initial, bank):
    """Only the neighbor rule changes. All variants keep the same consent gates."""
    vector = np.asarray(bank.encoder([normalize(message)])[0], dtype=np.float32)
    similarities = np.einsum("ij,j->i", bank.vectors, vector)
    top = np.argsort(-similarities, kind="stable")[:K]
    best = float(similarities[top[0]])
    labels = bank.labels[top].tolist()
    counts = Counter(labels)
    name, count = counts.most_common(1)[0]
    votes = (
        Vote(labels[0], 1.0, best),
        Vote(name, count / K, best),
        bank.vote(message),
    )
    return tuple(vote.resolve(message, initial) for vote in votes)


def analyze(data, cases, bank):
    reviewed = IntentRecognizer("", intent_strategy="retrieval", client=None)
    templates = {m for group in reviewed._templates.values() for m in group}
    records = {name: [] for name in cases}
    for name, group in cases.items():
        part = data["splits"][name]
        for case, row in zip(group, part["rows"], strict=True):
            initial, final, _, _, failed, _, status = row
            text = case.message
            predicted = (initial,) * 3
            if (
                status == "completed"
                and not failed
                and not (case.context or {}).get("history")
                and text not in templates
                and not declined_handoff(text)
                and eligible(text, initial)
            ):
                predicted = variants(text, initial, bank)
            records[name].append((case.expected_intent, initial, final, *predicted))
    records["primary"] = [r for name in SPLITS for r in records[name]]
    output = {}
    for name, rows in records.items():
        gold, before, live, *ablation = map(list, zip(*rows, strict=True))
        output[name] = {
            arm: score(gold, labels)
            | paired(gold, before, labels)
            | {"disagree_with_live": sum(a != b for a, b in zip(labels, live, strict=True))}
            for arm, labels in zip(
                ("nearest", "uniform", "weighted", "live"), [*ablation, live], strict=True
            )
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    parser.add_argument("--bank", type=Path, default=BANK)
    args = parser.parse_args()
    data = json.loads(args.report.read_bytes())
    require(data["results"] == summarize(data, check_splits=True), "Inconsistent report")
    results = analyze(data, inputs(), IntentSupport.load(args.bank))
    for name, group in results.items():
        print(
            name,
            {
                k: [v["correct"], v["corrected"], v["regressed"], v["disagree_with_live"]]
                for k, v in group.items()
            },
        )
