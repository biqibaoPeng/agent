"""Paired intent uncertainty and class mix from the text-free Live archive."""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np

from benchmarks.intent import intent_revision as revision
from benchmarks.intent.intent_boundary_benchmark import describe, require


def intervals(cases, *, draws=10_000, seed=20261230):
    """Bootstrap complete before/after pairs within each fixed gold class."""
    counts = Counter(cases)
    require(bool(counts) and draws > 0, "No cases or draws")
    labels = sorted({g for g, _, _ in counts})
    rng = np.random.default_rng(seed)
    # A multinomial over identical (gold, before, after) outcomes is sampling
    # with replacement. Sampling arms independently would lose the pairing.
    observed = np.asarray(list(counts.values()))
    triples = np.asarray(list(counts))
    resampled = np.empty((draws, len(counts)), dtype=np.int64)
    membership = triples[:, :1] == labels
    support = observed @ membership
    for i, total in enumerate(support):
        mask = membership[:, i]
        resampled[:, mask] = rng.multinomial(total, observed[mask] / total, size=draws)

    def scores(pred):
        assigned = triples[:, pred, None] == labels
        tp = resampled @ (assigned & membership)
        accuracy = tp.sum(axis=1) / observed.sum()
        f1 = (2 * tp / (support + resampled @ assigned)).mean(axis=1)
        return np.column_stack((accuracy, f1))

    delta = scores(2) - scores(1)
    bounds = np.quantile(100 * delta, [0.025, 0.975], axis=0)
    return dict(zip(("accuracy_pp", "macro_f1_pp"), bounds.T.round(4).tolist(), strict=True))


def explain_changes(data):
    """Replay only the boundary decision on changed rows, conditional on the V3 label."""
    from echomind.intent.contrast import contrast_text, read_only_topic
    from echomind.intent.support import IntentSupport, normalize

    require(all(data[k] == v for k, v in revision.sources().items()), "Changed routing code")
    require(
        hashlib.sha256(revision.v3.BANK.read_bytes()).hexdigest() == data["bank"],
        "Unexpected vector bank",
    )
    bank = IntentSupport.load(revision.v3.BANK, contrast=True)
    for key, group in revision.inputs().items():
        part = data["splits"][key]
        require(revision.split_info(group)["digest"] == part["digest"], "Changed questions")
        topics = Counter()
        masked = different = 0
        for case, row in zip(group, part["rows"], strict=True):
            before, after = row[:2]
            if before == after:
                continue
            message = case.message
            if read_only_topic(message, before) == after:
                topics["read_only"] += 1
                continue
            original = normalize(message)
            general = normalize(contrast_text(message.casefold()))
            pair = [original] if original == general else [original, general]
            vectors = np.asarray(bank.encoder(pair), dtype=np.float32)
            match = bank.contrasts.match(vectors[-1])
            text = " ".join(message.casefold().split())
            require(match.resolve(text, before) == after, "Decision could not be explained")
            topics[match.topic] += 1
            if len(pair) == 2:
                masked += 1
                raw = bank.contrasts.match(vectors[0])
                different += raw.resolve(text, before) != after
        if topics:
            print(key, dict(topics), "masked", masked, "different without masking", different)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--explain-changes", action="store_true", help="Requires public data, bank and MiniLM"
    )
    args = parser.parse_args()
    data = json.loads(revision.ARCHIVE.read_bytes())
    require(revision.summarize(data) == data["results"], "Archive mismatch")
    parts = data["splits"]
    for name, splits in (
        ("primary", revision.SPLITS),
        (revision.v3.TRANSFER, [revision.v3.TRANSFER]),
        (revision.ADDITIONAL, [revision.ADDITIONAL]),
    ):
        pairs = [
            (g, row)
            for key in splits
            for g, row in zip(parts[key]["gold"], parts[key]["rows"], strict=True)
        ]
        cases = [(g, r[0], r[1]) for g, r in pairs]
        print(name, len(cases), "stratified 95% CI", intervals(cases))
        print("gold counts", dict(sorted(Counter(g for g, _ in pairs).items())))
        print("changed (gold, before, after)", Counter(t for t in cases if t[1] != t[2]))
        kept = [(g, r) for g, r in pairs if not r[4] and not r[5]]
        if len(kept) < len(pairs):
            result = describe([r for _, r in kept], [g for g, _ in kept])
            print("excluding failures", len(kept), result["paired"])
    if args.explain_changes:
        explain_changes(data)


if __name__ == "__main__":
    main()
