"""Explain top-hit changes without loading the corpus or making provider requests."""

import argparse
import json
from collections import Counter

from evaluation import rag_revision as revision
from evaluation.intent_boundary_benchmark import require


def count_changes(rows):
    """Count questions with a relevant document anywhere, separately from mean Recall@10."""
    counts = Counter()
    for _, gold, results in rows:
        before, after = results["before"], results["after"]
        old, new = (
            next((i for i, d in enumerate(ids, 1) if d in gold), None) for ids in (before, after)
        )
        if old == 1 and new != 1:
            counts["demoted" if new else "lost_from_first"] += 1
        elif new == 1 and old != 1:
            counts["promoted" if old else "new_at_first"] += 1
        if old is None and new is not None:
            counts["new_in_ten"] += 1
        if old is not None and new is None:
            counts["lost_from_ten"] += 1
        for name, ids in (("before", before), ("after", after)):
            counts[name + "_empty"] += not ids
        delta = len(set(after) & set(gold)) - len(set(before) & set(gold))
        if delta:
            counts["more_positives" if delta > 0 else "fewer_positives"] += 1
    return counts


def stress_checks(name, rows):
    """Separate changes in the historical baseline from changes in the new ranker."""
    previous = revision.read_reference(name)
    historical = []
    for current, old in zip(rows, previous["rows"], strict=True):
        require(current[:2] == old[:2], "Changed historical judgments")
        qid, gold, rankings = current
        historical.append((qid, gold, rankings | {"before": old[2]["after"]}))
    result = revision.stats(historical)
    print(name, "historical V3", result["changes"], result["paired"])
    for multiple in (False, True):
        sample = [row for row in rows if (len(row[1]) > 1) == multiple]
        if sample:
            result = revision.stats(sample)
            recall = [result["metrics"][arm]["recall@10"] for arm in revision.ARMS]
            label = "multiple" if multiple else "single"
            print(name, label, len(sample), result["changes"], "recall@10", recall)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=revision.PROFILES)
    p.add_argument(
        "--stress-checks", action="store_true", help="Compare historical and same-run V3"
    )
    args = p.parse_args()
    for name in [args.dataset] if args.dataset else revision.PROFILES:
        data = json.loads((revision.ARCHIVE / f"{name}.json").read_bytes())
        result = revision.verify(data)
        if args.stress_checks:
            stress_checks(name, data["rows"])
        for subset, summary in result.items():
            rows = data["rows"]
            if subset == "held_out":
                pilot = revision.pilot_ids(rows)
                rows = [r for r in rows if r[0] not in pilot]
            counts = count_changes(rows)
            require(
                counts["promoted"] + counts["new_at_first"] == summary["changes"]["corrected"]
                and counts["demoted"] + counts["lost_from_first"]
                == summary["changes"]["regressed"],
                "First-hit accounting failed",
            )
            print(name, subset, dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
