"""Explain top-hit changes without loading the corpus or making provider requests."""

import argparse
import json
from collections import Counter

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.retrieval import catalog_live, retrieval_quality
from benchmarks.retrieval import rag_revision as revision

INITIAL_LIVE = catalog_live.ARCHIVE.with_name("catalog_initial.json")
INITIAL_SHA = "724a2b264ce39757931012f1c6ec29cec975fdd60ca6ec6762dfb13fd3ce2767"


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


def catalog_sensitivity(data, *, initial=False):
    """Retain both arms in the primary report, remove entire unhealthy pairs here."""
    if initial:
        require(
            file_hash(INITIAL_LIVE) == INITIAL_SHA
            and data == json.loads(INITIAL_LIVE.read_bytes()),
            "Changed initial catalog comparison",
        )
    from benchmarks.archives.verify_v6_archive import catalog_summary

    measured = catalog_live.summarize(data) if initial else catalog_summary(data)
    require(data["summary"] == measured, "Changed Live catalog measurements")
    reference = catalog_live.reference(data["sample"])
    healthy, scored, excluded = [], [], []
    for entry, (qid, gold) in zip(data["rows"], reference, strict=True):
        arms = entry["arms"]
        if any(
            not obs["ok"]
            or obs["failed_branches"]
            or (len(obs["docs"]) > 1 and not obs["reranked"])
            or obs["usage"]["requests"] != obs["usage"]["completed"]
            for obs in arms.values()
        ):
            excluded.append(qid)
            continue
        healthy.append(entry)
        scored.append((qid, gold, {k: v["docs"] for k, v in arms.items()}))
    return {
        "excluded": excluded,
        "healthy_pairs": len(healthy),
        "sensitivity": catalog_live.scores(healthy, scored, extended=True) if healthy else None,
    }


def reconcile(rows, summary):
    counts = count_changes(rows)
    require(
        counts["promoted"] + counts["new_at_first"] == summary["changes"]["corrected"]
        and counts["demoted"] + counts["lost_from_first"] == summary["changes"]["regressed"],
        "First-hit accounting failed",
    )
    return dict(sorted(counts.items()))


def main():
    from benchmarks.archives.verify_v6_archive import quality_summary

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=revision.PROFILES)
    p.add_argument("--quality", action="store_true", help="Explain V6 and Live branch failures")
    p.add_argument(
        "--stress-checks", action="store_true", help="Compare historical and same-run V3"
    )
    args = p.parse_args()
    if args.quality and args.stress_checks:
        p.error("--stress-checks compares historical V3/V4 only")
    for name in [args.dataset] if args.dataset else revision.PROFILES:
        if args.quality:
            for run in ("fiqa", "fiqa_existing") if name == "fiqa" else ("ecom",):
                data = json.loads((retrieval_quality.ARCHIVE / f"{run}.json").read_bytes())
                result = quality_summary(data)
                require(result == data["summary"], "Changed V6 retrieval measurements")
                print(run, reconcile(data["rows"], result["full"]))
            if name == "ecom":
                print(
                    "Pilot",
                    catalog_sensitivity(json.loads(INITIAL_LIVE.read_bytes()), initial=True),
                )
                print("Live", catalog_sensitivity(json.loads(catalog_live.ARCHIVE.read_bytes())))
            continue
        data = json.loads((revision.ARCHIVE / f"{name}.json").read_bytes())
        result = revision.verify(data)
        if args.stress_checks:
            stress_checks(name, data["rows"])
        for subset, summary in result.items():
            rows = data["rows"]
            if subset == "held_out":
                pilot = revision.pilot_ids(rows)
                rows = [r for r in rows if r[0] not in pilot]
            print(name, subset, reconcile(rows, summary))


if __name__ == "__main__":
    main()
