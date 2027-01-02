"""Recompute paired live intent scores and check request accounting without any API key."""

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmarks.intent.dynamic_label_benchmark import ROOT, digest, load_dataset, paired, score
from benchmarks.intent.live_intent_benchmark import (
    ARMS,
    COMPARISONS,
    COUNTERS,
    SPLITS,
    recheck_plan,
    report_id,
)
from echomind.intent.models import IntentCategory

DEFAULT_DIR = ROOT / "docs/evidence/intent_live"
LABELS = {label.value for label in IntentCategory}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_usage(name, usage, calls):
    for row in calls:
        check(
            all(isinstance(s, str) and type(t) is int and t >= 0 for s, t in row),
            f"{name}: invalid timing",
        )
    check(all(type(usage[k]) is int and usage[k] >= 0 for k in COUNTERS), f"{name}: usage")
    check(usage["requests"] == sum(map(len, calls)), f"{name}: physical calls")
    completed = sum(s == "completed" for row in calls for s, _ in row)
    check(usage["reported_requests"] <= completed == usage["completed"], f"{name}: completed")


def verify(report, *, check_splits=False):
    name, gold = report["dataset"], report["gold"]
    n = len(gold)
    check(n > 0 and n == report["samples"] == report["full_test_size"], f"{name}: partial split")
    check(set(gold) <= LABELS and not report["support_size"], f"{name}: wrong labels or support")
    check(report["provider"] == "openai" and not report.get("blocked"), f"{name}: invalid run")
    if check_splits:
        cases, _, meta = load_dataset(name, False)
        check(digest(cases) == report["test_sha256"], f"{name}: changed inputs")
        check([case.expected_intent for case in cases] == gold, f"{name}: changed answers")
        check(all(report[k] == v for k, v in meta.items()), f"{name}: changed split metadata")

    systems, calls, ids = report["systems"], report["calls"], report["call_map"]
    check(set(systems) == set(ids) == set(ARMS), f"{name}: missing strategy")
    check(len(calls) == n, f"{name}: missing request data")
    for arm, result in systems.items():
        tag = f"{name}/{arm}"
        pred, labels = result["predictions"], result["model_labels"]
        check(len(labels) == len(ids[arm]) == len(pred) == n, f"{tag}: wrong length")
        check(set(pred) <= LABELS and set(labels) <= LABELS | {None, "failed"}, f"{tag}: label")
        for k, v in score(gold, pred).items():
            check(result[k] == v, f"{tag}: inconsistent {k}")
        failures = [i for i, label in enumerate(labels) if label == "failed"]
        check(failures == result["classification_failed_indices"], f"{tag}: failed indices")
        check(sum(map(len, ids[arm])) == result["logical_calls"], f"{tag}: logical calls")
        check(ids[arm].count([]) == result["rule_only"], f"{tag}: rules")
        stats = Counter(result["stats"])
        check(all(type(x) is int and x >= 0 for x in stats.values()), f"{tag}: invalid stats")
        if arm == "dynamic":
            attempts = stats["refinement_attempts"]
            check(
                attempts
                == sum(stats[f"refinement_{k}"] for k in ("successes", "fallbacks", "unchanged")),
                f"{tag}: refinements",
            )
            check(
                attempts + stats["refinement_skipped"] == n - result["rule_only"],
                f"{tag}: refinement gate",
            )
            check(
                result["logical_calls"] == n - result["rule_only"] + attempts,
                f"{tag}: refinement calls",
            )
        for i, seq in enumerate(ids[arm]):
            check(len(seq) <= (2 if arm == "dynamic" else 1), f"{tag}: unexpected calls")
            check(bool(seq) == (labels[i] is not None), f"{tag}: model path")
            check(all(type(k) is int and 0 <= k < len(calls[i]) for k in seq), f"{tag}: call id")
            if seq and calls[i][seq[-1]][0] != "completed":
                check(labels[i] == "failed", f"{tag}: provider failure omitted")
    for i, row in enumerate(calls):
        used = {k for a in ARMS for k in ids[a][i]}
        check(used == set(range(len(row))), f"{name}: unreferenced call")
        check(
            ids["adaptive"][i] in (ids["static"][i], ids["retrieval"][i]),
            f"{name}: adaptive made an unexpected request",
        )
        same = "static" if ids["adaptive"][i] == ids["static"][i] else "retrieval"
        for field in ("model_labels", "predictions"):
            check(
                systems["adaptive"][field][i] == systems[same][field][i],
                f"{name}: inconsistent adaptive branch",
            )
    usage = report["usage"]
    verify_usage(name, usage, calls)
    check(usage["completed"] or not usage["requests"], f"{name}: no live responses")
    for a, b in COMPARISONS:
        delta = paired(gold, systems[a]["predictions"], systems[b]["predictions"])
        check(report["changes"][f"{a}_to_{b}"] == delta, f"{name}: paired differences")


def load_reports(directory=DEFAULT_DIR, *, check_splits=False):
    reports = {}
    conditions = set()
    for name in SPLITS:
        report = json.loads((directory / f"{name}.json").read_text(encoding="utf8"))
        check(report["dataset"] == name, f"{name}: wrong file")
        verify(report, check_splits=check_splits)
        conditions.add((report["model"], report["endpoint_sha256"], report["recognizer_sha256"]))
        reports[name] = report
    check(len(conditions) == 1, "inconsistent model, endpoint or code")
    return reports


def aggregate(reports):
    reports = list(reports)
    gold = [label for d in reports for label in d["gold"]]
    predictions = {
        arm: [p for d in reports for p in d["systems"][arm]["predictions"]] for arm in ARMS
    }
    return {
        "samples": len(gold),
        "systems": {a: score(gold, p) for a, p in predictions.items()},
        "changes": {
            f"{a}_to_{b}": paired(gold, predictions[a], predictions[b]) for a, b in COMPARISONS
        },
        "usage": {k: sum(d["usage"][k] for d in reports) for k in COUNTERS},
    }


def common_cases(reports, before, after):
    """Sensitivity check only. Keep rule-only cases and exclude failures on either side."""
    gold, left, right = [], [], []
    for d in reports:
        failed = recheck_plan(d)
        for i, label in enumerate(d["gold"]):
            if {before, after}.intersection(failed.get(str(i), [])):
                continue
            gold.append(label)
            left.append(d["systems"][before]["predictions"][i])
            right.append(d["systems"][after]["predictions"][i])
    if not gold:
        return {"samples": 0}
    return {
        "samples": len(gold),
        before: score(gold, left),
        after: score(gold, right),
        "change": paired(gold, left, right),
    }


def verify_recheck(report, retry):
    """Verify the retry plan independently of correctness. Never modify first-pass labels."""
    name = report["dataset"]
    plan = recheck_plan(report)
    check(retry["source"] == report_id(report), f"{name}: wrong recheck source")
    check(set(plan) == set(retry["rows"]), f"{name}: wrong recheck cases")
    verify_usage(name, retry["usage"], [r["calls"] for r in retry["rows"].values()])
    counts = {a: Counter() for a in ARMS}
    for key, expected in plan.items():
        row = retry["rows"][key]
        calls, arms = row["calls"], row["arms"]
        check(set(expected) == set(arms), f"{name}: wrong recheck strategies")
        used = set()
        for a, output in arms.items():
            ids = output["calls"]
            check(1 <= len(ids) <= (2 if a == "dynamic" else 1), f"{name}: recheck calls")
            check(all(type(k) is int and 0 <= k < len(calls) for k in ids), f"{name}: retry id")
            used.update(ids)
            label, pred = output["model_label"], output["prediction"]
            check(label in LABELS | {"failed"} and pred in LABELS, f"{name}: recheck labels")
            check(output["failed"] == (label == "failed"), f"{name}: recheck failed flag")
            check(calls[ids[-1]][0] == "completed" or output["failed"], f"{name}: failed retry")
            i = int(key)
            truth = report["gold"][i]
            before = report["systems"][a]["predictions"][i]
            counts[a]["affected"] += 1
            counts[a]["completed_and_parsed"] += not output["failed"] and all(
                calls[k][0] == "completed" for k in ids
            )
            counts[a]["before_correct"] += truth == before
            counts[a]["recheck_correct"] += truth == pred
            counts[a]["corrected"] += truth != before and truth == pred
            counts[a]["regressed"] += truth == before and truth != pred
        check(used == set(range(len(calls))), f"{name}: unreferenced retry")
    return counts


def recheck_summary(reports, directory):
    result = {"samples": 0, "usage": Counter(), "systems": {a: Counter() for a in ARMS}}
    for name, report in reports.items():
        if not recheck_plan(report):
            continue
        retry = json.loads((directory / f"{name}.recheck.json").read_text(encoding="utf8"))
        counts = verify_recheck(report, retry)
        result["samples"] += len(retry["rows"])
        result["usage"].update(retry["usage"])
        for a in ARMS:
            result["systems"][a].update(counts[a])
    return result


def diagnostics(reports, arm="adaptive"):
    """Explain the final decision, keeping rule-only and failed classifications separate."""
    counts = Counter()
    confusion = Counter()
    classes = {}
    for d in reports:
        system = d["systems"][arm]
        for gold, raw, pred in zip(
            d["gold"], system["model_labels"], system["predictions"], strict=True
        ):
            if pred != gold:
                confusion[gold, pred] += 1
            row = classes.setdefault(gold, Counter())
            row["total"] += 1
            row["correct"] += pred == gold
            if raw is None:
                counts["rule_only"] += 1
                counts["rules_correct"] += pred == gold
            elif raw == "failed":
                counts["failed"] += 1
                counts["fallback_correct"] += pred == gold
            else:
                counts["parsed"] += 1
                counts["raw_correct"] += raw == gold
                counts["fusion_corrected"] += raw != gold and pred == gold
                counts["fusion_regressed"] += raw == gold and pred != gold
    return {
        "decisions": counts,
        "by_class": classes,
        "confusions": [
            {"gold": g, "predicted": p, "count": n} for (g, p), n in confusion.most_common()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument(
        "--check-splits", action="store_true", help="Also require public test files"
    )
    parser.add_argument("--details", choices=ARMS, help="Show error counts and the fusion effect")
    parser.add_argument("--rechecks", action="store_true", help="Verify separate failure retests")
    args = parser.parse_args()
    reports = load_reports(args.directory, check_splits=args.check_splits)
    total = aggregate(list(reports.values()))
    public = aggregate(d for d in reports.values() if d.get("revision"))
    internal = aggregate(d for d in reports.values() if not d.get("revision"))
    print("Accuracy / Macro-F1")
    for name, d in [
        *reports.items(),
        ("public", public),
        ("internal", internal),
        ("pooled", total),
    ]:
        values = "  ".join(
            f"{a}={r['accuracy']:.2%}/{r['macro_f1']:.2%}" for a, r in d["systems"].items()
        )
        print(f"{name} n={d['samples']}  {values}")
    print(json.dumps({"public": public["changes"], "pooled": total["changes"]}, indent=2))
    print(total["usage"])
    if args.details:
        print(json.dumps(diagnostics(reports.values(), args.details), indent=2))
    if args.rechecks:
        print(json.dumps(recheck_summary(reports, args.directory), indent=2))
        for a, b in COMPARISONS:
            clean = common_cases(reports.values(), a, b)
            print(f"common {a} -> {b} n={clean['samples']}", clean.get("change"))


if __name__ == "__main__":
    main()
