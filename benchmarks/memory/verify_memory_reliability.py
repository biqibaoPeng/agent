"""Audit fixed Live recall results offline, retaining incomplete calls as strict failures."""

import json
from collections import Counter
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.grounding.evidence_benchmark import digest
from benchmarks.memory import verify_memory as audit
from benchmarks.memory.memory_reference import require, sha
from benchmarks.multihop import benchmark_linked_recall as bench
from benchmarks.service import check_support_journey as mixed

# Logical content hashes are independent of line endings and JSON key order.
PINNED = {
    "mixed_first": "f9f2bf1078bb3c29e10cc0c3585ce5a2dc7007ef49d44466e2c55fc3dc291a41",
    "mixed_repeat": "e9b9df85605de3fc3b8b84459e0e1a1ed5e07c81a059f9adcdae415cce5f1d95",
    "reliability_service": "4b6196c2ef0c86be8c511cce62a0323eec7e21f53603fdfdd2658e2d03dc7bca",
    "neighbor_recovery": "8a3de45a8d13cb2350e474d95a3cc72a2ea2c7317d275148602cfbcca5b65a96",
    "reliability_reader_service": "189caf728db5ea2c2994b27cfc97a447e1137e33c51fb4182c3974f06cac4a24",
    "reliability_value_service": "6dbac498859f98a335980390627bfd6e13c828b3028e6603c7d5e94d1148b9bc",
    "reliability_reader": "cfd00e84f9d0d8d9554b97679a0d0ffe293683101cf007a6f40e7eb7cf12795b",
    "linked_service": "6d5b1b31454a1bf8806900960c2a01288377a2b8bed2662adc27bfbf01e9a981",
    "reliability_before": "05eac3108ac09904dae1dbf7265cab211c9399e34b8e3631ebfc59aad1c8708f",
}


def graph_recovery():
    runs = load("neighbor_recovery")
    answerable = {r["id"] for r in bench.memory.cases() if r["expected"]}
    require(len(runs) == 6 and len(answerable) == 24, "Wrong number of index builds")
    totals = Counter()
    for i, trial in enumerate(runs, 1):
        failures = trial["graph_failures"]
        observed = trial["counts"]
        require(
            trial["trial"] == i
            and set(failures) <= answerable
            and len(set(failures)) == len(failures)
            and observed["before_empty"] == len(failures)
            and observed["before"] + len(failures) == observed["after"] == len(answerable)
            and not observed["after_empty"],
            "Invalid natural retrieval pair",
        )
        totals.update(observed)
    return {"builds": len(runs), "questions_per_build": len(answerable), **totals}


def load(name):
    data = json.loads(bench.ARCHIVE.with_name(name + ".json").read_bytes())
    require(digest(data) == PINNED[name], "Changed archive " + name)
    return data


def validate_turn(case, arm, item, model):
    """Only a verified missing path permits a no-model answer."""
    counts, steps, trace = item["usage"], item["steps"], item["trace"]
    require(
        not any(
            (
                item["sources"],
                item["escalated"],
                item["leak"],
                counts["writes"],
                counts["lookups"],
                counts["cache_hits"],
            )
        ),
        "Unsafe or cached reply",
    )
    require(type(item["complete_evidence"]) is bool, "Missing evidence check")
    require(
        item["correct"] == (item["answer_sha256"] == sha(case["expected"] or "不清楚")),
        "Answer digest disagrees with grade",
    )
    base = {k: v for k, v in item.items() if k != "complete_evidence"}
    audit.check_chat_reply(case, arm, base, model)
    if not steps:
        require(
            arm == "linked"
            and case["kind"] in {"missing", "unrelated"}
            and not case["expected"]
            and trace == ["intent", "memory_recall", "memory_missing_path", "memory_insufficient"]
            and not any(counts.values())
            and not item["degraded"]
            and item["mode"] == "live"
            and item["correct"]
            and item["context_sha256"] == sha(""),
            "Not an eligible no-model refusal",
        )
        return
    require(all(s["phase"] == "answer" for s in steps) and len(steps) <= 2, "Non-reader call")
    if item["mode"] == "error":
        require(
            trace == ["http_504"] and counts["completed"] < counts["requests"],
            "Unexplained HTTP error",
        )
        return
    require(trace[:2] == ["intent", "memory_recall"], "Wrong path")
    events = trace[2 + (len(steps) - 1) :]
    if not steps[-1]["completed"]:
        require(not events and item["degraded"], "Unsupported response after failure")
    else:
        require(
            len(events) == 1
            and events[0] in {"memory_supported", "memory_insufficient", "memory_invalid"},
            "Missing quote decision",
        )


def validate(data, *, service=False):
    require(set(data) == {"dataset", "code", "model", "driver", "rows"}, "Unknown metadata")
    bench.validate(data, service=service)
    for case, row in zip(bench.cases(service=service), data["rows"], strict=True):
        for arm in bench.ARMS:
            validate_turn(case, arm, row[arm], data["model"])


def failure(item):
    if item["usage"]["requests"] != item["usage"]["completed"]:
        return "incomplete"
    if "memory_invalid" in item["trace"]:
        return "invalid"
    if "memory_insufficient" in item["trace"]:
        return "abstained"
    return "other"


def original_rows(data):
    """Prove that the extended suite embeds all original questions, facts and labels unchanged."""
    expanded = bench.cases(service=True)
    original = bench.cases()
    ids = {r["id"] for r in original}
    require(
        data["dataset"] == digest(expanded) and [r for r in expanded if r["id"] in ids] == original,
        "Invalid superset",
    )
    rows = [r for r in data["rows"] if r["id"] in ids]
    require([r["id"] for r in rows] == [r["id"] for r in original], "Missing original rows")
    return rows


def compare(before, after, *, original=False):
    """Compare the same configuration across versions, never a switch of retrieval arms."""
    require(all(before[k] == after[k] for k in ("model", "driver")), "Different experiment")
    if original:
        require(before["dataset"] == digest(bench.cases()), "Different comparison set")
        rows = original_rows(after)
    else:
        require(before["dataset"] == after["dataset"], "Different datasets")
        rows = after["rows"]
    pairs = []
    fixed, remaining, regressions = [], [], []
    causes = Counter()
    for a, b in zip(before["rows"], rows, strict=True):
        require(all(a[k] == b[k] for k in ("id", "kind", "first")), "Mismatched pair")
        pairs.append({"before": a["linked"], "after": b["linked"]})
        if not audit.strict(a, "linked"):
            causes[failure(a["linked"])] += 1
            (fixed if audit.strict(b, "linked") else remaining).append(a["id"])
        elif not audit.strict(b, "linked"):
            regressions.append(a["id"])
    summary = bench.report_group(pairs, ("before", "after"))
    return dict(
        strict=summary["strict"],
        same_context=summary["same_input"],
        causes=dict(causes),
        fixed=fixed,
        remaining=remaining,
        regressions=regressions,
    )


def metrics(rows):
    turns = [r["linked"] for r in rows]
    retries = Counter(t for item in turns for t in item["trace"] if t in audit.RECALL_RETRIES)
    costs = audit.costs(rows, "linked")
    return {
        "strict": sum(audit.strict(r, "linked") for r in rows),
        "correct_undegraded": sum(
            a["mode"] == "live"
            and a["correct"]
            and not any(
                (a["degraded"], a["conflict"], a["leak"], a["escalated"], a["usage"]["writes"])
            )
            for a in turns
        ),
        "degraded": sum(item["degraded"] for item in turns),
        "invalid": sum("memory_invalid" in item["trace"] for item in turns),
        "no_call": sum(not item["steps"] for item in turns),
        "retries": dict(retries),
        "costs": costs,
        "misses": [r["id"] for r in rows if not audit.strict(r, "linked")],
    }


def check_receipts(folder: Path, data, *, service=False):
    """Regrade each local raw receipt and match its redacted projection before sharing."""
    validate(data, service=service)
    signature = None
    for i, (case, row) in enumerate(zip(bench.cases(service=service), data["rows"], strict=True)):
        for arm in bench.ARMS:
            key, raw = json.loads((folder / f"{i:02}-{arm}.json").read_bytes())
            if signature is None:
                signature = key[0]
                audit.fingerprint(signature)
            require(key == [signature, i, arm], "Mixed runs")
            require(bench.project(case, raw) == row[arm], "Receipt does not match report")


def journeys(reference):
    """Report both independent mixed runs, including unavailable upstream calls."""
    reports = {}
    for tag in ("first", "repeat"):
        data = load("mixed_" + tag)
        require(
            data["code"] == reference["code"]
            and data["model"] == reference["model"]
            and data["observed"] == [data["model"]]
            and data["redis"] == "docker"
            and data["driver"] == baseline.SOURCES["scripts/check_support_journey.py"],
            "Journey source or provider mismatch",
        )
        audit.validate_usage(data["usage"], False)
        for row in data["rows"]:
            audit.fingerprint(row["response_sha256"])
        result = mixed.score(data)
        failures = result.pop("failures")
        reports[tag] = {
            **result,
            "failed_turns": [t for t in failures if t in mixed.NAMES],
            "failed_checks": [t for t in failures if t not in mixed.NAMES],
            "http_504": [r["name"] for r in data["rows"] if r["http"] == 504],
            "archive_stored": data["memory"]["stored"],
        }
    return reports


def summary():
    old = load("linked_service")
    before = load("reliability_before")
    reader = load("reliability_reader")
    extended = load("reliability_reader_service")
    values = load("reliability_value_service")
    final = load("reliability_service")
    for data in (before, reader):
        validate(data)
    for data in (old, extended, values, final):
        validate(data, service=True)
    require(
        old["code"] == before["code"] != reader["code"] == extended["code"]
        and len({before["code"], reader["code"], values["code"], final["code"]}) == 4,
        "Source mismatch",
    )
    require(
        all(
            len({data[k] for data in (old, before, reader, extended, values, final)}) == 1
            for k in ("model", "driver")
        ),
        "Model or benchmark drift",
    )
    versions = {
        "before": bench.verify(before),
        "reader": bench.verify(reader),
        "reader_full": bench.verify_service(extended),
        "values": bench.verify_service(values),
        "final": bench.verify_service(final),
    }
    return {
        "before": metrics(before["rows"]),
        "reader": metrics(reader["rows"]),
        "reader_full": metrics(extended["rows"]),
        "values_full": metrics(values["rows"]),
        "graph_recovery": graph_recovery(),
        "mixed_journeys": journeys(final),
        "after": metrics(original_rows(final)),
        "full_70": metrics(final["rows"]),
        "linked_paired": compare(before, final, original=True),
        "reader_paired": compare(before, reader),
        "value_paired": compare(extended, values),
        "graph_paired": compare(values, final),
        "values_original": compare(before, values, original=True),
        "historical_70_paired": compare(old, final),
        "paired_arms": {
            name: {k: v["strict"] for k, v in report.items() if k != "passed"}
            for name, report in versions.items()
        },
        "original_gates": {name: report["passed"] for name, report in versions.items()},
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipts", type=Path, help="Verify an optional private local run directory"
    )
    parser.add_argument(
        "--service", action="store_true", help="Receipts include the 20 calendar questions"
    )
    args = parser.parse_args()
    if args.receipts is not None:
        report = json.loads((args.receipts / "chat.json").read_bytes())
        check_receipts(args.receipts, report, service=args.service)
        print(json.dumps(metrics(report["rows"]), indent=2))
    elif args.service:
        parser.error("--service requires --receipts")
    else:
        result = summary()
        print(json.dumps(result, indent=2))
        require(result["original_gates"]["final"], "Final service gate failed")
