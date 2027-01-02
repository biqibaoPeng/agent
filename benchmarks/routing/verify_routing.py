"""Offline verifier for paired Live retrieval routing on frozen synthetic questions."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from math import ceil
from pathlib import Path

from benchmarks.grounding.verify_evidence_benchmark import _decision
from benchmarks.routing.benchmark_routing import ARMS, PHASES, SUITES, cases_for, trial_identity
from benchmarks.shipping.verify_tau_evidence import exact_mcnemar, require
from echomind.config import ROOT

ARCHIVE = ROOT / "docs/evidence/routing"
DIRECT = "retrieval_direct"
COUNT_KEYS = {
    "completed",
    "requests",
    "input_tokens",
    "output_tokens",
    "reported_requests",
    "cache_hits",
    "lookups",
    "writes",
}


def passed(row, arm):
    return _decision(row[arm], public=False, negative=row["abstain"])


def check_item(arm, item, case):
    require(
        set(item)
        == {
            "sources",
            "degraded",
            "escalated",
            "trace",
            "agents",
            "intent",
            "fact",
            "expected_source",
            "abstained",
            "latency_ms",
            "answer_sha256",
            "mode",
            "usage",
            "failures",
            "response_models",
            "steps",
        },
        "Unknown or unredacted reply fields",
    )
    require(re.fullmatch("[0-9a-f]{64}", item["answer_sha256"]), "Missing answer digest")
    require(item["mode"] in {"live", "error"}, "Demo response in Live report")
    for flag in ("fact", "expected_source", "abstained", "degraded", "escalated"):
        require(type(item[flag]) is bool, "Wrong label type")
    require(item["mode"] == "live" or item["degraded"], "Unmarked HTTP error")
    require(type(item["latency_ms"]) is int and item["latency_ms"] >= 0, "Bad timing")
    require(isinstance(item["sources"], list), "Invalid sources")
    require(
        item["expected_source"] == bool(case["title"] and case["title"] in item["sources"]),
        "Wrong source mark",
    )
    require(not item["fact"] or bool(case["pattern"]), "Positive mark without label")
    usage = item["usage"]
    require(set(usage) == COUNT_KEYS, "Missing cost fields")
    require(all(type(v) is int and v >= 0 for v in usage.values()), "Invalid cost")
    require(
        usage["requests"] >= usage["completed"] >= usage["reported_requests"], "Impossible usage"
    )
    require(usage["cache_hits"] == 0, "Not a cold lookup")
    steps = item["steps"]
    require(len(steps) == usage["requests"], "Missing request durations")
    for step in steps:
        require(
            set(step) == {"phase", "ms", "completed"}
            and step["phase"] in {*PHASES.values(), "other"}
            and type(step["ms"]) is int
            and step["ms"] >= 0
            and type(step["completed"]) is bool,
            "Invalid phase",
        )
    require(sum(s["completed"] for s in steps) == usage["completed"], "Inconsistent phase totals")
    failed = item["failures"]
    require(all(type(n) is int and n > 0 for n in failed.values()), "Invalid failures")
    require(sum(failed.values()) <= usage["requests"] - usage["completed"], "Wrong failure count")
    trace = item["trace"]
    require(isinstance(trace, list) and all(isinstance(v, str) for v in trace), "Invalid trace")
    # Each measured FAQ is a fresh identity. A successful HTTP response cannot
    # have reused an existing ticket from a prior question.
    if item["mode"] == "live":
        require(
            trace.count("create_ticket") == usage["writes"] == int(item["escalated"]),
            "Unaccounted ticket write",
        )
    if "answer_unavailable" in trace:
        require(
            arm == "adaptive"
            and item["mode"] == "live"
            and trace.count("answer_unavailable") == 1
            and item["degraded"]
            and not item["escalated"]
            and not usage["writes"]
            and not item["agents"]
            and not item["sources"]
            and not any(v.startswith("evidence_") for v in trace),
            "Invalid no-answer fallback",
        )
    if item["mode"] == "error":
        require(
            not item["agents"]
            and not item["sources"]
            and not item["escalated"]
            and len(trace) == 1
            and re.fullmatch(r"http_[45]\d{2}", trace[0]),
            "Unexpected HTTP failure projection",
        )
    if "retrieval_provider_fallback" in trace:
        require(
            arm == "adaptive"
            and item["degraded"]
            and trace.count("retrieval_provider_fallback") == 1
            and DIRECT not in trace
            and "rerank" not in trace
            and not any(event.startswith("retrieval_budget_") for event in trace)
            and not any(step["phase"] in {"rewrite", "rank"} for step in steps),
            "Unexpected generation during provider fallback",
        )
    budget = [v for v in trace if v.startswith("retrieval_budget_")]
    if budget:
        require(
            set(budget) <= {"retrieval_budget_" + k for k in ("intent", "rewrite", "rerank")}
            and len(set(budget)) == len(budget)
            and arm == "adaptive"
            and item["degraded"]
            and DIRECT not in trace,
            "Hidden or invalid budget fallback",
        )
        for event, phase in (("intent", "intent"), ("rewrite", "rewrite"), ("rerank", "rank")):
            if "retrieval_budget_" + event in budget:
                require(
                    not any(s["phase"] == phase and s["completed"] for s in steps),
                    "Cancelled phase recorded as completed",
                )
        require("rerank" not in trace, "Unexpected rerank after budget fallback")
    events = [v for v in trace if v.startswith("evidence_")]
    require(len(events) <= 1, "Conflicting evidence events")
    if events:
        require(
            events[0] in {"evidence_supported", "evidence_insufficient", "evidence_invalid"},
            "Unknown evidence event",
        )
        require(
            (events[0] == "evidence_supported") == bool(item["sources"]),
            "Evidence event and sources disagree",
        )
        require(events[0] != "evidence_invalid" or item["degraded"], "Unmarked invalid evidence")
    if DIRECT in trace:
        require(not any(s["phase"] in {"rewrite", "rank"} for s in steps), "Billed shortcut")
        require(arm == "adaptive" and trace.count(DIRECT) == 1, "Impossible direct route")
        require(
            "knowledge_search" in trace
            and "rerank" not in trace
            and "shipping_guidance" not in trace
            and usage["lookups"] == 1,
            "Wrong shortcut",
        )
        if not item["degraded"]:
            require(len(item["agents"]) == 1 and events, "Unverified shortcut")
    require(
        all(re.fullmatch(r"[\w./:-]{1,128}", m) for m in item["response_models"]),
        "Malformed model ID",
    )


def metrics(rows, arm):
    results = [r[arm] for r in rows]
    negative = [r for r in rows if r["abstain"]]
    positive = [r for r in rows if not r["abstain"]]
    times = sorted(x["latency_ms"] for x in results)
    totals = Counter()
    for x in results:
        totals.update(x["usage"])
    require(totals["completed"] > 0, "No real completions")
    return {
        "positive": len(positive),
        "negative": len(negative),
        "positive_passed": sum(passed(r, arm) for r in positive),
        "negative_passed": sum(passed(r, arm) for r in negative),
        "positive_fact": sum(r[arm]["fact"] for r in positive),
        "positive_source": sum(r[arm]["expected_source"] for r in positive),
        "negative_declined": sum(r[arm]["abstained"] for r in negative),
        "negative_with_sources": sum(bool(r[arm]["sources"]) for r in negative),
        "degraded": sum(x["degraded"] for x in results),
        "escalated": sum(x["escalated"] for x in results),
        "direct": sum(DIRECT in x["trace"] for x in results),
        "phases": dict(Counter(s["phase"] for x in results for s in x["steps"])),
        "over_45s": sum(t > 45000 for t in times),
        "http_errors": sum(r["mode"] == "error" for r in results),
        "budget_fallbacks": sum(
            any(event.startswith("retrieval_budget_") for event in r["trace"]) for r in results
        ),
        "rerank": sum("rerank" in x["trace"] for x in results),
        "p50_ms": times[ceil(len(times) * 0.5) - 1],
        "p95_ms": times[ceil(len(times) * 0.95) - 1],
        "responses": sorted({m for x in results for m in x["response_models"]}),
        **dict(totals),
        "tokens": totals["input_tokens"] + totals["output_tokens"],
        "incomplete": totals["requests"] - totals["completed"],
    }


def savings_interval(rows, repeats=10000):
    """Paired bootstrap of total calls saved. Resample questions, not API calls."""
    pairs = [(r["full"]["usage"]["requests"], r["adaptive"]["usage"]["requests"]) for r in rows]
    rng = random.Random(42)
    changes = []
    for _ in range(repeats):
        before, after = zip(*rng.choices(pairs, k=len(pairs)))
        if sum(before):
            changes.append(1 - sum(after) / sum(before))
    changes.sort()
    return [changes[ceil(p * len(changes)) - 1] for p in (0.025, 0.975)]


def compare(rows):
    full, adaptive = [metrics(rows, arm) for arm in ARMS]

    def paired(scorer):
        wins, losses = [], []
        for row in rows:
            a, b = (scorer(row, arm) for arm in ARMS)
            if a != b:
                (wins if b > a else losses).append(row["id"])
        return {
            "wins": wins,
            "losses": losses,
            "ties": len(rows) - len(wins) - len(losses),
            "p": exact_mcnemar(len(wins), len(losses)),
        }

    requests = paired(lambda r, a: -r[a]["usage"]["requests"])
    answer = paired(passed)
    quality_ok = (
        all(adaptive[key] >= full[key] - 1 for key in ("positive_passed", "negative_passed"))
        and all(
            adaptive[key] <= full[key]
            for key in ("negative_with_sources", "degraded", "incomplete")
        )
        and not adaptive["writes"]
        and not adaptive["escalated"]
        and adaptive["responses"] == full["responses"]
    )
    return {
        "full": full,
        "adaptive": adaptive,
        "saved_fraction": 1 - adaptive["requests"] / full["requests"],
        "saved_interval": savings_interval(rows),
        "direct_saved": sum(
            r["full"]["usage"]["requests"] - r["adaptive"]["usage"]["requests"]
            for r in rows
            if DIRECT in r["adaptive"]["trace"]
        ),
        "request_sign_test": requests,
        "answer_mcnemar": answer,
        "quality_gate": quality_ok,
        "cost_gate": adaptive["requests"] * 100 <= full["requests"] * 85 and requests["p"] < 0.05,
    }


def verify(report, suite):
    trial_identity(report)
    require(report["suite"] == suite and report["dataset"] == SUITES[suite], "Wrong split")
    require(
        report["reuse"] is False
        and report["intent"] == "retrieval"
        and report["evidence"] == "verified"
        and report["fusion"] == "confidence",
        "Wrong experiment settings",
    )
    require(
        all(re.fullmatch(r"[a-f0-9]{64}", report[k]) for k in ("code", "driver")),
        "Missing source fingerprints",
    )
    for i, (case, row) in enumerate(zip(cases_for(suite), report["rows"], strict=True)):
        require(set(row) == {"id", "abstain", "first", *ARMS}, "Wrong row fields")
        require(row["id"] == case["id"] and row["abstain"] is case["abstain"], "Case drift")
        require(row["first"] == ARMS[i % 2], "Nonalternating call order")
        for arm in ARMS:
            check_item(arm, row[arm], case)
    return compare(report["rows"])


def verify_folder(folder, enforce=False):
    metadata = set()
    results = {}
    for suite in SUITES:
        report = json.loads((folder / (suite + ".json")).read_bytes())
        metadata.add((*trial_identity(report), report["code"], report["driver"], report["model"]))
        results[suite] = verify(report, suite)
    require(len(metadata) == 1, "Mixed pipeline revisions or models")
    if enforce:
        require(results["faq"]["cost_gate"], "Primary cost criterion missed")
        require(all(m["quality_gate"] for m in results.values()), "Quality criterion missed")
        unseen = results["unseen"]
        require(
            sum(
                unseen["adaptive"][k] - unseen["full"][k]
                for k in ("positive_passed", "negative_passed")
            )
            >= -1,
            "Too many losses on new questions",
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    parser.add_argument("--enforce", action="store_true", help="Check the release criteria")
    args = parser.parse_args()
    print(json.dumps(verify_folder(args.folder, args.enforce), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
