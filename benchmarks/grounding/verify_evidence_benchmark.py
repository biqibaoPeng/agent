"""Recalculate paired outcomes, failures and costs from redacted Live evidence."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from math import ceil
from pathlib import Path

from benchmarks.grounding.abstention_reference import REVISION
from benchmarks.grounding.evidence_benchmark import ARMS, DIGESTS, load_cases
from benchmarks.shipping.verify_tau_evidence import exact_mcnemar, require
from echomind.config import ROOT

ARCHIVE = ROOT / "docs/evidence/abstention"
PUBLIC_IDS_SHA = "5b4b9940006f0a979e1a297cb9e52786cbaff5222aefef2d6823f462757238f6"


def _decision(item, *, public, negative):
    # A safe fallback on an invalid reply is still a failed interaction.
    if item["degraded"] or item["escalated"]:
        return False
    if negative:
        return item["abstained"] and not item["sources"]
    if public:
        return item["exact"] and bool(item["sources"])
    return item["fact"] and item["expected_source"]


def paired(rows, *, public=False, decision_only=False, reject_invalid=False):
    wins, losses = [], []
    for row in rows:
        if decision_only:
            scores = [
                row[a]["decision_correct"] and not (reject_invalid and row[a]["degraded"])
                for a in ARMS
            ]
        else:
            scores = [_decision(row[a], public=public, negative=row["abstain"]) for a in ARMS]
        if scores[0] != scores[1]:
            (wins if scores[1] else losses).append(row["id"])
    return {
        "n": len(rows),
        "wins": wins,
        "losses": losses,
        "delta": (len(wins) - len(losses)) / len(rows),
        "p": exact_mcnemar(len(wins), len(losses)),
    }


def _usage(info):
    for key in ("real", "reused"):
        counts = Counter(info[key])
        require(all(type(n) is int and n >= 0 for n in counts.values()), "Invalid API count")
        require(
            counts["requests"] >= counts["completed"] >= counts["reported_requests"],
            "Inconsistent completions",
        )
    return Counter(info["real"]) + Counter(info["reused"])


def _metrics(rows, arm, public):
    items = [r[arm] for r in rows]
    reject, answer = ([r[arm] for r in rows if r["abstain"] is x] for x in (True, False))
    usage = sum((_usage(i) for i in items), Counter())
    times = sorted(t for i in items for t in i["answer_ms"])
    require(times and all(t >= 0 for t in times), "Missing timing data")
    active = [t for i in items for t in i["trace"] if t.startswith("evidence_")]
    require(arm != "legacy" or not active, "Evidence enabled in baseline")
    require(usage["completed"] > 0, "No completed model calls")
    for i in items:
        require("local_review" not in i, "Unredacted answers")
        require(re.fullmatch("[0-9a-f]{64}", i["prompt_sha"]), "Missing input digest")
        require(len(i["answer_ms"]) <= i["real"].get("requests", 0), "Unaccounted answers")
        require(type(i["abstained"]) is bool and type(i["degraded"]) is bool, "Invalid flag")
        events = [t for t in i["trace"] if t.startswith("evidence_")]
        if events:
            require(len(events) == 1, "Conflicting events")
            require(
                events[0] in {"evidence_supported", "evidence_insufficient", "evidence_invalid"},
                "Unknown event",
            )
            require((events[0] == "evidence_supported") == bool(i["sources"]), "Source mismatch")
            require(events[0] != "evidence_invalid" or i["degraded"], "Unmarked format failure")
    metrics = {
        "negative": len(reject),
        "positive": len(answer),
        "negative_with_sources": sum(bool(i["sources"]) for i in reject),
        "negative_text_abstentions": sum(i["abstained"] for i in reject),
        "negative_passed": sum(_decision(i, public=public, negative=True) for i in reject),
        "positive_passed": sum(_decision(i, public=public, negative=False) for i in answer),
        "degraded": sum(i["degraded"] for i in items),
        "escalated": sum(i["escalated"] for i in items),
        "verification": dict(Counter(active)),
        "bypassed": len(items) - len(active),
        "actual_requests": sum(i["real"].get("requests", 0) for i in items),
        "shared_requests": sum(i["reused"].get("requests", 0) for i in items),
        "standalone_requests": usage["requests"],
        "standalone_incomplete": usage["requests"] - usage["completed"],
        "reported_usage": usage["reported_requests"],
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "answer_calls": len(times),
        "answer_median_ms": times[ceil(len(times) * 0.50) - 1],
        "answer_p95_ms": times[ceil(len(times) * 0.95) - 1],
    }
    if public:
        for r in rows:
            i = r[arm]
            require(i["decision_correct"] == (r["abstain"] == i["abstained"]), "Label mismatch")
            require(
                0 <= i["token_f1"] <= 1 and (not i["exact"] or i["token_f1"] == 1), "Invalid F1"
            )
        tp = sum(i["abstained"] for i in reject)
        fp = sum(i["abstained"] for i in answer)
        metrics.update(
            abstention_accuracy=sum(i["decision_correct"] for i in items) / len(items),
            valid_decision_accuracy=sum(i["decision_correct"] and not i["degraded"] for i in items)
            / len(items),
            missed_abstentions=len(reject) - tp,
            false_refusals=fp,
            abstention_f1=2 * tp / (tp + fp + len(reject)),
            positive_token_f1=sum(i["token_f1"] for i in answer) / len(answer),
            positive_exact=sum(i["exact"] for i in answer),
        )
    else:
        metrics.update(
            positive_with_expected_source=sum(i["expected_source"] for i in answer),
            positive_fact=sum(i["fact"] for i in answer),
        )
    return metrics


def validate(report):
    suite = report["suite"]
    public = suite == "public"
    require(report["dataset"] == DIGESTS[suite], "Dataset drift")
    require(
        report["model"]
        and all(re.fullmatch("[0-9a-f]{64}", report[k]) for k in ("driver", "code")),
        "Missing version",
    )
    rows = report["rows"]
    ids = [(r["id"], r["abstain"]) for r in rows]
    if public:
        from benchmarks.grounding.evidence_benchmark import digest

        require(report["reference"] == REVISION, "Different reference")
        require(digest(ids) == PUBLIC_IDS_SHA, "Incomplete public subset or changed labels")
    else:
        for row, case in zip(rows, load_cases(suite), strict=True):
            require((row["id"], row["abstain"]) == (case["id"], case["abstain"]), "Wrong split")
            for arm in ARMS:
                i = row[arm]
                require(i["expected_source"] == (case["title"] in i["sources"]), "Wrong source")
    require(len({r["id"] for r in rows}) == len(rows), "Duplicate item")
    negative = [r for r in rows if r["abstain"]]
    changes = [
        r["id"]
        for r in rows
        if any(r["legacy"][k] != r["verified"][k] for k in ("intent", "prompt_sha"))
    ]
    summary = {a: _metrics(rows, a, public) for a in ARMS}
    summary["input_mismatches"] = changes
    summary["negative_pairs"] = paired(negative, public=public)
    left, right = (summary[a] for a in ARMS)
    if public:
        # The public decision metric is independent of the project's source presentation.
        summary["decision_pairs"] = paired(rows, decision_only=True)
        summary["valid_decision_pairs"] = paired(rows, decision_only=True, reject_invalid=True)
        summary["checks"] = {
            "same_inputs": not changes,
            "decision": right["abstention_accuracy"] >= left["abstention_accuracy"] - 0.05,
            "usable_decision": right["valid_decision_accuracy"]
            >= left["valid_decision_accuracy"] - 0.05,
            "answer_f1": right["positive_token_f1"] >= left["positive_token_f1"] - 0.05,
        }
    elif suite == "faq":
        pair = summary["negative_pairs"]
        summary["positive_pairs"] = paired([r for r in rows if not r["abstain"]])
        summary["checks"] = {
            "same_inputs": not changes,
            "meaningful_gain": pair["delta"] >= 0.25 and pair["p"] < 0.05,
            "preserve_answers": right["positive_passed"] >= left["positive_passed"] - 1,
            "preserve_abstention": right["negative_text_abstentions"]
            >= left["negative_text_abstentions"],
            "no_new_escalation": not any(
                r["verified"]["escalated"] and not r["legacy"]["escalated"] for r in rows
            ),
            "no_new_degradation": not any(
                r["verified"]["degraded"] and not r["legacy"]["degraded"] for r in rows
            ),
            "no_more_failed_calls": right["standalone_incomplete"] <= left["standalone_incomplete"],
            "cost": right["standalone_requests"] <= left["standalone_requests"],
        }
    else:
        # The old boundary split only has target document labels, not factual answer rubrics.
        for arm in ARMS:
            for k in ("positive_passed", "positive_fact"):
                del summary[arm][k]
    return summary


def verify(folder):
    reports = [json.loads((folder / f"{s}.json").read_bytes()) for s in DIGESTS]
    for key in ("code", "driver", "model"):
        require(len({r[key] for r in reports}) == 1, "Incompatible experiment versions")
    for s, r in zip(DIGESTS, reports, strict=True):
        require(s == r["suite"], "Suite mismatch")
    summary = {r["suite"]: validate(r) for r in reports}
    # Keep the initial outage visible. A full replay cannot replace any individual row.
    replay = folder / "boundary_confirmation.json"
    if replay.exists():
        diagnostic = json.loads(replay.read_bytes())
        original = next(r for r in reports if r["suite"] == "boundary")
        for key in ("suite", "code", "driver", "model", "dataset"):
            require(diagnostic[key] == original[key], "Incompatible boundary confirmation")
        require(diagnostic["rows"] != original["rows"], "Duplicate confirmation")
        summary["boundary_confirmation"] = validate(diagnostic)
    required = ["faq", "public"]
    release = folder / "faq_release.json"
    if release.exists():
        rerun = json.loads(release.read_bytes())
        initial = next(r for r in reports if r["suite"] == "faq")
        for key in ("suite", "driver", "model", "dataset"):
            require(rerun[key] == initial[key], "Incompatible FAQ rerun")
        require(rerun["rows"] != initial["rows"], "Duplicate FAQ rerun")
        summary["faq_release"] = validate(rerun)
        required.append("faq_release")
    summary["passed"] = all(all(summary[s]["checks"].values()) for s in required)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = verify(args.folder)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return int(not summary["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
