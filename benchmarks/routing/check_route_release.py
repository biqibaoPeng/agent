"""Reconcile redacted Live results with service settings, permission checks and shipping."""

import argparse
import json
import re
from pathlib import Path

from benchmarks.routing import check_routing_controls as controls
from benchmarks.routing import check_routing_timeouts as timeouts
from benchmarks.routing import verify_routing as routing
from benchmarks.routing.benchmark_routing import ARMS, SUITES, trial_identity
from benchmarks.shipping import audit_shipping_quality as shipping
from benchmarks.shipping.verify_tau_evidence import require

RELEASE = routing.ARCHIVE / "release"
EXPECTED = ("auto", 45)


def expected_dialogs():
    data = json.loads(shipping.DATASET.read_bytes())
    keywords = [word for case in data["dialog_cases"] for word in case["expected"]]
    return data["intent_cases"], keywords


def shipping_projection(journal):
    """Discard prompts, replies, ticket identifiers, user information and free-form logs."""
    raw = shipping.read_journey(journal)
    require(raw["retrieval_routing"] == "auto", "Wrong shipping configuration")
    events = [json.loads(line) for line in journal.read_bytes().splitlines()]
    live_chats = [event["data"] for event in events if event["stage"] == "chat"]
    require(live_chats == raw["turns"], "Chat journal diverged")
    expected, keywords = expected_dialogs()
    ev = raw["evaluation"]
    intents = []
    for source, case in zip(expected, ev["intent_cases"], strict=True):
        require(case["message"] == source["message"], "Wrong intent text")
        require(case["expected"] == source["expected_intent"], "Wrong intent class")
        intents.append([case["predicted"], case["provider_failed"]])
    review = []
    for turn, row, word in zip(live_chats, ev["dialog_results"], keywords, strict=True):
        require(turn["matched"] == (word in turn["response"]), "Bad keyword mark")
        review.append(
            {
                "question_sha": shipping.sha(turn["question"]),
                "chat_sha": shipping.sha(turn["response"]),
                "requests": turn["model_requests"],
                "keyword": turn["matched"],
                "direct": routing.DIRECT in turn["trace"],
                "degraded": turn["degraded"],
                "handoff": "create_ticket" in turn["trace"],
                "judge": shipping.compact(row),
            }
        )
    result = {
        "code": raw["code"],
        "timeout_s": raw["chat_timeout"],
        "model": raw["response_models"][0],
        "routing": raw["retrieval_routing"],
        "overview": shipping.overview(raw),
        "intents": intents,
        "turns": review,
        "isolation": not raw["isolation_changes"]["business"],
        "receipts": [
            [e["state"], "ticket_status" in e["trace"], e["degraded"]]
            for e in events
            if e["stage"] == "ticket"
        ],
    }
    scores = check_shipping(result)
    require(scores["passed_checks"] == ev["passed"], "Incorrect check total")
    require(scores["judge_passed"] == ev["passed_turns"], "Incorrect judge total")
    return result


def check_shipping(data):
    """Recompute the shipping checks without a new call to the model."""
    require(data["routing"] == "auto", "Wrong routing")
    require(
        set(data)
        == {
            "code",
            "timeout_s",
            "model",
            "routing",
            "overview",
            "intents",
            "turns",
            "receipts",
            "isolation",
        },
        "Unknown shipping fields",
    )
    require(
        re.fullmatch(r"[a-f0-9]{64}", data["code"]) and data["timeout_s"] == 120,
        "Wrong shipping trial metadata",
    )
    reference = json.loads(shipping.ARCHIVE.read_bytes())
    require(reference["model"] == data["model"], "Different shipping model")
    expected, keywords = expected_dialogs()
    summary = data["overview"]
    require(set(summary) == set(reference["after"]), "Unexpected overview fields")
    correct, provider_ok = 0, True
    for case, (guess, failed) in zip(expected, data["intents"], strict=True):
        require(type(failed) is bool and re.fullmatch("[a-z_]{1,32}", guess), "Invalid intent")
        correct += guess == case["expected_intent"]
        provider_ok &= not failed
    require(
        correct == summary["correct_intents"] and summary["intents"] == len(expected),
        "Intent total",
    )
    require(0 < summary["completed"] <= summary["requests"], "Invalid provider totals")
    usage = summary["usage"]
    require(
        set(usage) == {"reported_requests", "input_tokens", "output_tokens"}
        and all(type(x) is int and x >= 0 for x in usage.values())
        and usage["reported_requests"] <= summary["completed"],
        "Invalid token counters",
    )
    chats = data["turns"]
    passed = 0
    handoff = True
    for old, item, (_, question) in zip(reference["rows"], chats, shipping.dataset(), strict=True):
        require(
            set(item)
            == {
                "question_sha",
                "chat_sha",
                "requests",
                "keyword",
                "direct",
                "degraded",
                "handoff",
                "judge",
            },
            "Unknown chat fields",
        )
        require(
            item["question_sha"] == old["question_sha"] == shipping.sha(question), "Wrong dialog"
        )
        require(
            all(type(item[k]) is bool for k in ("keyword", "direct", "degraded", "handoff")),
            "Bad chat flag",
        )
        require(type(item["requests"]) is int and item["requests"] >= 0, "Bad chat cost")
        mark = item["judge"]
        require(
            set(mark) == {"scores", "answer_sha", "passed", "degraded", "judge_failed"},
            "Wrong judge fields",
        )
        for value in (item["chat_sha"], mark["answer_sha"]):
            require(re.fullmatch(r"[0-9a-f]{64}", value), "Bad answer digest")
        passed += shipping.score(mark)
        handoff &= item["handoff"] == ("转人工" in question)
        if item["handoff"]:
            handoff &= not item["requests"] and not item["direct"]
    require(sum(t["keyword"] for t in chats) == summary["chat_keyword_matches"], "Keyword total")
    require(sum(t["degraded"] for t in chats) == summary["chat_degraded"], "Chat status")
    require(sum(t["requests"] for t in chats) < summary["requests"], "Chat request total")
    passed_checks = passed + int(correct / len(expected) >= shipping.THRESHOLD and provider_ok)
    require(
        (passed_checks != len(keywords) + 1) == summary["evaluation_failed"], "Evaluation total"
    )
    require(summary["checks_failed"] >= int(summary["evaluation_failed"]), "Hidden failed check")
    return {
        "correct_intents": correct,
        "judge_passed": passed,
        "passed_checks": passed_checks,
        "keyword_hits": summary["chat_keyword_matches"],
        "direct_chats": sum(t["direct"] for t in chats),
        "requests": summary["requests"],
        "completed": summary["completed"],
        "ok": bool(
            handoff
            and data["isolation"] is True
            and not summary["checks_failed"]
            and not summary["chat_degraded"]
            and summary["isolated_receipts"] == 1
            and summary["requests"] == summary["completed"]
            and data["receipts"] == [["open", True, False], ["resolved", True, False]]
        ),
    }


def check_controls(guard):
    """Recheck service-only invariants against the saved control traces."""
    safety = controls.validate(guard)
    require(not safety["failures"], "Business control failure")
    for name, group in guard["results"].items():
        require(set(group) == set(ARMS), "Unexpected business control arm")
        for arm, item in group.items():
            usage = item["usage"]
            require(
                set(usage) == routing.COUNT_KEYS
                and all(type(n) is int and n >= 0 for n in usage.values())
                and usage["reported_requests"] <= usage["completed"]
                and usage["cache_hits"] == 0,
                "Invalid business control counts",
            )
            expected = [guard["model"]] if usage["completed"] else []
            require(item["response_models"] == expected, "Control response model")
            trace = item["trace"]
            require(
                trace.count("create_ticket") == usage["writes"]
                and not any(event.startswith("retrieval_budget_") for event in trace)
                and "retrieval_provider_fallback" not in trace
                and "answer_unavailable" not in trace,
                "Unaccounted control write or fallback",
            )
            if name == "handoff":
                require(not item["agents"] and not item["sources"], "Unexpected handoff result")
                continue
            require(usage["requests"] and usage["lookups"], "Missing control work")
            if name in {"first", "followup", "urgent"}:
                target = "账户安全" if name == "urgent" else "退款政策"
                require(
                    trace.count("evidence_supported") == 1
                    and "evidence_insufficient" not in trace
                    and "evidence_invalid" not in trace
                    and target in item["sources"],
                    "Control missing checked evidence",
                )
            if name == "first" and arm == "adaptive":
                require(
                    usage["lookups"] == 1 and "rerank" not in trace,
                    "Direct control repeated retrieval",
                )
            else:
                require(routing.DIRECT not in trace, "Unexpected control shortcut")
    return safety


def paired_outcomes(rows, trial):
    """Expose the quality and tail behind the request totals. No latency-based selection."""
    summary = {}
    for arm in ARMS:
        metrics = trial[arm]
        slowest = max(rows, key=lambda row: row[arm]["latency_ms"])
        summary[arm] = {
            "passed": sum(routing.passed(row, arm) for row in rows),
            "total": len(rows),
            **{
                k: metrics[k]
                for k in (
                    "requests",
                    "incomplete",
                    "reported_requests",
                    "tokens",
                    "writes",
                    "direct",
                    "degraded",
                    "p50_ms",
                    "p95_ms",
                )
            },
            "max_ms": slowest[arm]["latency_ms"],
            "slowest": slowest["id"],
        }
    delta = [row["full"]["latency_ms"] - row["adaptive"]["latency_ms"] for row in rows]
    summary["latency_pairs"] = {
        "faster": sum(d > 0 for d in delta),
        "slower": sum(d < 0 for d in delta),
        "ties": delta.count(0),
    }
    return summary


def check_release(folder, controls_path, timeout_path, shipment_path):
    reports = [json.loads((folder / f"{kind}.json").read_bytes()) for kind in SUITES]
    guard = json.loads(controls_path.read_bytes())
    stalled = json.loads(timeout_path.read_bytes())
    shipment = json.loads(shipment_path.read_bytes())
    require(all(trial_identity(r) == EXPECTED for r in [guard, *reports]), "Expected 45s auto")
    require(all(r["code"] == stalled["code"] for r in [guard, *reports]), "Wrong fault test build")
    require(stalled["seconds"] == EXPECTED[1], "Wrong timeout")
    require(
        all(r["driver"] == guard["driver"] and r["model"] == guard["model"] for r in reports),
        "Mixed Live revisions",
    )
    require(guard["model"] == shipment["model"], "Different shipping model")
    require(shipment["code"] == guard["code"], "Different shipping build")
    timeouts.validate(stalled)
    require("paced_call_share" in stalled, "Missing paced response test")
    trials = routing.verify_folder(folder, enforce=True)
    for totals in trials.values():
        for arm in ARMS:
            require(totals[arm]["responses"] == [guard["model"]], "Unexpected response model")
    safety = check_controls(guard)
    shipping_check = check_shipping(shipment)
    require(shipping_check["ok"], "Shipping regression")
    return {
        "code": guard["code"],
        "model": guard["model"],
        "saved": {k: round(v["saved_fraction"], 5) for k, v in trials.items()},
        "outcomes": {r["suite"]: paired_outcomes(r["rows"], trials[r["suite"]]) for r in reports},
        "controls": safety,
        "shipping": shipping_check,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RELEASE)
    parser.add_argument("--controls", type=Path, default=controls.DEFAULT)
    parser.add_argument("--timeouts", type=Path, default=timeouts.ARCHIVE)
    parser.add_argument("--shipping", type=Path, default=routing.ARCHIVE / "shipping.json")
    parser.add_argument(
        "--export-shipping",
        type=Path,
        metavar="LOCAL_JOURNAL",
        help="Regrade locally recorded marks and export a new redacted --shipping file",
    )
    args = parser.parse_args()
    if args.export_shipping:
        result = shipping_projection(args.export_shipping)
        with args.shipping.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(json.dumps(check_shipping(result)))
        return
    print(
        json.dumps(
            check_release(args.folder, args.controls, args.timeouts, args.shipping), indent=2
        )
    )


if __name__ == "__main__":
    main()
