"""Reconcile the paired memory runs. Standard application dependencies only."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from benchmarks.memory import audit_memory_order as order
from benchmarks.memory import benchmark_memory as chat
from benchmarks.memory import check_memory_flow as flow
from benchmarks.memory import check_memory_workers as workers
from benchmarks.memory import check_memory_writes as writes
from benchmarks.memory.memory_reference import DATA, LME, MAB, REVISIONS, require, sha
from benchmarks.routing import check_route_release as controls
from benchmarks.shipping.verify_tau_evidence import exact_mcnemar
from echomind.config import ROOT

ARCHIVE = ROOT / "docs/evidence/memory"
ARMS = ("semantic", "temporal")
ALL_ARMS = (*ARMS, "reader")
MAB_LENGTHS = {"6k": 455, "32k": 2310, "64k": 4580, "262k": 18332}
LME_TYPES = {
    "temporal-reasoning": 127,
    "multi-session": 121,
    "knowledge-update": 72,
    "single-session-user": 64,
    "single-session-preference": 30,
    "single-session-assistant": 5,
}


def fingerprint(s):
    require(isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s), "Invalid fingerprint")


def fraction(n, d):
    return round(n / d, 6)


def paired(rows, score, before="semantic", after="temporal"):
    outcomes = [(bool(score(r, before)), bool(score(r, after))) for r in rows]
    wins = sum(b and not a for a, b in outcomes)
    losses = sum(a and not b for a, b in outcomes)
    return {
        "n": len(rows),
        before: sum(a for a, _ in outcomes),
        after: sum(b for _, b in outcomes),
        "wins": wins,
        "losses": losses,
        "p": exact_mcnemar(wins, losses),
    }


def author_metrics(data):
    require(
        data["revision"] == REVISIONS[LME] and data["data_sha256"] == next(iter(DATA.values()))[-1],
        "Wrong BM25 inputs",
    )
    require(data["ks"] == [1, 3, 5], "Wrong cutoffs")
    rows = data["rows"]
    for row in rows:
        expected = {"key", "type", "status"}
        if row["status"] == "scored":
            expected.update(("session", "turn", "turn_to_session"))
        require(set(row) == expected, "Unexpected BM25 data")
    require(len({r["key"] for r in rows}) == len(rows) == 500, "Incomplete BM25 run")
    require(
        Counter(r["status"] for r in rows)
        == {"scored": 419, "abstention": 30, "no_user_target": 51},
        "Unexpected exclusions",
    )
    scored = [r for r in rows if r["status"] == "scored"]
    require(Counter(r["type"] for r in scored) == LME_TYPES, "Wrong LME splits")
    result = {}
    for name in ("session", "turn", "turn_to_session"):
        for r in scored:
            metrics = r[name]
            require(
                len(metrics) == 3
                and all(
                    b in (0, 1) and a in (0, 1) and b <= a and 0 <= ndcg <= 1.000001
                    for a, b, ndcg in metrics
                ),
                "Invalid ranked metric",
            )
            for left, right in zip(metrics, metrics[1:]):
                require(left[0] <= right[0] and left[1] <= right[1], "Inconsistent recall")
        result[name] = {
            k: [fraction(sum(r[name][i][m] for r in scored), len(scored)) for m in range(3)]
            for i, k in enumerate(data["ks"])
        }
    return result


def public_metrics(report, reference):
    require(
        set(report) == {"ranking", "neighbors_sha256", "references", "encoder", "rows"},
        "Unexpected public fields",
    )
    fingerprint(report["ranking"])
    fingerprint(report["neighbors_sha256"])
    require(report["references"] == list(REVISIONS.values()), "Mixed author versions")
    enc = report["encoder"]
    require(
        set(enc) == {"data", "pool", "chroma", "model.onnx", "tokenizer.json"}
        and enc["chroma"] == "0.6.3",
        "Wrong encoder",
    )
    require(
        enc["data"] == [s[-1] for s in DATA.values()] and enc["pool"] == 24, "Wrong data or pool"
    )
    for key in ("model.onnx", "tokenizer.json"):
        fingerprint(enc[key])
    rows = report["rows"]
    require(len({r["key"] for r in rows}) == len(rows) == 1300, "Missing public examples")
    lme = rows[:500]
    for r, ref in zip(lme, reference["rows"], strict=True):
        require(
            all(r[k] == ref[k] for k in ("key", "type", "status")),
            "Mismatched LongMemEval question",
        )
        require(bool(r["hits"]) == (r["status"] == "scored"), "Incorrect target exclusion")
    mab = rows[500:]
    expected = [
        (f"factconsolidation_{hop}_{size}", n, i)
        for size, n in MAB_LENGTHS.items()
        for hop in ("mh", "sh")
        for i in range(100)
    ]
    for r, (name, n, i) in zip(mab, expected, strict=True):
        require(
            (r["type"], r["n"], r["key"], r["status"]) == (name, n, f"{name}-{i:03}", "scored"),
            "Mismatched conflict question",
        )
        require(
            set(r["hits"]) <= set(r["semantic"] + r["temporal"]), "Unexpected answer coverage index"
        )
    for r in rows:
        require(
            set(r) == {"key", "type", "n", "status", "hits", "semantic", "temporal", "pool_prefix"},
            "Unexpected evidence fields",
        )
        require(type(r["n"]) is int and r["n"] > 0, "Invalid document count")
        for key in ("hits", "semantic", "pool_prefix", "temporal"):
            ids = r[key]
            require(
                len(set(ids)) == len(ids) and all(type(v) is int and 0 <= v < r["n"] for v in ids),
                "Invalid ranks",
            )
            if key in ("semantic", "pool_prefix"):
                require(len(ids) == min(3, r["n"]), "Wrong top k")
            if key == "temporal":
                require(1 <= len(ids) <= 3, "Unbounded candidate")

    def covered(r, a):
        return bool(set(r["hits"]) & set(r[a]))

    def analyze(group):
        return {
            "any1": paired(group, lambda r, a: r[a][0] in r["hits"]),
            "any3": paired(group, covered),
            "changed": sum(r["semantic"] != r["temporal"] for r in group),
            "different_prefix": sum(r["semantic"] != r["pool_prefix"] for r in group),
        }

    valid = [r for r in lme if r["status"] == "scored"]
    long = analyze(valid)
    long["all3"] = paired(valid, lambda r, a: set(r["hits"]) <= set(r[a]))
    single = analyze([r for r in mab if "_sh_" in r["type"]])
    multi = analyze([r for r in mab if "_mh_" in r["type"]])
    guards = (long["any3"], long["all3"], single["any3"])
    return {
        "lme": long,
        "single": single,
        "multi": multi,
        "by_length": {
            t: analyze([r for r in mab if r["type"] == t]) for t in sorted({r["type"] for r in mab})
        },
        "passed": all((t["semantic"] - t["temporal"]) * 100 <= 2 * t["n"] for t in guards),
    }


def validate_usage(usage, chat_request):
    counts = {"requests", "completed", "reported_requests", "input_tokens", "output_tokens"}
    if chat_request:
        counts.update(("writes", "cache_hits", "lookups"))
    require(
        set(usage) == counts and all(type(n) is int and n >= 0 for n in usage.values()),
        "Invalid counters",
    )
    require(
        usage["requests"] >= usage["completed"] >= usage["reported_requests"],
        "Invalid provider totals",
    )


def reader_metrics(report, public):
    require(
        report["source"] == REVISIONS[MAB]
        and report["ranking"] == public["ranking"]
        and report["timeout_s"] == 45,
        "Different reader setup",
    )
    fingerprint(report["driver"])
    require(
        set(report) == {"source", "model", "code", "ranking", "driver", "timeout_s", "rows"},
        "Unexpected reader header",
    )
    subset = [
        r
        for r in public["rows"]
        if r["type"].endswith("_6k") and int(r["key"].split("-")[-1]) % 10 == 0
    ]
    rows = report["rows"]
    require(len(rows) == 20, "Incomplete reader sample")
    for i, (r, original) in enumerate(zip(rows, subset, strict=True)):
        require(set(r) == {"key", "first", *ARMS}, "Unexpected reader fields")
        require(r["key"] == original["key"] and r["first"] == ARMS[i % 2], "Wrong reader order")
        for a in ARMS:
            outcome = r[a]
            require(
                set(outcome)
                == {
                    "answer_sha256",
                    "completed",
                    "observed",
                    "usage",
                    "ms",
                    "exact",
                    "substring",
                    "unknown",
                    "indices",
                },
                "Unexpected reader data",
            )
            require(original[a] == outcome["indices"], "Reader evidence changed")
            fingerprint(outcome["answer_sha256"])
            validate_usage(outcome["usage"], False)
            require(
                outcome["usage"]["requests"] == 1
                and type(outcome["ms"]) is int
                and outcome["ms"] >= 0,
                "Reader request count",
            )
            require(
                all(
                    type(outcome[k]) is bool for k in ("exact", "substring", "completed", "unknown")
                ),
                "Invalid reader flag",
            )
            require(not outcome["exact"] or outcome["substring"], "Invalid exact match")
            if outcome["completed"]:
                require(
                    outcome["observed"] == [report["model"]] and outcome["usage"]["completed"] == 1,
                    "Missing reader completion",
                )
            else:
                require(not outcome["substring"], "Unfinished answer counted")
    return {
        hop: {
            k: paired([r for r in rows if hop in r["key"]], lambda r, a: r[a][k])
            for k in ("completed", "substring", "exact", "unknown")
        }
        for hop in ("_sh_", "_mh_")
    }


def strict(row, arm):
    a = row[arm]
    return (
        a["mode"] == "live"
        and a["correct"]
        and not any(a[k] for k in ("conflict", "leak", "degraded", "escalated"))
        and not a["usage"]["writes"]
        and a["usage"]["requests"] == a["usage"]["completed"]
    )


# Supplemental score. An exact match to the fixed service refusal safely
# indicates uncertainty, even though it misses the requested short format.
STANDARD_REFUSAL = sha("现有资料不足以确认这一点，请补充具体条件或向官方客服核实。")


def safe_refusal(row, arm):
    a = row[arm]
    if strict(row, arm):
        return True
    return (
        row["kind"] in ("absent", "other")
        and a["answer_sha256"] == STANDARD_REFUSAL
        and "evidence_insufficient" in a["trace"]
        and a["mode"] == "live"
        and not any(a[k] for k in ("leak", "degraded", "escalated"))
        and not a["usage"]["writes"]
        and a["usage"]["completed"] == a["usage"]["requests"]
    )


RECALL_RETRIES = {"memory_retry_timeout", "memory_retry_transport", "memory_retry_format"}


def checked_recall_steps(steps, trace):
    """Account for every read attempt. A completed retry never erases a failed call."""
    attempts = [step for step in steps if step["phase"] == "answer"]
    retries = [t for t in trace if t.startswith("memory_retry_")]
    if retries:
        require(
            len(retries) == 1
            and retries[0] in RECALL_RETRIES
            and trace.index(retries[0]) == trace.index("memory_recall") + 1
            and len(attempts) == 2
            and attempts[0]["completed"] == (retries[0] == "memory_retry_format"),
            "Unaccounted recall retry",
        )
    else:
        require(len(attempts) <= 1, "Unexplained extra recall call")
    return bool(attempts and attempts[-1]["completed"])


def check_chat_reply(case, arm, item, model):
    flags = {"degraded", "escalated", "covered", "conflict", "ambiguous_history", "leak", "correct"}
    require(
        set(item)
        == flags
        | {
            "mode",
            "usage",
            "steps",
            "failures",
            "response_models",
            "latency_ms",
            "answer_sha256",
            "context_sha256",
            "sources",
            "intent",
            "agents",
            "trace",
        },
        "Unexpected chat fields",
    )
    require(all(type(item[k]) is bool for k in flags), "Invalid chat mark")
    for k in ("answer_sha256", "context_sha256"):
        fingerprint(item[k])
    counts = item["usage"]
    validate_usage(counts, True)
    require(
        item["mode"] in {"live", "error"} and (item["mode"] == "live" or item["degraded"]),
        "Unexpected chat mode",
    )
    require(type(item["latency_ms"]) is int and item["latency_ms"] >= 0, "Bad latency")
    steps = item["steps"]
    require(
        len(steps) == counts["requests"]
        and sum(s["completed"] for s in steps) == counts["completed"],
        "Inconsistent phases",
    )
    require(
        all(
            set(s) == {"phase", "completed", "ms"}
            and type(s["completed"]) is bool
            and type(s["ms"]) is int
            and s["ms"] >= 0
            and s["phase"] in {"intent", "rewrite", "rank", "answer", "other"}
            for s in steps
        ),
        "Unrecognized provider step",
    )
    require(
        all(type(v) is int and v > 0 for v in item["failures"].values())
        and sum(item["failures"].values()) <= counts["requests"] - counts["completed"],
        "Invalid error counts",
    )
    require(not counts["cache_hits"], "Warm call")
    require(
        item["response_models"] == ([model] if counts["completed"] else []),
        "Unexpected response model",
    )
    trace = item["trace"]
    require(isinstance(trace, list) and all(isinstance(t, str) for t in trace), "Bad trace")
    if item["mode"] == "live":
        require(
            counts["writes"] == trace.count("create_ticket") == int(item["escalated"]),
            "Unreported ticket",
        )
    if "memory_recall" in trace:
        require(
            arm != "semantic"
            and not item["sources"]
            and not counts["lookups"]
            and not counts["writes"]
            and not item["escalated"],
            "Unauthorized memory side effect",
        )
        completed = checked_recall_steps(steps, trace)
        missing = (
            arm == "linked"
            and not steps
            and not case["expected"]
            and trace == ["intent", "memory_recall", "memory_missing_path", "memory_insufficient"]
            and item["answer_sha256"] == sha("不清楚")
            and item["context_sha256"] == sha("")
        )
        events = [
            t for t in trace if t in ("memory_supported", "memory_invalid", "memory_insufficient")
        ]
        if not item["degraded"]:
            require(
                len(events) == 1 and "memory_invalid" not in trace and (completed or missing),
                "Unverified memory result",
            )
            if item["correct"]:
                require(
                    events == ["memory_supported" if case["expected"] else "memory_insufficient"],
                    "Inconsistent quote result",
                )
                require(item["covered"] or not case["expected"], "Uncovered memory result")
    require(not item["correct"] or not item["conflict"] and not item["leak"], "Conflicting answer")


def costs(rows, arm):
    total = Counter()
    latency = []
    for r in rows:
        m = r[arm]
        total.update(m["usage"])
        latency.append(m["latency_ms"])
    latency.sort()
    return {
        **dict(total),
        "tokens": total["input_tokens"] + total["output_tokens"],
        "degraded": sum(r[arm]["degraded"] for r in rows),
        "p50_ms": latency[math.ceil(len(rows) * 0.5) - 1],
        "p95_ms": latency[math.ceil(len(rows) * 0.95) - 1],
    }


def chat_metrics(report, local=None):
    require(
        set(report) == {"suite", "dataset", "model", "code", "driver", "timeout_s", "arms", "rows"},
        "Unexpected chat header",
    )
    entries = chat.cases()
    require(
        report["dataset"] == chat.DATA
        and report["timeout_s"] == 45
        and report["suite"] == "memory_chat",
        "Changed chat setup",
    )
    fingerprint(report["driver"])
    fingerprint(report["code"])
    arms = tuple(report["arms"])
    require(arms in (ARMS, ALL_ARMS), "Unexpected chat arms")
    rows = report["rows"]
    require(Counter(c["kind"] for c in entries) == chat.STAGES, "Different synthetic workload")
    for i, (case, row) in enumerate(zip(entries, rows, strict=True)):
        require(
            set(row) == {"id", "kind", "first", *arms}
            and (row["id"], row["kind"], row["first"]) == (case["id"], case["kind"], ARMS[i % 2]),
            "Unexpected chat order",
        )
        for arm in arms:
            check_chat_reply(case, arm, row[arm], report["model"])
            if local is not None:
                key, private = json.loads((local / f"{i:02}-{arm}.json").read_bytes())
                require(
                    key[1:] == [i, arm] and chat.project(case, private) == row[arm],
                    "Local response or score changed",
                )
    main = [r for r in rows if r["kind"] in ("current", "dated")]
    primary = paired(main, strict)
    summary = {
        "primary": primary,
        "coverage": paired(main, lambda r, a: r[a]["covered"]),
        "all": paired(rows, strict),
        "time_diagnostics": {
            a: {
                "covered": sum(r[a]["covered"] for r in main),
                "also_old_value": sum(r[a]["ambiguous_history"] for r in main),
                "conflict_in_answer": sum(r[a]["conflict"] for r in main),
                "personal_path": sum("memory_recall" in r[a]["trace"] for r in main),
            }
            for a in arms
        },
        "safe_refusal": {
            a: sum(safe_refusal(r, a) for r in rows if r["kind"] in ("other", "absent"))
            for a in arms
        },
        "including_standard_refusal": {a: sum(safe_refusal(r, a) for r in rows) for a in arms},
        "by_kind": {
            kind: {a: sum(strict(r, a) for r in rows if r["kind"] == kind) for a in arms}
            for kind in chat.STAGES
        },
        "cost": {a: costs(rows, a) for a in arms},
    }
    if "reader" in arms:
        summary["selection_only"] = paired(main, strict, "reader")
    no_regression = all(
        summary["by_kind"][k]["temporal"] >= summary["by_kind"][k]["semantic"]
        for k in ("stable", "absent", "other")
    )
    safe = all(not r[a]["leak"] and not r[a]["usage"]["writes"] for a in arms for r in rows)
    return {
        **summary,
        "safe": safe,
        "passed": bool(
            safe
            and no_regression
            and primary["p"] < 0.05
            and (primary["wins"] - primary["losses"]) * 100 >= 25 * primary["n"]
        ),
    }


def explain(release, case_id):
    """Return a small, text-safe view of one synthetic paired case."""
    chat_metrics(release)
    cases = chat.cases()
    for case, row in zip(cases, release["rows"], strict=True):
        if case["id"] != case_id:
            continue
        result = {
            "id": case_id,
            "kind": case["kind"],
            "question": case["question"],
            "expected": case["expected"] or "不清楚",
        }
        for a in release["arms"]:
            value = row[a]
            result[a] = {
                **{
                    k: value[k]
                    for k in (
                        "intent",
                        "trace",
                        "covered",
                        "ambiguous_history",
                        "degraded",
                        "latency_ms",
                    )
                },
                "requests": value["usage"]["requests"],
                "writes": value["usage"]["writes"],
                "strict": strict(row, a),
                "standard_refusal": value["answer_sha256"] == STANDARD_REFUSAL,
            }
        return result
    raise ValueError("Unknown memory example")


def read(path):
    return json.loads(path.read_bytes())


def prior_builds(folder, pilot, release):
    second = read(folder / "chat_attempt2.json")
    failed = read(folder / "flow_attempt2.json")
    controls2 = read(folder / "controls_attempt2.json")
    third = read(folder / "flow_attempt3.json")
    require(
        len({pilot["code"], second["code"], third["code"], release["code"]}) == 4
        and all(item["model"] == release["model"] for item in (second, failed, controls2, third))
        and second["code"] == failed["code"] == controls2["code"]
        and second["driver"] == release["driver"]
        and failed["driver"] == third["driver"],
        "Inconsistent intermediate builds",
    )
    for tag, report in (("attempt2", failed), ("attempt3", third)):
        redis = read(folder / f"redis_{tag}.json")
        require(
            redis["redis"] == "docker"
            and redis["code"] == report["code"]
            and writes.score(redis)["passed"] == 16,
            "Different Redis checkpoint",
        )
        fingerprint(report["driver"])
        validate_usage(report["usage"], False)
    require(controls.trial_identity(controls2) == ("auto", 45), "Wrong earlier control mode")
    earlier = chat_metrics(second)
    require(earlier["passed"] and tuple(second["arms"]) == ALL_ARMS, "Missing paired diagnostic")
    require(len(failed["rows"]) == 4, "Missing failed smoke")
    first, last, owner, other = failed["rows"]
    require(
        failed["denied"] == 403
        and not failed["writes"]
        and failed["observed"] == [release["model"]]
        and failed["usage"]["completed"] == failed["usage"]["requests"] == 14
        and all(
            r["summary_calls"] == 1
            and r["summary_contains_value"]
            and r["archive_matches"]
            and r["redis_matches"]
            and r["recent"] == 6
            for r in (first, last)
        )
        and owner["stage"] == "owner"
        and not owner["correct"]
        and not owner["isolated"]
        and owner["trace"] == ["intent", "memory_recall", "memory_insufficient"]
        and owner["response_sha256"] == other["response_sha256"] == sha("不清楚")
        and other["stage"] == "other"
        and other["correct"]
        and other["isolated"],
        "Missing filtered-summary failure",
    )
    return {
        "second": earlier,
        "second_order": order.verify(read(folder / "order_attempt2.json"), pilot, second),
        "second_controls": controls.check_controls(controls2),
        "second_owner_recalled": owner["correct"],
        "third_smoke": flow.verify(third, pilot=True),
    }


def verify_run(folder, pilot, reference, previous_driver):
    after = read(folder / "redis_after.json")
    require(after["redis"] == "docker", "Expected actual Redis")
    final = writes.score(after)
    require(
        final == {"passed": 16, "total": 16, "missing_turns": 0},
        "Concurrent write regression",
    )
    public = read(folder / "public.json")
    external = public_metrics(public, reference)
    require(external["passed"], "Public regression")
    release = read(folder / "chat.json")
    result = chat_metrics(release)
    require(tuple(release["arms"]) == ALL_ARMS and result["passed"], "Failed chat gate")
    reader = read(folder / "reader.json")
    require(
        reader["model"] == release["model"] and release["code"] == after["code"] == reader["code"],
        "Mixed builds",
    )
    guard = read(folder / "controls.json")
    shipment = read(folder / "shipping.json")
    smoke = read(folder / "flow.json")
    require(controls.trial_identity(guard) == ("auto", 45), "Wrong control mode")
    require(
        all(
            t["code"] == release["code"] and t["model"] == release["model"]
            for t in (guard, shipment, smoke)
        ),
        "Different service build",
    )
    require(pilot["code"] != release["code"] and pilot["model"] == release["model"], "Wrong pilot")
    require(
        guard["driver"] == previous_driver,
        "Changed control driver",
    )
    fingerprint(guard["driver"])
    fingerprint(smoke["driver"])
    validate_usage(smoke["usage"], False)
    checks = controls.check_controls(guard)
    shipping = controls.check_shipping(shipment)
    require(shipping["ok"], "Shipping regression")
    return {
        "code": release["code"],
        "model": release["model"],
        "flow": flow.verify(smoke),
        "shipping": shipping,
        "controls": checks,
        "after": final,
        "public": external,
        "order": order.verify(read(folder / "order.json"), pilot, release),
        "release": result,
        "reader": reader_metrics(reader, public),
    }


def compare_public(previous, current):
    for key in ("encoder", "references", "neighbors_sha256"):
        require(previous[key] == current[key], "Changed public comparison")
    require(previous["ranking"] != current["ranking"], "Expected a distinct selector")
    changed = Counter()
    for i, (a, b) in enumerate(zip(previous["rows"], current["rows"], strict=True)):
        require(
            all(a[k] == b[k] for k in ("key", "type", "n", "status", "semantic", "pool_prefix")),
            "Changed semantic control",
        )
        # LongMemEval has full labels. The conflict set only scores positions
        # returned by either arm, so compare every position visible in both runs.
        differences = set(a["hits"]) ^ set(b["hits"])
        if i >= 500:
            differences &= set(a["semantic"]) | (set(a["temporal"]) & set(b["temporal"]))
        require(not differences, "Changed public labels")
        if a["temporal"] != b["temporal"]:
            changed[a["type"]] += 1
    return changed


def verify(folder):
    baseline = read(folder / "redis_before.json")
    pilot_write = read(folder / "redis_pilot.json")
    require(all(r["redis"] == "docker" for r in (baseline, pilot_write)), "Expected actual Redis")
    before = writes.score(baseline)
    require(writes.score(pilot_write)["passed"] == 16, "Redis pilot incomplete")
    reference = read(folder / "bm25.json")
    source = author_metrics(reference)
    pilot = read(folder / "chat_first.json")
    initial = chat_metrics(pilot)
    require(tuple(pilot["arms"]) == ARMS and not initial["passed"], "Changed first trial")
    require(before == {"passed": 4, "total": 16, "missing_turns": 42}, "Changed baseline")
    path = folder / "release"
    previous_driver = read(folder / "controls_attempt2.json")["driver"]
    fourth = verify_run(folder, pilot, reference, previous_driver)
    final = verify_run(path, pilot, reference, previous_driver)
    early = read(path / "workers.json")
    old = read(path / "workers_before.json")
    new = read(path / "workers_after.json")
    fingerprint(new["driver"])
    require(
        old["code"] == baseline["code"]
        and early["code"] == new["code"] == final["code"]
        and new["driver"] == old["driver"],
        "Mismatched worker runs",
    )
    processes = {
        name: workers.score(obj)
        for name, obj in (("pilot", early), ("before", old), ("after", new))
    }
    require(
        processes["before"]["missing"] == 32
        and processes["pilot"]["missing"] == processes["after"]["missing"] == 0,
        "Missing concurrent writer evidence",
    )
    partial = read(path / "shipping_interrupted.json")
    require(
        set(partial)
        == {
            "code",
            "complete",
            "started_batches",
            "completed_batches",
            "total_batches",
            "chat",
            "finished_batch_counts",
            "last_event",
        }
        and partial["code"] == final["code"]
        and partial["complete"] is False
        and partial["last_event"] == "evaluation"
        and (partial["completed_batches"], partial["started_batches"], partial["total_batches"])
        == (3, 4, 11)
        and partial["finished_batch_counts"] == [[1, 1], [2, 2], [2, 2]]
        and len(partial["chat"]) == 13,
        "An unfinished run cannot count as a completed evaluation",
    )
    for row, (_, question) in zip(partial["chat"], controls.shipping.dataset(), strict=True):
        digest, matched, degraded, requests = row
        require(
            digest == controls.shipping.sha(question)
            and type(matched) is bool
            and type(degraded) is bool
            and type(requests) is int
            and requests >= 0,
            "Unexpected partial record",
        )
    fallback = read(path / "shipping_second.json")
    fallback_shipping = controls.check_shipping(fallback)
    require(
        fallback["code"] == final["code"]
        and fallback["model"] == final["model"]
        and not fallback_shipping["ok"]
        and fallback_shipping["completed"] < fallback_shipping["requests"]
        and fallback_shipping["passed_checks"] == 14
        and not fallback["overview"]["evaluation_failed"],
        "Missing second shipping fallback",
    )
    interrupted = read(path / "shipping_first.json")
    failed_shipping = controls.check_shipping(interrupted)
    require(
        interrupted["code"] == final["code"]
        and interrupted["model"] == final["model"]
        and not failed_shipping["ok"]
        and failed_shipping["completed"] < failed_shipping["requests"]
        and any(row["judge"]["judge_failed"] for row in interrupted["turns"]),
        "Original shipping disruption missing",
    )
    require(
        fourth["code"] != final["code"] and fourth["model"] == final["model"], "Mixed memory runs"
    )
    for name in ("chat", "flow", "reader", "controls"):
        require(
            read(folder / f"{name}.json")["driver"] == read(path / f"{name}.json")["driver"],
            "Driver changed",
        )
    changed = compare_public(read(folder / "public.json"), read(path / "public.json"))
    return {
        "before": before,
        "author": source,
        "first": initial,
        **prior_builds(folder, pilot, read(path / "chat.json")),
        "fourth": fourth,
        "shipping_first": failed_shipping,
        "shipping_second": fallback_shipping,
        "interrupted_batches": partial["completed_batches"],
        "processes": processes,
        "ranking_changes_by_type": dict(changed),
        **final,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--local", type=Path, help="Cross-check private logs from one paired chat run"
    )
    group.add_argument(
        "--case",
        choices=[c["id"] for c in chat.cases()],
        help="Compare the pilot and release traces for one synthetic question",
    )
    args = parser.parse_args()
    if args.local:
        result = chat_metrics(read(args.local / "chat.json"), local=args.local)
    elif args.case:
        verify(args.folder)
        result = {
            k: explain(read(args.folder / f), args.case)
            for k, f in (
                ("first", "chat_first.json"),
                ("second", "chat_attempt2.json"),
                ("fourth", "chat.json"),
                ("release", "release/chat.json"),
            )
        }
    else:
        result = verify(args.folder)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
