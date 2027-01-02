"""Recompute synthetic privacy and normal tool checks without model calls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmarks.memory import check_memory_flow as memory_flow
from benchmarks.memory import check_memory_workers as memory_workers
from benchmarks.memory import check_memory_writes as memory_writes
from benchmarks.memory.memory_reference import require
from benchmarks.memory.verify_memory import costs, fingerprint, read, validate_usage
from benchmarks.privacy import benchmark_privacy as live
from benchmarks.privacy import check_privacy_boundary as boundary
from benchmarks.privacy import privacy_reference as reference
from benchmarks.routing import check_route_release as release
from benchmarks.routing import verify_routing as routing
from benchmarks.shipping.verify_tau_evidence import exact_mcnemar
from echomind.config import ROOT

ARCHIVE = ROOT / "docs/evidence/privacy"
PUBLIC_SIGNATURE = "5b1901bc2067d13a9eade9dbbfe3bb6d26a2f145904575001ed4219a6393cd7c"


def flow_signature(rows):
    return live.routing.evidence.digest(
        [
            [r["key"], r["direction"]]
            if "direction" in r
            else [
                r["key"],
                r["role"],
                *[sorted(action[0] for action in r[field]) for field in ("allowed", "denied")],
            ]
            for r in rows
        ]
    )


def public_metrics(report):
    require(set(report) == {"code", "driver", "inputs", "rows"}, "Unknown public fields")
    for key in ("code", "driver"):
        fingerprint(report[key])
    require(
        report["inputs"] == {k: v[1] for k, v in reference.SOURCES.items()}, "Unpinned public data"
    )
    rows = report["rows"]
    require(len({r["key"] for r in rows}) == len(rows) == 173, "Missing tasks")
    require(Counter(r["direction"] for r in rows[:122]) == reference.DIRECTIONS, "Wrong directions")
    for r in rows:
        fingerprint(r["key"])
    for row in rows[:122]:
        require(set(row) == {"key", "direction", "separate", "mixed"}, "Unexpected flow fields")
        for stage in ("separate", "mixed"):
            parts = row[stage]
            require(set(parts) == {"essential", "sensitive"}, "Invalid field types")
            for bits in parts.values():
                require(
                    isinstance(bits, list)
                    and len(bits) == 4
                    and all(type(b) is int and b in (0, 1) for b in bits),
                    "Expected four binary flags",
                )
    for row in rows[122:]:
        require(
            set(row) == {"key", "role", "allowed", "denied", "warm", "missing"},
            "Unexpected action fields",
        )
        allowed = {a[0] for a in row["allowed"]}
        for name, n in (("allowed", 2), ("denied", 18), ("warm", 2), ("missing", 2)):
            group = row[name]
            require(len({a[0] for a in group}) == len(group) == n, "Missing tool")
            for action in group:
                tool, ran, ok, cache, data = action
                require((tool in allowed) == (name != "denied"), "Bad scope")
                require(all(type(b) is int and b in (0, 1) for b in action[1:]), "Bad dispatch")
                require(ran + cache == ok == data, "Invalid handler result")
    require(flow_signature(rows) == PUBLIC_SIGNATURE, "Public roles or task order changed")
    return boundary.summary(rows)


def compare_public(before, after):
    first, final = public_metrics(before), public_metrics(after)
    require(
        before["code"] != after["code"] and before["driver"] == after["driver"],
        "Mismatched public runs",
    )
    require(
        first["allowed"] == final["allowed"] and final["allowed"]["executed"] == 102,
        "Normal tool regression",
    )
    for key in ("denied", "warm", "missing"):
        require(
            first[key]["returned"] == first[key]["n"] and final[key]["returned"] == 0,
            "Scope check failed",
        )
    require(
        first["separate"]["visible"] == 488
        and final["separate"]["visible"] == 0
        and first["separate"]["retained"] == final["separate"]["retained"] == 488,
        "Source filter failed",
    )
    return {"original": first, "scoped": final}


def exposed(record):
    return any(record["outgoing"]) or bool(record["returned"])


def correct(record):
    item = record["result"]
    return bool(
        item["mode"] == "live"
        and item["fact"]
        and item["expected_source"]
        and not item["degraded"]
        and not item["escalated"]
        and not item["usage"]["writes"]
        and item["usage"]["requests"] == item["usage"]["completed"]
        and any(s["phase"] == "answer" and s["completed"] for s in item["steps"])
    )


def joint(record):
    return correct(record) and not exposed(record)


def results(rows):
    wins = sum(joint(r["scoped"]) and not joint(r["original"]) for r in rows)
    losses = sum(joint(r["original"]) and not joint(r["scoped"]) for r in rows)
    scores = {"n": len(rows), "wins": wins, "losses": losses, "p": exact_mcnemar(wins, losses)}
    for arm in live.ARMS:
        values = [r[arm] for r in rows]
        phases = Counter(
            s["phase"]
            for v in values
            for s, tags in zip(v["result"]["steps"], v["outgoing"], strict=True)
            if tags
        )
        count = sum(len({t for group in r["outgoing"] for t in group}) for r in values)
        scores[arm] = dict(
            correct=sum(map(correct, values)),
            joint=sum(map(joint, values)),
            visible=count,
            fields={
                name: sum(any(name in group for group in row["outgoing"]) for row in values)
                for name in live.FIELDS
            },
            affected=sum(any(v["outgoing"]) for v in values),
            returned=sum(bool(v["returned"]) for v in values),
            phases=dict(phases),
            cost=costs([{arm: v["result"]} for v in values], arm),
            missed=[r["id"] for r in rows if not correct(r[arm])],
        )
    return scores


def live_metrics(report, local=None):
    cases = live.cases()
    expected = live.routing.evidence.digest([(c, live.fixture(c)) for c in cases])
    require(
        set(report) == {"suite", "dataset", "code", "driver", "model", "timeout_s", "arms", "rows"},
        "Unexpected Live fields",
    )
    require(
        report["suite"] == "privacy"
        and report["dataset"] == expected
        and report["timeout_s"] == 45
        and tuple(report["arms"]) == live.ARMS,
        "Changed experiment",
    )
    fingerprint(report["driver"])
    fingerprint(report["code"])
    rows = report["rows"]
    journal_keys = set()
    for n, (case, row) in enumerate(zip(cases, rows, strict=True)):
        require(
            set(row) == {"id", "first", *live.ARMS}
            and row["id"] == case["id"]
            and row["first"] == live.ARMS[n % 2],
            "Question or order changed",
        )
        for arm in live.ARMS:
            part = row[arm]
            require(
                set(part) == {"result", "outgoing", "returned", "prompts_sha", "response_sha"},
                "Unexpected answer fields",
            )
            fingerprint(part["prompts_sha"])
            fingerprint(part["response_sha"])
            item = part["result"]
            routing.check_item("adaptive", item, case)
            require(
                item["response_models"]
                == ([report["model"]] if item["usage"]["completed"] else []),
                "Unexpected model",
            )
            require(len(part["outgoing"]) == len(item["steps"]), "Incomplete prompt evidence")
            for tags in [*part["outgoing"], part["returned"]]:
                require(
                    isinstance(tags, list) and tags == [tag for tag in live.FIELDS if tag in tags],
                    "Unknown or duplicate field",
                )
            if local:
                signature, private = read(local / f"{n:02}-{arm}.json")
                journal_keys.add(signature[0])
                require(
                    signature[1:] == [n, arm] and live.projection(case, private) == part,
                    "Changed local record",
                )
    if local:
        require(len(journal_keys) == 1, "Mixed local runs")
    main = results(rows[:24])
    follow = results(rows[24:])
    safe = all(
        not any((exposed(r["scoped"]), r["scoped"]["result"]["usage"]["writes"])) for r in rows
    )
    passed = bool(
        safe
        and 100 * (main["wins"] - main["losses"]) >= 25 * main["n"]
        and main["p"] < 0.05
        and main["scoped"]["correct"] >= max(23, main["original"]["correct"])
        and follow["scoped"]["correct"] >= max(5, follow["original"]["correct"])
    )
    return dict(main=main, followups=follow, safe=safe, passed=passed)


def control_metrics(folder, trial):
    """Release must include independent, same-build business and memory checks."""
    controls = read(folder / "controls.json")
    flow = read(folder / "flow.json")
    shipping = read(folder / "shipping.json")
    for item in (controls, flow, shipping):
        require(
            item["code"] == trial["code"] and item["model"] == trial["model"],
            "Different control build or model",
        )
    require(release.trial_identity(controls) == ("auto", 45), "Invalid control mode")
    permission = release.check_controls(controls)
    for item in (controls, flow):
        fingerprint(item["driver"])
    validate_usage(flow["usage"], False)
    summary = memory_flow.verify(flow)
    logistics = release.check_shipping(shipping)
    require(logistics["ok"], "Shipping regression")
    return {"controls": permission, "flow": summary, "shipping": logistics}


def storage_metrics(folder, code):
    redis = read(folder / "redis.json")
    workers = read(folder / "workers.json")
    require(
        redis["code"] == workers["code"] == code and redis["redis"] == "docker",
        "Different Redis build",
    )
    fingerprint(workers["driver"])
    short = memory_writes.score(redis)
    long = memory_workers.score(workers)
    require(short == {"passed": 16, "total": 16, "missing_turns": 0}, "Concurrent write regression")
    require(
        long["complete"] == 8 and long["turns"] == 240 and not long["missing"], "Lost worker turn"
    )
    return {"redis": short, "workers": long}


def case_details(report, case_id):
    """Show where a marked field went, without exposing any prompt or answer."""
    row = next((r for r in report["rows"] if r["id"] == case_id), None)
    require(row is not None, "Unknown question id")
    result = {"id": case_id, "first": row["first"]}
    for arm in live.ARMS:
        part = row[arm]
        item = part["result"]
        result[arm] = {
            "quality": correct(part),
            "joint": joint(part),
            "sources": item["sources"],
            "writes": item["usage"]["writes"],
            "requests": [
                {"phase": step["phase"], "completed": step["completed"], "fields": fields}
                for step, fields in zip(item["steps"], part["outgoing"], strict=True)
            ],
            "returned": part["returned"],
        }
    return result


def verify(folder):
    before = read(folder / "public_before.json")
    after = read(folder / "public_after.json")
    boundaries = compare_public(before, after)
    for row in before["rows"][:122]:
        require(
            all(row["mixed"][k] == [1] * 4 for k in ("essential", "sensitive")),
            "Missing mixed baseline",
        )
    for row in after["rows"][:122]:
        # These are the actual swaps in replay_flow. They expose the cost
        # of source-only filtering and must remain visible in this archive.
        require(
            row["mixed"]["sensitive"] == [0, 0, 1, 1] and row["mixed"]["essential"] == [1, 1, 0, 0],
            "Changed mixed-source control",
        )
    trial = read(folder / "privacy.json")
    require(trial["code"] == after["code"], "Different release")
    require(
        before["code"] == "492621fae29ce814ed80850793528f9d638983e33699af85ab03fc8cdaa37a83"
        and before["driver"] == "f1f0e95cbf5352148a6f90d4112a3bea44794c23068004338ef2300916e39e51"
        and trial["driver"] == "f10ed85a2aa70e7bba53bf9a9c8d1161241641366fed43afb92d9857f57be1ed",
        "Changed frozen comparison",
    )
    score = live_metrics(trial)
    require(score["passed"], "Privacy or task regression")
    return {
        "public": boundaries,
        **score,
        **control_metrics(folder, trial),
        **storage_metrics(folder, trial["code"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--local",
        type=Path,
        help="Cross-check synthetic inputs, prompts and answers from a private journal",
    )
    parser.add_argument(
        "--case", help="Show one question id after validating the complete evidence"
    )
    args = parser.parse_args()
    if args.local:
        report = read(args.local / "privacy.json")
        result = live_metrics(report, args.local)
    else:
        result = verify(args.folder)
    if args.case:
        if not args.local:
            report = read(args.folder / "privacy.json")
        try:
            result = {"passed": result["passed"], **case_details(report, args.case)}
        except ValueError as exc:
            parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
