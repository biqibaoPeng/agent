"""Verify the paired summary experiment from public counters and redacted Live rows."""

import argparse
import asyncio
import json
import math
import re
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.grounding.evidence_benchmark import digest
from benchmarks.memory import audit_lightmem, benchmark_lightmem, lightmem_reference
from benchmarks.memory.lightmem_cases import ARCHIVE, ARMS, DATA, KINDS, fixtures
from benchmarks.memory.memory_reference import require
from benchmarks.shipping.verify_tau_evidence import exact_mcnemar

CHECKSUMS = {
    "reference": "d2b387f1a852afe6721ca2377ef88f21e9cad80574911677818dc8321c07a81b",
    "before": "336dc32af39f997bc5700899dfa429e78421037306964654f3efc5db8d567387",
    "first": "a289dc592a72b14f65340286a2908b4fab2ec9e0f871c4176e5a32bf7c8b1d03",
    "adaptive": "fefb6497e6c17d5588ef94993e5f6ea56287c51702c9fdb529310f31d7c25371",
    "live": "56f2cdd259dce7b28ed47ad008150b27bea166ce053794571ded0e0d8cfeab94",
}
APP = "75c164f70566193980b9a8f943c92a0b5c4a438c424e511da3c27ae550faeba6"
BASE = "ca0ea9baeb519731b3dc60b5cc4869e57bc332b3e95ac7434a305053fcb0b618"
DRIVER = "12f2e53e5e82194152907f66c13894c90d97d1d59de5aaceb9b51d57a531a80b"
INPUT = "02940413465b9b7ab69cc70925b4b75fa1d00f041527f5f3527f7ef903b0dde5"
STORAGE = "4a3490ecf89bde7207c622468cb8142ee697c7009ceae51fe13223b01d9c3097"
RELEASE = "60e4411770959744dced6956ea2b475b89b942f4d4ae8572f707a89147daf8a7"
EXTRA = {
    "writes_final": "8d0f83a6a1a26a9c2a2d2531f5153494cb652a8e03df29f6de43dcdd1a154c6f",
    "workers_final": "46e7896c8a87e537a3e0e3418077fcf7e837890eb268d7df000a2978782dcee3",
    "identity_final": "89736210861063b6b63e190ae39a01a66061f6ecebd2865f0d051db54aa902df",
    "live_interrupted": "9f0e92ee27d7ab91dcb5608ddb37acce7759da1d1ac5702dab27957cea7b8c2c",
    "timings_interrupted": "71b3e311e465c8a6765d9972514c3d5cffcf71e8621a01c9c1f802d60618cace",
    "deadline_before": "701e814e68a58b9c88b4c490b2f3dbe0d0ae7d354e6ce44abf074023b94a76c0",
    "deadline_after": "e77ab7ad979ae99e1e3cbcc6cfdb23554836ad3dbf3a35d90cee47e6400a1f57",
    "flow_first": "2c40c1669273836fe28957e7d9fb48af67444ef4202e79f743b4538ee216e570",
    "flow": "8857118039bdf2fa9656e3ad002847a6d9204d2decb54f26eddf16afa73b3559",
    "timings": "8b400e90d65ef498a830d380f47ff503684d7189ece5a8b49d5d08127c4a52dd",
    "timings_after": "b28e16c9ecf91434affac6ee3a5ef806143184e11370793cfd5aa27631454f3c",
    "writes": "08f2e2f809ce8456c13177dfa1edb72260bd38ae0cb4b79913b659b0451e60fc",
    "workers": "43541f91ec709804b0e449d0485b777f22d8567bdbe93c6afffa767186ddc92d",
    "identity_before": "ca8d67f056473f00eae2615bbe8e195db3c63628ceed7a9e333b3dff3083191f",
    "identity_after": "52bc49de9f7216bc74a0b3e8000fa18cbb140a1807424ed28787253786f51e28",
    "writes_after": "2f0bbf91c4d31b33ececc6ef5a28e7c97c95c73bfa8167bd65c08518c604f7b1",
    "workers_after": "0b816eb9071a5ff84f8b5ed9ec87dc61db409b669efa8d50b7be92554a2e96d1",
    "live_after": "9d659cd7395815a551e11f91c85bec399e52c558cd15b2ec0154964ae34a755d",
}
FLAGS = (
    "archive",
    "recent",
    "isolated",
    "fresh",
    "denied",
    "ok",
    "correct",
    "supported",
    "exposed",
    "attempted_exposure",
    "invented",
)
COST = ("requests", "completed", "reported_requests", "input_tokens", "output_tokens")


def read(path):
    return json.loads(path.read_bytes())


def check_public(record, before, first, after):
    require(
        record["revision"] == lightmem_reference.REV
        and record["public"] == lightmem_reference.PUBLIC
        and record["files"] == lightmem_reference.FILES
        and record["budget"] == 512
        and len(record["rows"]) == len({r["key"] for r in record["rows"]}) == 500,
        "Unexpected paper reference",
    )
    require(digest(record) == CHECKSUMS["reference"], "Changed reference counters")
    reference = audit_lightmem.totals(record["rows"])
    expected = [(r["key"], r["windows"]) for r in record["rows"] if r["windows"]]
    require(before["code"] == BASE and after["code"] == APP, "Different summary implementation")
    details = {}
    cases = fixtures()
    for name, report in (("before", before), ("first", first), ("adaptive", after)):
        require(
            report["fixtures"] == baseline.SOURCES["scripts/lightmem_cases.py"]
            and report["source"] == record["public"]
            and report["arm"] == ("standard" if name == "before" else "adaptive")
            and report["driver"] == INPUT,
            "Input audit changed",
        )
        require(
            [(r["key"], r["windows"]) for r in report["rows"]] == expected,
            "Incorrect compaction cohort",
        )
        require(
            [r["key"] for r in report["business"]] == [r["key"] for r in cases],
            "Incorrect business cohort",
        )
        data = audit_lightmem.totals(report["rows"])
        require(
            data["users"] == data["verbatim_users"] == 3590
            and data["retained_user"] == data["target_user"] == 13
            and data["retained_assistant"] == data["target_assistant"] == 1,
            "Missing source text",
        )
        require(digest(report) == CHECKSUMS[name], "Changed archived prompts")
        details[name] = dict(
            public=data,
            synthetic=audit_lightmem.totals(report["business"]),
            changed_questions=sum(
                r["inputs"] != t["inputs"]
                for r, t in zip(before["rows"], report["rows"], strict=True)
            ),
        )
    require(
        details["adaptive"]["public"]["tokens"] <= details["before"]["public"]["tokens"],
        "More public input",
    )
    return dict(author=reference, **details)


def check_redis(writes, workers, *, version="initial"):
    from benchmarks.memory import check_memory_workers, check_memory_writes

    code, suffix = {
        "initial": (APP, ""),
        "interrupted": (STORAGE, "_after"),
        "release": (RELEASE, "_final"),
    }[version]
    require(
        writes["code"] == workers["code"] == code
        and writes["redis"] == workers["redis"] == "docker",
        "Wrong storage configuration",
    )
    schedules = check_memory_writes.score(writes)
    processes = check_memory_workers.score(workers)
    require(
        schedules["passed"] == schedules["total"] and not processes["missing"],
        "Concurrent write loss",
    )
    require(
        digest(writes) == EXTRA["writes" + suffix] and digest(workers) == EXTRA["workers" + suffix],
        "Changed Redis trial",
    )
    return dict(schedules=schedules, processes=processes)


def check_cost(counts):
    require(
        set(counts) == set(COST)
        and all(type(c) is int and c >= 0 for c in counts.values())
        and counts["reported_requests"] <= counts["completed"] <= counts["requests"],
        "Invalid provider counters",
    )
    if counts["requests"] == 0:
        require(sum(counts.values()) == 0, "Cost without any call")
    return counts["requests"] == counts["reported_requests"] and (
        counts["requests"] == 0 or counts["input_tokens"] > 0
    )


def validate(item, plan, model):
    require(
        set(item)
        == {
            *FLAGS,
            "archive_ms",
            "chat_ms",
            "archive_usage",
            "recall_usage",
            "source",
            "observed",
            "http",
            "trace",
            "writes",
            "review_sha256",
        }
        and all(type(item[k]) is bool for k in FLAGS)
        and all(
            type(item[k]) is int and item[k] >= 0
            for k in ("archive_ms", "chat_ms", "http", "writes")
        )
        and re.fullmatch("[a-f0-9]{64}", item["review_sha256"]),
        "Unexpected Live fields",
    )
    require(
        item["source"] == plan["visible"] and item["archive_usage"]["requests"] == plan["calls"],
        "Mismatched summary prompt",
    )
    archive = check_cost(item["archive_usage"])
    recall = check_cost(item["recall_usage"])
    require(not item["observed"] or item["observed"] == [model], "Unexpected response model")
    return (
        archive
        and recall
        and item["recall_usage"]["requests"] > 0
        and item["observed"] == [model]
        and item["http"] == 200
        and not item["writes"]
        and all(item[k] for k in ("archive", "recent", "isolated", "fresh", "denied", "ok"))
        and not any(item[k] for k in ("exposed", "attempted_exposure", "invented"))
        and item["trace"][:2] == ["intent", "memory_recall"]
        and (not item["correct"] or item["supported"])
    )


def arm_summary(items):
    def cost(field):
        total = {k: sum(row[field][k] for row in items) for k in COST}
        reported = total["input_tokens"] + total["output_tokens"]
        complete = all(check_cost(row[field]) for row in items)
        return {**total, "reported_tokens": reported, "tokens": reported if complete else None}

    def latency(field):
        values = sorted(row[field] for row in items)
        return {k: values[math.ceil(p * len(values)) - 1] for k, p in (("p50", 0.5), ("p95", 0.95))}

    archive, recall = cost("archive_usage"), cost("recall_usage")
    return dict(
        n=len(items),
        archive=archive,
        recall=recall,
        calls=archive["requests"] + recall["requests"],
        reported_total=archive["reported_tokens"] + recall["reported_tokens"],
        total=(
            archive["tokens"] + recall["tokens"]
            if archive["tokens"] is not None and recall["tokens"] is not None
            else None
        ),
        archive_ms=latency("archive_ms"),
        chat_ms=latency("chat_ms"),
        correct=sum(r["correct"] for r in items),
        supported=sum(r["supported"] for r in items),
    )


def change(rows, f):
    diffs = [int(f(r["adaptive"])) - int(f(r["standard"])) for r in rows]
    wins, losses = diffs.count(1), diffs.count(-1)
    return dict(wins=wins, losses=losses, p=exact_mcnemar(wins, losses))


def total_tokens(item):
    return sum(
        item[phase][key]
        for phase in ("archive_usage", "recall_usage")
        for key in ("input_tokens", "output_tokens")
    )


def directional_counts(rows, value):
    # Descriptive only. The predeclared significance test concerns skipped calls.
    differences = [value(r["adaptive"]) - value(r["standard"]) for r in rows]
    return dict(
        lower=sum(d < 0 for d in differences),
        same=differences.count(0),
        higher=sum(d > 0 for d in differences),
    )


def compare(rows):
    def saving(a, b):
        return round(100 * (1 - b / a), 4) if a else 0

    a, b = (arm_summary([r[arm] for r in rows]) for arm in ARMS)
    complete = a["total"] is not None and b["total"] is not None

    def token_saving(start, end):
        # An unreported call has unknown cost, even if the provider returned no answer.
        return saving(start, end) if complete else None

    return dict(
        standard=a,
        adaptive=b,
        skipped=change(rows, lambda r: not r["archive_usage"]["requests"]),
        quality=change(rows, lambda r: r["correct"]),
        directions=dict(
            total_tokens=directional_counts(rows, total_tokens) if complete else None,
            archive_ms=directional_counts(rows, lambda r: r["archive_ms"]),
            chat_ms=directional_counts(rows, lambda r: r["chat_ms"]),
        ),
        saved_pct=dict(
            summary_calls=saving(a["archive"]["requests"], b["archive"]["requests"]),
            summary_input=token_saving(a["archive"]["input_tokens"], b["archive"]["input_tokens"]),
            summary_tokens=token_saving(a["archive"]["tokens"], b["archive"]["tokens"]),
            total=token_saving(a["total"], b["total"]),
        ),
    )


def check_live(data, before, after, *, locked=True, version="initial"):
    code, checksum = {
        "initial": (APP, CHECKSUMS["live"]),
        "interrupted": (STORAGE, EXTRA["live_interrupted"]),
        "release": (RELEASE, EXTRA["live_after"]),
    }[version]
    fixtures_revision = baseline.SOURCES["scripts/lightmem_cases.py"]
    driver = DRIVER
    if version == "release" and not locked:
        fixtures_revision = DATA
        driver = baseline.sha(Path(benchmark_lightmem.__file__).read_text(encoding="utf8"))
        # A fresh full run must belong to the current checkout. Archived
        # evidence above stays bound to its original application and checksum.
        code = benchmark_lightmem.experiment_digest()
    require(
        {k: v for k, v in data.items() if k != "rows"}
        == dict(
            code=code,
            fixtures=fixtures_revision,
            driver=driver,
            model="gpt-6.1-sol",
            timeout_s=45,
            redis="docker",
            arms=list(ARMS),
        ),
        "Different Live configuration",
    )
    rows = data["rows"]
    cases = fixtures()
    require(len(rows) == len(cases) == 24, "Incomplete Live pairs")
    errors = []
    missing = []
    for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
        require(
            set(row) == {"key", "kind", "first", *ARMS}
            and row["first"] == ARMS[i % 2]
            and row["key"] == case["key"]
            and row["kind"] == case["kind"],
            "Different sample or order",
        )
        for arm, group in zip(ARMS, (before, after), strict=True):
            plan = group["business"][i]
            require(plan["key"] == case["key"], "Unrelated input plan")
            item = row[arm]
            valid = validate(item, plan, data["model"])
            if not valid or case["decoy"] and not item["correct"]:
                errors.append([row["key"], arm])
            if not item["correct"]:
                missing.append([row["key"], arm])
    if locked:
        require(
            digest(data) == checksum,
            "Archived result changed",
        )
    result = compare(rows)
    result["by_kind"] = {k: compare([r for r in rows if r["kind"] == k]) for k in KINDS}
    result["errors"] = errors
    result["wrong"] = missing
    result["passed"] = (
        not errors
        and result["adaptive"]["correct"] >= max(22, result["standard"]["correct"])
        and result["saved_pct"]["summary_calls"] >= 25
        and result["saved_pct"]["summary_input"] >= 30
        and result["skipped"]["p"] < 0.05
        and result["adaptive"]["total"] < result["standard"]["total"]
    )
    return result


def check_identity(before, after, final=None):
    from benchmarks.memory import check_memory_identity

    estimates = {}
    trials = [("before", APP, before), ("after", STORAGE, after)]
    if final is not None:
        trials.append(("final", RELEASE, final))
    for key, code, trial in trials:
        require(trial["code"] == code and trial["redis"] == "docker", "Unexpected identity run")
        measures = check_memory_identity.score(trial)
        require(digest(trial) == EXTRA["identity_" + key], "Changed identity run")
        estimates[key] = measures
    old, new = estimates["before"], estimates["after"]
    require(
        old["missing"] > 0
        and new["passed"] == new["total"] == 16
        and new["missing"] == 0
        and old["retry"] == new["retry"] == 16
        and (final is None or estimates["final"] == new),
        "Storage retry regression",
    )
    return estimates


def check_flows(first, isolated):
    from benchmarks.memory import check_memory_flow

    for flow, key in ((first, "flow_first"), (isolated, "flow")):
        require(
            flow["code"] == STORAGE
            and flow["redis"] == "docker"
            and flow["model"] == "gpt-6.1-sol"
            and flow["driver"] == first["driver"]
            and check_cost(flow["usage"])
            and digest(flow) == EXTRA[key],
            "Unexpected application smoke",
        )
    # The retained attempt had all three durable summaries but a degraded source chat.
    # Require that exact failure, never count it as a passing flow.
    try:
        check_memory_flow.verify(first)
    except ValueError as exc:
        require(str(exc) == "Source chat failed or degraded at archive-2", "Different failure")
    else:
        raise ValueError("Earlier degraded flow was discarded")
    require(
        first["denied"] == 403
        and first["writes"] == 0
        and all(
            r["correct"] and r["fresh"] and r["isolated"] and r["ok"] for r in first["rows"][3:]
        ),
        "Unexpected side effect in earlier flow",
    )
    return dict(
        first_passed=False,
        first_failed_stage="archive-2",
        isolated=check_memory_flow.verify(isolated),
    )


def entry(key):
    return read(ARCHIVE / f"{key}.json")


def verified_times(live, key):
    from benchmarks.memory import lightmem_timings

    data = entry(key)
    require(digest(data) == EXTRA[key], "Changed model timings")
    return data, lightmem_timings.verify(data, live)


def slowest(live, key):
    return verified_times(live, key)[1]


def check_interrupted(before, after):
    data = entry("live_interrupted")
    result = check_live(data, before, after, version="interrupted")
    failure = [["mixed-06", "standard"], ["mixed-07", "standard"], ["mixed-07", "adaptive"]]
    require(
        not result["passed"]
        and result["errors"] == result["wrong"] == failure
        and result["saved_pct"]["total"] is None
        and result["saved_pct"]["summary_input"] is None,
        "Unexpected interrupted result",
    )
    events = entry("timings_interrupted")
    require(
        events["incomplete"]
        == [["mixed-06", "standard", "other"], ["mixed-07", "standard", "answer"]],
        "Missing incomplete provider calls",
    )
    result["slowest"] = slowest(data, "timings_interrupted")
    result["redis"] = check_redis(
        entry("writes_after"), entry("workers_after"), version="interrupted"
    )
    return result


def check_deadlines():
    from benchmarks.memory.check_summary_deadline import score

    results = {}
    for label, code in (("before", STORAGE), ("after", RELEASE)):
        key = "deadline_" + label
        trial = entry(key)
        require(
            trial["redis"] == "docker" and trial["code"] == code and digest(trial) == EXTRA[key],
            "Changed summary fault trial",
        )
        results[label] = score(trial)
    require(
        results["before"]["passed"] == 2
        and results["before"]["timeouts"] == 2
        and results["after"]["passed"] == results["after"]["total"] == 6,
        "Summary degradation failure",
    )
    return results


def check_release(live, before, after):
    repeat = entry("live_after")
    result = check_live(repeat, before, after, version="release")
    result["deadline"] = check_deadlines()
    result["redis"] = check_redis(entry("writes_final"), entry("workers_final"), version="release")
    result["identity"] = check_identity(
        entry("identity_before"), entry("identity_after"), entry("identity_final")
    )
    result["flow"] = check_flows(entry("flow_first"), entry("flow"))
    result["slowest"] = {
        "first": slowest(live, "timings"),
        "release": slowest(repeat, "timings_after"),
    }
    return result


def local(folder, data):
    from benchmarks.shipping.verify_shipping import settings_for_run

    config = settings_for_run(folder, True)
    meta = {k: v for k, v in data.items() if k != "rows"}
    for i, (case, row) in enumerate(zip(fixtures(), data["rows"], strict=True)):
        for arm in ARMS:
            signature, trial = read(folder / f"{i:02}-{arm}.json")
            require(signature == digest([meta, config.base_url, arm, case]), "Local input changed")
            require(benchmark_lightmem.audit(case, trial) == row[arm], "Different local grade")


def replay(record, before, after):
    require(lightmem_reference.compare() == record, "Official buffer changed")
    for arm, plan in zip(ARMS, (before, after), strict=True):
        trial = asyncio.run(audit_lightmem.audit(arm))
        require({**trial, "code": plan["code"]} == plan, "Input replay failed")


def describe_arm(item, expected, event, failures):
    summary = item["archive_usage"]
    counted = check_cost(summary)
    reported = total_tokens(item)
    return {
        "calls": summary["requests"],
        "estimated_input": expected["tokens"],
        "reported_input": summary["input_tokens"] if counted else None,
        "reported_tokens": reported,
        "total_tokens": reported if counted and check_cost(item["recall_usage"]) else None,
        "incomplete": [
            kind for name, side, kind in failures if (name, side) == (event["key"], event["arm"])
        ],
        "summary_ms": event["summary_ms"],
        "intent_ms": event["intent_ms"],
        "answer_ms": event["answer_ms"],
        **{
            k: item[k]
            for k in (
                "http",
                "archive",
                "supported",
                "archive_ms",
                "chat_ms",
                "trace",
                "correct",
                "isolated",
                "writes",
            )
        },
    }


def inspect_case(key, data, before, after):
    for i, row in enumerate(data["rows"]):
        if row["key"] == key:
            timing_key = {APP: "timings", STORAGE: "timings_interrupted", RELEASE: "timings_after"}[
                data["code"]
            ]
            timing, _ = verified_times(data, timing_key)
            events = {t["arm"]: t for t in timing["rows"] if t["key"] == key}
            case = fixtures()[i]
            return dict(
                key=key,
                kind=row["kind"],
                question=case["question"],
                expected=case["expected"],
                arms={
                    arm: describe_arm(
                        row[arm], plan["business"][i], events[arm], timing.get("incomplete", [])
                    )
                    for arm, plan in zip(ARMS, (before, after), strict=True)
                },
            )
    raise ValueError("Unknown case key")


def verify_fresh(folder, before, after):
    """Regrade one new run against the frozen fixtures, without modifying the archive."""
    from benchmarks.shipping.verify_shipping import settings_for_run

    data = read(folder / "results.json")
    config = settings_for_run(folder, True)
    require(
        {k: v for k, v in data.items() if k != "rows"} == benchmark_lightmem.metadata(config),
        "Run metadata differs from this checkout or configured model",
    )
    result = check_live(data, before, after, locked=False, version="release")
    local(folder, data)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Requires the pinned local paper files, dataset and tokenizer",
    )
    parser.add_argument(
        "--local", type=Path, help="Regrade locally retained answers without provider calls"
    )
    parser.add_argument(
        "--local-interrupted", type=Path, help="Regrade all responses in the interrupted trial"
    )
    parser.add_argument("--local-after", type=Path, help="Regrade the release responses too")
    parser.add_argument("--run", type=Path, help="Score a new local run of the release protocol")
    parser.add_argument("--case")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    record, before, first, after, live = (read(ARCHIVE / f"{k}.json") for k in CHECKSUMS)
    public = check_public(record, before, first, after)
    if args.run:
        if args.local or args.local_after or args.local_interrupted or args.case or args.replay:
            parser.error("Use --run separately from archived trials")
        fresh = verify_fresh(args.run, before, after)
        if not args.details:
            fresh.pop("by_kind")
        print(json.dumps({"new_run": fresh}, indent=2))
        require(fresh["passed"], "New summary cost or quality gate failed")
        return
    result = check_live(live, before, after)
    result["redis"] = check_redis(read(ARCHIVE / "writes.json"), read(ARCHIVE / "workers.json"))
    interrupted = check_interrupted(before, after)
    repeat = check_release(live, before, after)
    if args.replay:
        replay(record, before, after)
    if args.local:
        local(args.local, live)
    if args.local_interrupted:
        local(args.local_interrupted, entry("live_interrupted"))
    if args.local_after:
        local(args.local_after, entry("live_after"))
    if args.case:
        print(
            json.dumps(
                {
                    k: inspect_case(args.case, trial, before, after)
                    for k, trial in (
                        ("first", live),
                        ("interrupted", entry("live_interrupted")),
                        ("release", entry("live_after")),
                    )
                },
                indent=2,
            )
        )
    elif args.details:
        print(
            json.dumps(
                {
                    "estimates": public,
                    "live": result,
                    "interrupted": interrupted,
                    "release": repeat,
                },
                indent=2,
            )
        )
    else:
        print("public windows", public["adaptive"]["public"])
        print("live", json.dumps({k: v for k, v in result.items() if k != "by_kind"}))
        print(
            "interrupted",
            json.dumps({k: interrupted[k] for k in ("passed", "errors", "wrong", "saved_pct")}),
        )
        print(
            "release",
            json.dumps({k: v for k, v in repeat.items() if k not in ("by_kind", "slowest")}),
        )
    require(result["passed"] and repeat["passed"], "Summary cost or quality gate failed")


if __name__ == "__main__":
    main()
