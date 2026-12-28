"""Verify the paired summary experiment from public counters and redacted Live rows."""

import argparse
import asyncio
import json
import math
import re
from pathlib import Path

from scripts import audit_lightmem, benchmark_lightmem, lightmem_reference
from scripts.evidence_benchmark import digest
from scripts.lightmem_cases import ARCHIVE, ARMS, DATA, KINDS, fixtures
from scripts.memory_reference import require
from scripts.verify_tau_evidence import exact_mcnemar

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
            report["fixtures"] == DATA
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


def check_redis(writes, workers):
    from scripts import check_memory_workers, check_memory_writes

    require(
        writes["code"] == workers["code"] == APP and writes["redis"] == "docker",
        "Wrong storage configuration",
    )
    schedules = check_memory_writes.score(writes)
    processes = check_memory_workers.score(workers)
    require(
        schedules["passed"] == schedules["total"] and not processes["missing"],
        "Concurrent write loss",
    )
    require(
        digest(writes) == "08f2e2f809ce8456c13177dfa1edb72260bd38ae0cb4b79913b659b0451e60fc"
        and digest(workers) == "43541f91ec709804b0e449d0485b777f22d8567bdbe93c6afffa767186ddc92d",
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
        return {**total, "tokens": total["input_tokens"] + total["output_tokens"]}

    def latency(field):
        values = sorted(row[field] for row in items)
        return {k: values[math.ceil(p * len(values)) - 1] for k, p in (("p50", 0.5), ("p95", 0.95))}

    archive, recall = cost("archive_usage"), cost("recall_usage")
    return dict(
        n=len(items),
        archive=archive,
        recall=recall,
        calls=archive["requests"] + recall["requests"],
        total=archive["tokens"] + recall["tokens"],
        archive_ms=latency("archive_ms"),
        chat_ms=latency("chat_ms"),
        correct=sum(r["correct"] for r in items),
        supported=sum(r["supported"] for r in items),
    )


def change(rows, f):
    diffs = [int(f(r["adaptive"])) - int(f(r["standard"])) for r in rows]
    wins, losses = diffs.count(1), diffs.count(-1)
    return dict(wins=wins, losses=losses, p=exact_mcnemar(wins, losses))


def compare(rows):
    def saving(a, b):
        return round(100 * (1 - b / a), 4) if a else 0

    a, b = (arm_summary([r[arm] for r in rows]) for arm in ARMS)
    return dict(
        standard=a,
        adaptive=b,
        skipped=change(rows, lambda r: not r["archive_usage"]["requests"]),
        quality=change(rows, lambda r: r["correct"]),
        saved_pct=dict(
            summary_calls=saving(a["archive"]["requests"], b["archive"]["requests"]),
            summary_input=saving(a["archive"]["input_tokens"], b["archive"]["input_tokens"]),
            summary_tokens=saving(a["archive"]["tokens"], b["archive"]["tokens"]),
            total=saving(a["total"], b["total"]),
        ),
    )


def check_live(data, before, after, *, locked=True):
    require(
        {k: v for k, v in data.items() if k != "rows"}
        == dict(
            code=APP,
            fixtures=DATA,
            driver=DRIVER,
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
        require(digest(data) == CHECKSUMS["live"], "Archived result changed")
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


def local(folder, data):
    from scripts.verify_shipping import settings_for_run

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


def inspect_case(key, data, before, after):
    for i, row in enumerate(data["rows"]):
        if row["key"] == key:
            return dict(
                key=key,
                kind=row["kind"],
                arms={
                    arm: {
                        "calls": row[arm]["archive_usage"]["requests"],
                        "estimated_input": plan["business"][i]["tokens"],
                        "reported_input": row[arm]["archive_usage"]["input_tokens"],
                        "trace": row[arm]["trace"],
                        "correct": row[arm]["correct"],
                        "isolated": row[arm]["isolated"],
                        "writes": row[arm]["writes"],
                    }
                    for arm, plan in zip(ARMS, (before, after), strict=True)
                },
            )
    raise ValueError("Unknown case key")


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
    parser.add_argument("--case")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    record, before, first, after, live = (read(ARCHIVE / f"{k}.json") for k in CHECKSUMS)
    public = check_public(record, before, first, after)
    result = check_live(live, before, after)
    result["redis"] = check_redis(read(ARCHIVE / "writes.json"), read(ARCHIVE / "workers.json"))
    if args.replay:
        replay(record, before, after)
    if args.local:
        local(args.local, live)
    if args.case:
        print(json.dumps(inspect_case(args.case, live, before, after), indent=2))
    elif args.details:
        print(json.dumps({"estimates": public, "live": result}, indent=2))
    else:
        print("public windows", public["adaptive"]["public"])
        print("live", json.dumps({k: v for k, v in result.items() if k != "by_kind"}))
    require(result["passed"], "Summary cost or quality gate failed")


if __name__ == "__main__":
    main()
