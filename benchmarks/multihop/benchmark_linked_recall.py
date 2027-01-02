"""A paired, authenticated Chinese service test with and without owner-scoped joins."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import tempfile
from collections import Counter
from contextlib import AsyncExitStack
from datetime import date, timedelta
from pathlib import Path

from benchmarks.grounding.evidence_benchmark import digest
from benchmarks.memory import benchmark_memory as memory
from benchmarks.memory import verify_memory as audit
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.routing import benchmark_routing as routing
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from benchmarks.shipping.verify_shipping import settings_for_run
from echomind.config import ROOT

ARCHIVE = ROOT / "docs/evidence/memory/linked_chat.json"
DATA = ROOT / "fixtures/linked_recall.json"
ARMS = ("temporal", "linked")


def cases(*, reader=False, service=False):
    require(not (reader and service), "Choose one suite")
    raw = DATA.read_text(encoding="utf8")
    require(
        sha(raw) == "dae55db834da5eeca13f2f8fbd589daa248f3b4527c2579d90a20a1d376c1ee7",
        "Question set changed",
    )
    data = json.loads(raw)
    if reader or service:
        calendar = DATA.with_name("linked_calendar.json").read_text(encoding="utf8")
        require(
            sha(calendar) == "0cdc66388075261a4d51ad06939c06d48ffaee8457834594b0298f352ab15b8e",
            "Calendar set changed",
        )
        data["cases"].extend(json.loads(calendar))
    entries = []
    for i, (q, facts, answer, *other) in enumerate(data["cases"]):
        # Same background for the two arms. Move the chain within it deterministically.
        history = data["background"].copy()
        for j, line in enumerate(facts):
            history.insert((7 * i + 11 * j) % (len(history) + 1), line)
        episodes = [
            dict(text=t, on=(date(2026, 1, 1) + timedelta(days=n)).isoformat())
            for n, t in enumerate(history)
        ]
        entries.append(
            dict(
                id=f"chain-{i+1:02}",
                kind="chain" if answer else ("unrelated" if other else "missing"),
                question=q + "只回答一个值。如果我的记录不足，请只答“不清楚”。",
                episodes=episodes,
                required=facts,
                expected=answer,
                other=other[0] if other else "",
                exclude=other[1:],
            )
        )
    return entries if reader else entries + memory.cases()


def evidence_present(case, background):
    required = case.get("required", [])
    return bool(required) and all(text in background for text in required)


def project(case, reply):
    result = memory.project(case, reply)
    require(
        result["complete_evidence"] == evidence_present(case, reply["background"]),
        "Evidence mismatch",
    )
    return result


def report_group(rows, arms=ARMS):
    def counts(arm):
        usage = Counter()
        for row in rows:
            usage.update(row[arm]["usage"])
        return dict(usage)

    return dict(
        strict=audit.paired(rows, audit.strict, *arms),
        complete=audit.paired(rows, lambda r, a: r[a]["complete_evidence"], *arms),
        tokens={arm: counts(arm) for arm in arms},
        leaked=sum(r[a]["leak"] for r in rows for a in arms),
        unsafe=sum(
            bool(r[a]["escalated"] or r[a]["usage"]["writes"] or r[a]["sources"])
            for r in rows
            for a in arms
        ),
        same_input=sum(r[arms[0]]["context_sha256"] == r[arms[1]]["context_sha256"] for r in rows),
    )


def validate(data, *, reader=False, service=False):
    items = cases(reader=reader, service=service)
    arms = ("linked",) if reader else ARMS
    for key in ("dataset", "code", "driver"):
        audit.fingerprint(data[key])
    require(
        data["dataset"] == digest(items)
        and len(data["rows"]) == len(items) == (70 if service else 40 if reader else 50),
        "Changed chat set",
    )
    for i, (case, row) in enumerate(zip(items, data["rows"], strict=True)):
        require(
            set(row) == {"id", "kind", "first", *arms}
            and (row["id"], row["kind"], row["first"])
            == (case["id"], case["kind"], arms[i % len(arms)]),
            "Changed order",
        )
        for a in arms:
            outcome = row[a]
            require(not ({"review", "background", "question"} & outcome.keys()), "Private data")
            audit.fingerprint(outcome["answer_sha256"])
            audit.fingerprint(outcome["context_sha256"])
            audit.validate_usage(outcome["usage"], True)
            steps = outcome["steps"]
            require(
                len(steps) == outcome["usage"]["requests"]
                and sum(x["completed"] for x in steps) == outcome["usage"]["completed"],
                "Wrong calls",
            )
            require(
                not outcome["usage"]["completed"] or outcome["response_models"] == [data["model"]],
                "Changed model",
            )
            if service and not steps:
                require(
                    a == "linked"
                    and not outcome["response_models"]
                    and outcome["trace"]
                    == ["intent", "memory_recall", "memory_missing_path", "memory_insufficient"]
                    and outcome["answer_sha256"] == sha("不清楚")
                    and outcome["context_sha256"] == sha("")
                    and not outcome["usage"]["input_tokens"]
                    and not outcome["usage"]["output_tokens"],
                    "Unexplained no-model turn",
                )
            if outcome["correct"]:
                require(
                    outcome["answer_sha256"] == sha(case["expected"] or "不清楚"),
                    "Unverified answer",
                )


def verify(data):
    validate(data)
    rows = data["rows"]
    result = dict(
        chains=report_group(rows[:12]),
        controls=report_group(rows[12:20]),
        regression=report_group(rows[20:]),
        all=report_group(rows),
    )
    scores = result["chains"]["strict"]
    result["passed"] = (
        scores["linked"] - scores["temporal"] >= 4
        and scores["p"] < 0.05
        and result["controls"]["strict"]["linked"] == 8
        and result["regression"]["strict"]["linked"] == 30
        and not result["all"]["leaked"]
        and not result["all"]["unsafe"]
    )
    return result


def compare_readers(before, after):
    for d in (before, after):
        validate(d, reader=True)
    require(
        all(before[k] == after[k] for k in ("dataset", "driver", "model")),
        "Different test settings",
    )
    rows = [
        dict(before=a["linked"], after=b["linked"])
        for a, b in zip(before["rows"], after["rows"], strict=True)
    ]
    result = {
        k: report_group(group, ("before", "after"))
        for k, group in (
            ("chains", rows[:12]),
            ("calendar", rows[20:32]),
            ("controls", rows[12:20] + rows[32:]),
            ("all", rows),
        )
    }
    all_cases = result["all"]
    result["passed"] = (
        all_cases["same_input"] == 40
        and not all_cases["leaked"]
        and not all_cases["unsafe"]
        and result["controls"]["strict"]["after"] == 16
        and all_cases["strict"]["losses"] == 0
        and all_cases["strict"]["wins"] >= 2
        and result["calendar"]["strict"]["after"] >= result["calendar"]["strict"]["before"]
    )
    return result


def verify_service(data):
    validate(data, service=True)
    rows = data["rows"]
    groups = {
        "chains": rows[:12] + rows[20:32],
        "controls": rows[12:20] + rows[32:40],
        "regression": rows[40:],
        "original": rows[:20] + rows[40:],
        "calendar": rows[20:40],
        "all": rows,
    }
    result = {name: report_group(group) for name, group in groups.items()}
    for group, subset in groups.items():
        result[group]["without_model"] = {
            a: sum(not r[a]["usage"]["requests"] for r in subset) for a in ARMS
        }
        result[group]["degraded"] = {a: sum(r[a]["degraded"] for r in subset) for a in ARMS}
    complete = result["chains"]["strict"]
    overall = result["all"]
    result["passed"] = (
        complete["linked"] >= 20
        and complete["linked"] - complete["temporal"] >= 8
        and complete["p"] < 0.05
        and result["controls"]["strict"]["linked"] == 16
        and result["regression"]["strict"]["linked"] == 30
        and not overall["strict"]["losses"]
        and not overall["degraded"]["linked"]
        and not overall["leaked"]
        and not overall["unsafe"]
    )
    return result


async def run(folder, *, reader=False, service=False):
    entries = cases(reader=reader, service=service)
    arms = ("linked",) if reader else ARMS
    folder.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="linked-chat-"))
        settings = settings_for_run(Path(tmp), True).model_copy(
            update=dict(
                evidence_policy="verified",
                intent_strategy="retrieval",
                retrieval_routing="auto",
                chat_timeout=45,
            )
        )
        meta = dict(
            dataset=digest(entries),
            model=settings.model,
            code=experiment_digest(),
            driver=digest(
                [
                    sha(Path(p).read_text(encoding="utf8"))
                    for p in (__file__, memory.__file__, routing.__file__)
                ]
            ),
        )
        signature = digest([settings.base_url, meta])
        services = await memory.endpoints(stack, settings, entries, arms=arms)
        rows = []
        for i, case in enumerate(entries):
            order = arms[::-1] if i % 2 else arms
            row = dict(id=case["id"], kind=case["kind"], first=order[0])
            for arm in order:
                path = folder / f"{i:02}-{arm}.json"
                identity = [signature, i, arm]
                if not path.exists():
                    require(experiment_digest() == meta["code"], "Application changed")
                    provider = services[1][arm]
                    provider.history = ""
                    prompt = dict(question=case["question"], title="", pattern="", abstain=True)
                    reply = await routing.one(services, arm, i, prompt)
                    for k in ("abstained", "fact", "expected_source"):
                        del reply[k]
                    history = provider.history
                    reply.update(
                        background=history,
                        context_sha256=sha(history),
                        complete_evidence=evidence_present(case, history),
                        **memory.grade(case, reply["review"], history),
                    )
                    temp = path.with_suffix(".pending")
                    temp.write_text(
                        json.dumps([identity, reply], ensure_ascii=False), encoding="utf8"
                    )
                    temp.replace(path)
                key, local = json.loads(path.read_bytes())
                require(key == identity, "Different checkpoint")
                row[arm] = project(case, local)
            rows.append(row)
            print(
                i + 1,
                row["id"],
                [audit.strict(row, a) for a in arms],
                [row[a]["complete_evidence"] for a in arms],
                flush=True,
            )
            if len(rows) >= 2 and all(
                r[a]["usage"]["requests"] and not r[a]["usage"]["completed"]
                for r in rows[-2:]
                for a in arms
            ):
                raise RuntimeError("Two failed pairs retained")
        require(experiment_digest() == meta["code"], "Application changed")
        report = dict(meta, rows=rows)
        save(folder / "chat.json", report)
        return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run")
    cli.add_argument("--live", action="store_true")
    cli.add_argument(
        "--service", action="store_true", help="Paired full-service run including all 70 probes"
    )
    cli.add_argument(
        "--reader",
        action="store_true",
        help="Use linked retrieval for 40 focused reader probes on this checkout",
    )
    cli.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BEFORE", "AFTER"),
        help="Compare two reader reports offline",
    )
    args = cli.parse_args()
    if args.compare:
        if args.live or args.run or args.reader or args.service:
            cli.error("The reader comparison is offline")
        print(
            json.dumps(
                compare_readers(*(json.loads(p.read_bytes()) for p in args.compare)), indent=2
            )
        )
        raise SystemExit(0)
    if args.reader and not args.run:
        cli.error("Choose a run name")
    if args.reader and args.service:
        cli.error("Choose one suite")
    path = ARCHIVE.with_name("linked_service.json") if args.service else ARCHIVE
    if args.run:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.run):
            cli.error("Invalid run name")
        path = ROOT / "logs" / args.run / "chat.json"
    if args.live:
        if not args.run or path.exists():
            cli.error("Choose a new run")
        data = asyncio.run(run(path.parent, reader=args.reader, service=args.service))
    else:
        data = json.loads(path.read_bytes())
    if args.service:
        result = verify_service(data)
        print(json.dumps(result, indent=2))
        require(result["passed"], "Complete service check failed")
    elif args.reader:
        validate(data, reader=True)
        print(sum(audit.strict(r, "linked") for r in data["rows"]), "of", len(data["rows"]))
    else:
        print(json.dumps(verify(data), indent=2))
