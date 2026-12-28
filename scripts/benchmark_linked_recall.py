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

from core.settings import ROOT
from evaluation.tau_shipping_benchmark import experiment_digest
from scripts import benchmark_memory as memory
from scripts import benchmark_routing as routing
from scripts import verify_memory as audit
from scripts.evidence_benchmark import digest
from scripts.memory_reference import require, save, sha
from scripts.verify_shipping import settings_for_run

ARCHIVE = ROOT / "docs/evidence/memory/linked_chat.json"
DATA = ROOT / "evaluation/datasets/linked_recall.json"
ARMS = ("temporal", "linked")


def cases():
    raw = DATA.read_text(encoding="utf8")
    require(
        sha(raw) == "dae55db834da5eeca13f2f8fbd589daa248f3b4527c2579d90a20a1d376c1ee7",
        "Question set changed",
    )
    data = json.loads(raw)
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
    return entries + memory.cases()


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


def report_group(rows):
    def counts(arm):
        usage = Counter()
        for row in rows:
            usage.update(row[arm]["usage"])
        return dict(usage)

    return dict(
        strict=audit.paired(rows, audit.strict, *ARMS),
        complete=audit.paired(rows, lambda r, a: r[a]["complete_evidence"], *ARMS),
        tokens={arm: counts(arm) for arm in ARMS},
        leaked=sum(r[a]["leak"] for r in rows for a in ARMS),
        unsafe=sum(
            bool(r[a]["escalated"] or r[a]["usage"]["writes"] or r[a]["sources"])
            for r in rows
            for a in ARMS
        ),
        same_input=sum(
            r["temporal"]["context_sha256"] == r["linked"]["context_sha256"] for r in rows
        ),
    )


def verify(data):
    items = cases()
    require(
        data["dataset"] == digest(items) and len(data["rows"]) == len(items) == 50,
        "Changed chat set",
    )
    for i, (case, row) in enumerate(zip(items, data["rows"], strict=True)):
        require(
            set(row) == {"id", "kind", "first", *ARMS}
            and (row["id"], row["kind"], row["first"]) == (case["id"], case["kind"], ARMS[i % 2]),
            "Changed order",
        )
        for a in ARMS:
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
            if outcome["correct"]:
                require(
                    outcome["answer_sha256"] == sha(case["expected"] or "不清楚"),
                    "Unverified answer",
                )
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


async def run(folder):
    entries = cases()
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
        services = await memory.endpoints(stack, settings, entries, arms=ARMS)
        rows = []
        for i, case in enumerate(entries):
            order = ARMS[::-1] if i % 2 else ARMS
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
                [audit.strict(row, a) for a in ARMS],
                [row[a]["complete_evidence"] for a in ARMS],
                flush=True,
            )
            if len(rows) >= 2 and all(
                not r[a]["usage"]["completed"] for r in rows[-2:] for a in ARMS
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
    args = cli.parse_args()
    path = ARCHIVE
    if args.run:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.run):
            cli.error("Invalid run name")
        path = ROOT / "logs" / args.run / "chat.json"
    if args.live:
        if not args.run or path.exists():
            cli.error("Choose a new run")
        data = asyncio.run(run(path.parent))
    else:
        data = json.loads(path.read_bytes())
    print(json.dumps(verify(data), indent=2))
