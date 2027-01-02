"""Paired public reading. No personal conversations are loaded from the application."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.grounding.evidence_benchmark import digest
from benchmarks.memory import memory_reader
from benchmarks.memory.memory_reference import (
    MAB,
    REVISIONS,
    check_data,
    corpora,
    official_mab,
    require,
    save,
    sha,
)
from benchmarks.memory.verify_memory import fingerprint, validate_usage
from benchmarks.multihop import episode_links_benchmark as bench
from benchmarks.retrieval.retrieval_profiles import exact_mcnemar
from benchmarks.shipping.tau_shipping_benchmark import MeasuredClient
from benchmarks.shipping.verify_shipping import settings_for_run

ARCHIVE = bench.ARCHIVE.with_name("links_reader.json")
ARMS = ("temporal", "linked")


def sample():
    report = json.loads(bench.ARCHIVE.read_bytes())
    require(bench.verify(report)["passed"], "Retrieval threshold not met")
    return bench.samples(bench.joined(report))


def prompts(selected):
    remaining = {r["key"]: r for r in selected}
    cases = {}
    for suite, docs, queries in corpora(check_data()):
        if suite != "mab":
            continue
        for q in queries:
            if q["key"] not in remaining:
                continue
            r = remaining.pop(q["key"])
            require(sha(q["question"]) == r["question_sha256"], "Question digest changed")
            inputs = {}
            for arm in ARMS:
                records = [dict(update=i, text=docs[i][0]) for i in r[arm]]
                inputs[arm] = json.dumps(
                    dict(records=records, question=q["question"]),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            # Gold answers are only used by the local, pinned authors' scorer.
            cases[q["key"]] = (inputs, q["targets"])
    require(not remaining, "Missing questions")
    return cases


def summarize(rows):
    out = dict(
        n=len(rows), changed=sum(r["temporal"]["indices"] != r["linked"]["indices"] for r in rows)
    )
    for key in ("completed", "exact", "substring", "unknown"):
        a, b = ARMS
        correct = {arm: sum(r[arm][key] for r in rows) for arm in ARMS}
        wins = sum(not r[a][key] and r[b][key] for r in rows)
        losses = sum(r[a][key] and not r[b][key] for r in rows)
        out[key] = dict(**correct, wins=wins, losses=losses, p=exact_mcnemar(wins, losses))
    costs = {}
    for arm in ARMS:
        totals = Counter()
        for r in rows:
            totals.update(r[arm]["usage"])
        costs[arm] = dict(**totals, median_ms=statistics.median(r[arm]["ms"] for r in rows))
    return dict(**out, cost=costs)


def verify(report):
    return check_selection(report, sample())


def check_selection(report, selected):
    require(
        report["source"] == REVISIONS[MAB]
        and report["prompt"] == sha(memory_reader.INSTRUCTIONS)
        and report["selection"] in (bench.source(), baseline.SOURCES["memory/episode_links.py"])
        and report["timeout_s"] == 45,
        "Reader version",
    )
    fingerprint(report["driver"])
    rows = report["rows"]
    require(len(rows) == 95, "Incomplete reader run")
    for i, (row, case) in enumerate(zip(rows, selected, strict=True)):
        require(
            set(row) == {"key", "first", *ARMS}
            and row["key"] == case["key"]
            and row["first"] == ARMS[i % 2],
            "Reader order",
        )
        for arm in ARMS:
            item = row[arm]
            require(
                set(item)
                == {
                    "answer_sha256",
                    "usage",
                    "completed",
                    "observed",
                    "ms",
                    "exact",
                    "substring",
                    "unknown",
                    "indices",
                },
                "Unexpected field",
            )
            require(item["indices"] == case[arm], "Changed evidence")
            fingerprint(item["answer_sha256"])
            validate_usage(item["usage"], False)
            require(
                item["usage"]["requests"] == 1 and type(item["ms"]) is int and item["ms"] >= 0,
                "Reader calls",
            )
            require(
                all(type(item[k]) is bool for k in ("completed", "exact", "unknown", "substring")),
                "Invalid flag",
            )
            require(not item["exact"] or item["substring"], "Inconsistent match")
            if item["completed"]:
                require(
                    item["usage"]["completed"] == 1 and item["observed"] == [report["model"]],
                    "Unexpected reader",
                )
            else:
                require(not item["substring"], "Credit for failed answer")
    results = {}
    for split, section in (("transfer", rows[:75]), ("development", rows[75:])):
        for hop in ("mh", "sh"):
            results[f"{split}_{hop}"] = summarize(
                [r for r in section if "_" + hop + "_" in r["key"]]
            )
    scores = results["transfer_mh"]["exact"]
    results["overall"] = summarize(rows)
    results["passed"] = scores["wins"] - scores["losses"] >= 9 and scores["p"] < 0.05
    return results


async def run(folder):
    selected = sample()
    cases = prompts(selected)
    metrics = official_mab()
    settings = settings_for_run(folder, True)
    meta = dict(
        source=REVISIONS[MAB],
        driver=digest(
            [
                sha(Path(__file__).read_text(encoding="utf8")),
                sha(Path(memory_reader.__file__).read_text(encoding="utf8")),
            ]
        ),
        prompt=sha(memory_reader.INSTRUCTIONS),
        model=settings.model,
        selection=bench.source(),
        timeout_s=45,
    )
    client = MeasuredClient(api_key=settings.api_key, base_url=settings.base_url)
    rows = []
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for i, case in enumerate(selected):
            key = case["key"]
            order = ARMS[::-1] if i % 2 else ARMS
            row = dict(key=key, first=order[0])
            inputs, answers = cases[key]
            for arm in order:
                path = folder / f"{i:03}-{arm}.json"
                signature = digest([meta, settings.base_url, arm, key, inputs[arm]])
                if not path.is_file():
                    local = await memory_reader.one(client, settings.model, inputs[arm])
                    temp = path.with_suffix(".pending")
                    temp.write_text(
                        json.dumps([signature, local], ensure_ascii=False), encoding="utf8"
                    )
                    temp.replace(path)
                label, item = json.loads(path.read_bytes())
                answer = item.pop("review")
                require(
                    signature == label and sha(answer) == item["answer_sha256"],
                    "Mixed reading record",
                )
                row[arm] = {
                    **item,
                    **memory_reader.grade(metrics, answer, answers),
                    "indices": case[arm],
                }
            rows.append(row)
            print(
                i + 1,
                key,
                [int(row[a]["exact"]) for a in ARMS],
                [row[a]["completed"] for a in ARMS],
                flush=True,
            )
            if len(rows) >= 2 and all(not r[a]["completed"] for r in rows[-2:] for a in ARMS):
                raise RuntimeError("Two failed pairs retained")
    finally:
        await client.close()
    report = meta | dict(rows=rows)
    verify(report)
    save(folder / "reader.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--run", help="Journal name under logs")
    args = cli.parse_args()
    path = ARCHIVE
    if args.run:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.run):
            cli.error("Invalid journal name")
        path = bench.ROOT / "logs" / args.run / "reader.json"
    if args.live:
        if not args.run or path.exists():
            cli.error("Supply an incomplete or new journal under logs")
        data = asyncio.run(run(path.parent))
    else:
        data = json.loads(path.read_bytes())
    print(json.dumps(verify(data), indent=2))
