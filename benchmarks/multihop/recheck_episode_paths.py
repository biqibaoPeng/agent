"""Replay changed service evidence and separately repeat pairs with a transport failure."""

import argparse
import asyncio
import json
import re
from collections import Counter

from benchmarks.archives import baseline
from benchmarks.memory.memory_reference import ROOT, official_mab, require, save
from benchmarks.multihop import read_episode_paths as live
from benchmarks.shipping.verify_shipping import settings_for_run

ARCHIVE = live.ARCHIVE.with_name("path_followup.json")


def load():
    main = json.loads(live.ARCHIVE.read_bytes())
    previous = live.sample(json.loads(live.paths.ARCHIVE.read_bytes()))
    live.verify(main, previous)
    release = live.paths.measured_release()
    cases = live.sample(release)
    plan = []
    for row, case in zip(main["rows"], cases, strict=True):
        require(
            row["key"] == case["key"] and row["baseline"]["indices"] == case["baseline"],
            "Unpaired question or different control",
        )
        if not all(row[a]["completed"] for a in live.MAIN):
            order = live.MAIN if row["first"] == live.MAIN[0] else live.MAIN[::-1]
            plan.extend((case["key"], arm) for arm in order)
        elif row["adaptive"]["indices"] != case["adaptive"]:
            plan.append((case["key"], "adaptive"))
    return main, cases, plan


def identity(main, cases):
    return dict(original=live.digest(main), model=main["model"], **live.identity(cases))


def summarize(rows):
    return {
        kind: live.scores([r for r in rows if "_" + kind + "_" in r["key"]])["adaptive"]
        for kind in ("mh", "sh")
    }


def verify(delta, base, *, archived=True):
    main, cases, plan = base
    expected = identity(main, cases)
    if archived:
        expected["reader"] = baseline.SOURCES["scripts/memory_reader.py"]
    require(
        {k: v for k, v in delta.items() if k != "rows"} == expected,
        "Changed follow-up inputs",
    )
    require(len(delta["rows"]) == len(plan), "Incomplete follow-up")
    updates = {}
    current = {case["key"]: case for case in cases}
    cost = Counter()
    for entry, (key, arm) in zip(delta["rows"], plan, strict=True):
        require(
            set(entry) == {"key", "arm", "answer"} and (entry["key"], entry["arm"]) == (key, arm),
            "Unexpected replacement",
        )
        item = entry["answer"]
        live.validate_item(item, current[key][arm], main["model"])
        updates[key, arm] = item
        cost.update(item["usage"])
    fresh = []
    recovered = []
    for r in main["rows"]:
        key = r["key"]
        entry = dict(r)
        for arm in live.MAIN:
            if (key, arm) in updates:
                item = updates[key, arm]
                require(
                    (item["indices"] == r[arm]["indices"])
                    == (item["input_sha256"] == r[arm]["input_sha256"]),
                    "Replay prompt mismatch",
                )
                entry[arm] = item
        # Never substitute a successful retry into a first-attempt metric.
        fresh.append(r if (key, "baseline") in updates else entry)
        recovered.append(entry)
    complete = [r for r in main["rows"] if all(r[a]["completed"] for a in live.MAIN)]
    return dict(
        physical=cost,
        complete_primary=summarize(complete),
        changes_only=summarize(fresh),
        with_repeated_pairs=summarize(recovered),
    )


async def run(folder, base):
    main, cases, plan = base
    folder.mkdir(parents=True, exist_ok=True)
    settings = settings_for_run(folder, True)
    require(settings.model == main["model"], "Reader changed")
    meta = identity(main, cases)
    code = live.experiment_digest()
    metrics = official_mab()
    data = {q["key"]: payload for q, payload in zip(cases, live.inputs(cases), strict=True)}
    current = {case["key"]: case for case in cases}
    for r in main["rows"]:
        for arm in live.MAIN:
            payload = data[r["key"]][0][arm]
            if r[arm]["indices"] == current[r["key"]][arm]:
                require(live.sha(payload) == r[arm]["input_sha256"], "Changed reused prompt")
    rows = []
    client = live.MeasuredClient(api_key=settings.api_key, base_url=settings.base_url)
    try:
        for i, (key, arm) in enumerate(plan):
            prompts, targets = data[key]
            sig = live.digest([settings.base_url, code, meta, key, arm, prompts[arm]])
            item = await live.request(
                client,
                settings.model,
                prompts[arm],
                folder / f"{i:03}-{arm}.json",
                sig,
                targets,
                metrics,
            )
            rows.append(dict(key=key, arm=arm, answer=dict(item, indices=current[key][arm])))
            print(i + 1, key, arm, item["completed"], item["exact"], flush=True)
    finally:
        await client.close()
    require(live.experiment_digest() == code, "Application changed")
    delta = dict(**meta, rows=rows)
    verify(delta, base, archived=False)
    save(folder / ARCHIVE.name, delta)
    return delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--run")
    args = parser.parse_args()
    target = ARCHIVE
    if args.run:
        if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", args.run):
            parser.error("Invalid journal name")
        target = ROOT / "logs" / args.run / target.name
    base = load()
    if args.live:
        if not args.run or target.exists():
            parser.error("Choose a new local journal")
        data = asyncio.run(run(target.parent, base))
    else:
        data = json.loads(target.read_bytes())
    print(json.dumps(verify(data, base, archived=target == ARCHIVE), indent=2))
