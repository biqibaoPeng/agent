"""Independent Live readings on the next ten distinct questions of each transfer length."""

import argparse
import asyncio
import json
import re
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.memory.memory_reference import ROOT, official_mab, require, save, sha
from benchmarks.multihop import read_episode_paths as live
from benchmarks.shipping.verify_shipping import settings_for_run

ARCHIVE = live.ARCHIVE.with_name("path_transfer.json")


def sample():
    bench = live.paths
    release = bench.measured_release()
    rows = bench.joined(release)
    source = bench.subjects.base
    pool = source.distinct(rows[500:])
    previous = {r["question_sha256"] for r in source.samples(rows)}
    selected = []
    for length in source.LENGTHS[1:]:
        ordered = sorted(source.subset(pool, "mh", length), key=lambda r: r["question_sha256"])
        selected.extend(ordered[20:30])
    hashes = {r["question_sha256"] for r in selected}
    require(len(hashes) == 30 and not hashes & previous, "Overlapping questions")
    return selected


def verify(report, cases, *, archived=False):
    meta = live.identity(cases)
    if archived:
        meta["reader"] = baseline.SOURCES["scripts/memory_reader.py"]
        meta["driver"] = "62b823d79033b98b11dfc0fa51db15e6ec6412331fe1a921d1b0d0bb1e121290"
    else:
        meta["driver"] = sha(Path(__file__).read_text(encoding="utf8"))
    require(
        set(report) == {*meta, "model", "driver", "code", "rows"}
        and all(report[k] == v for k, v in meta.items())
        and report["model"] == json.loads(live.ARCHIVE.read_bytes())["model"],
        "Unknown transfer run",
    )
    live.fingerprint(report["code"])
    live.fingerprint(report["driver"])
    require(len(report["rows"]) == len(cases) == 30, "Incomplete transfer")
    for i, (r, case) in enumerate(zip(report["rows"], cases, strict=True)):
        require(
            set(r) == {"key", "first", *live.MAIN}
            and r["key"] == case["key"]
            and r["first"] == live.MAIN[i % 2],
            "Unpaired transfer",
        )
        for a in live.MAIN:
            live.validate_item(r[a], case[a], report["model"])
        require(
            (case["baseline"] == case["adaptive"])
            == (r["baseline"]["input_sha256"] == r["adaptive"]["input_sha256"]),
            "Transfer prompt mismatch",
        )
    result = live.reader.summarize(
        [dict(temporal=r["baseline"], linked=r["adaptive"]) for r in report["rows"]]
    )
    for k in ("exact", "unknown", "substring", "completed", "cost"):
        result[k]["baseline"] = result[k].pop("temporal")
        result[k]["adaptive"] = result[k].pop("linked")
    return result


async def run(folder, cases):
    folder.mkdir(parents=True, exist_ok=True)
    settings = settings_for_run(folder, True)
    require(settings.model == json.loads(live.ARCHIVE.read_bytes())["model"], "Model changed")
    metrics = official_mab()
    meta = dict(
        **live.identity(cases),
        model=settings.model,
        code=live.experiment_digest(),
        driver=sha(Path(__file__).read_text(encoding="utf8")),
    )
    client = live.MeasuredClient(api_key=settings.api_key, base_url=settings.base_url)
    rows = []
    try:
        for i, (q, (prompts, targets)) in enumerate(zip(cases, live.inputs(cases), strict=True)):
            order = live.MAIN if i % 2 == 0 else live.MAIN[::-1]
            row = dict(key=q["key"], first=order[0])
            for arm in order:
                sig = live.digest([settings.base_url, meta, q["key"], arm, prompts[arm]])
                item = await live.request(
                    client,
                    settings.model,
                    prompts[arm],
                    folder / f"{i:03}-{arm}.json",
                    sig,
                    targets,
                    metrics,
                )
                row[arm] = dict(item, indices=q[arm])
            rows.append(row)
            print(
                i + 1,
                q["key"],
                "completed",
                sum(row[a]["completed"] for a in live.MAIN),
                flush=True,
            )
    finally:
        await client.close()
    require(
        meta["code"] == live.experiment_digest()
        and meta["driver"] == sha(Path(__file__).read_text(encoding="utf8")),
        "Application changed",
    )
    data = dict(**meta, rows=rows)
    verify(data, cases)
    save(folder / ARCHIVE.name, data)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--run")
    args = cli.parse_args()
    target = ARCHIVE
    if args.run:
        if not re.fullmatch("[A-Za-z0-9_-]{1,64}", args.run):
            cli.error("Invalid journal name")
        target = ROOT / "logs" / args.run / target.name
    cases = sample()
    if args.live:
        if not args.run or target.exists():
            cli.error("Choose a new local journal")
        report = asyncio.run(run(target.parent, cases))
    else:
        report = json.loads(target.read_bytes())
    print(json.dumps(verify(report, cases, archived=target == ARCHIVE), indent=2))
