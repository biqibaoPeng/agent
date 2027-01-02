"""Fresh paired Live reading of the 75 frozen transfer prompts. No audit data is loaded."""

import argparse
import asyncio
import json
import re
from collections import Counter
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.grounding.evidence_benchmark import digest
from benchmarks.memory import memory_reader
from benchmarks.memory.memory_reference import (
    MAB,
    REVISIONS,
    ROOT,
    official_mab,
    require,
    save,
    sha,
)
from benchmarks.memory.verify_memory import fingerprint, validate_usage
from benchmarks.multihop import benchmark_episode_paths as paths
from benchmarks.multihop import read_episode_links as reader
from benchmarks.shipping.tau_shipping_benchmark import MeasuredClient, experiment_digest
from benchmarks.shipping.verify_shipping import settings_for_run

ARCHIVE = paths.ARCHIVE.with_name("path_reader.json")
MAIN = ("baseline", "adaptive")
ARMS = paths.ARMS


def sample(selection):
    return paths.subjects.base.samples(paths.joined(selection))[:75]


def inputs(cases):
    # Use the original renderer byte for byte. It separates grading targets
    # from the serialized question and retrieved records.
    def pair(other):
        return reader.prompts(
            [dict(case, temporal=case["baseline"], linked=case[other]) for case in cases]
        )

    main, fixed = pair("adaptive"), pair("fixed")
    for case in cases:
        key = case["key"]
        x, targets = main[key]
        y, check = fixed[key]
        require(x["temporal"] == y["temporal"] and check == targets, "Mismatched reader data")
        yield dict(baseline=x["temporal"], adaptive=x["linked"], fixed=y["linked"]), targets


def identity(cases):
    selected = [{k: r[k] for k in ("key", "question_sha256", *ARMS)} for r in cases]
    return dict(
        source=REVISIONS[MAB],
        selection=digest(selected),
        prompt=sha(memory_reader.INSTRUCTIONS),
        timeout_s=45,
        reader=sha(Path(memory_reader.__file__).read_text(encoding="utf8")),
    )


def shared(case):
    # Primary arms always get their own fresh request, even if identical.
    return next((a for a in MAIN if case["fixed"] == case[a]), None)


def validate_item(item, indices, model):
    require(
        set(item)
        == {
            "indices",
            "answer_sha256",
            "input_sha256",
            "completed",
            "observed",
            "usage",
            "ms",
            "exact",
            "substring",
            "unknown",
        },
        "Unexpected reader fields",
    )
    require(item["indices"] == indices, "Changed evidence")
    fingerprint(item["answer_sha256"])
    fingerprint(item["input_sha256"])
    validate_usage(item["usage"], False)
    require(
        item["usage"]["requests"] == 1 and type(item["ms"]) is int and item["ms"] >= 0,
        "Reader budget",
    )
    require(
        all(type(item[k]) is bool for k in ("completed", "exact", "substring", "unknown")),
        "Invalid reader score",
    )
    require(not item["exact"] or item["substring"], "Invalid exact match")
    require(not item["unknown"] or not item["substring"], "Credit for abstention")
    require(item["observed"] in ([], [model]), "Unexpected provider model")
    if item["completed"]:
        require(
            item["usage"]["completed"] == 1
            and item["observed"] == [model]
            and item["answer_sha256"] != sha(""),
            "Invalid provider response",
        )
    else:
        require(
            not (item["substring"] or item["unknown"]) and item["answer_sha256"] == sha(""),
            "Credit for failed request",
        )


def scores(rows):
    # Share the original exact paired test and logical token accounting.
    def compare(arm):
        return reader.summarize([dict(temporal=r["baseline"], linked=r[arm]) for r in rows])

    result = {}
    for arm in ("fixed", "adaptive"):
        stats = compare(arm)
        for k in ("exact", "unknown", "substring", "completed", "cost"):
            stats[k]["baseline"] = stats[k].pop("temporal")
            stats[k][arm] = stats[k].pop("linked")
        result[arm] = stats
    return result


def verify(report, cases):
    expected = identity(cases)
    if report.get("driver") == baseline.SOURCES["scripts/read_episode_paths.py"]:
        expected["reader"] = baseline.SOURCES["scripts/memory_reader.py"]
    require(
        set(report) == {*expected, "driver", "code", "model", "rows"}
        and all(report[k] == v for k, v in expected.items()),
        "Changed reader configuration",
    )
    model = json.loads(reader.ARCHIVE.read_bytes())["model"]
    require(report["model"] == model, "Different reader model")
    fingerprint(report["driver"])
    fingerprint(report["code"])
    rows = report["rows"]
    require(len(rows) == len(cases) == 75, "Incomplete Live reading")
    physical = Counter()
    for i, (r, case) in enumerate(zip(rows, cases, strict=True)):
        require(
            set(r) == {"key", "first", "reused", *ARMS}
            and r["key"] == case["key"]
            and r["first"] == MAIN[i % 2]
            and r["reused"] == shared(case),
            "Incorrect pairing",
        )
        for arm in ARMS:
            validate_item(r[arm], case[arm], model)
            if arm != "fixed" or not r["reused"]:
                physical.update(r[arm]["usage"])
        if r["reused"]:
            require(r["fixed"] == r[r["reused"]], "Unmatched reuse")
        for a, b in (("baseline", "adaptive"), ("baseline", "fixed"), ("fixed", "adaptive")):
            require(
                (case[a] == case[b]) == (r[a]["input_sha256"] == r[b]["input_sha256"]),
                "Evidence and prompt digests disagree",
            )
    mh = [r for r in rows if "_mh_" in r["key"]]
    sh = [r for r in rows if "_sh_" in r["key"]]
    require(len(mh) == 60 and len(sh) == 15, "Incorrect reader split")
    by_length = {
        k: scores([r for r in mh if f"_{k}-" in r["key"]]) for k in paths.subjects.base.LENGTHS[1:]
    }
    result = dict(mh=scores(mh), sh=scores(sh), by_length=by_length, physical=physical)
    score = result["mh"]["adaptive"]["exact"]
    result["passed"] = score["wins"] - score["losses"] >= 9 and score["p"] < 0.05
    return result


async def request(client, model, payload, path, signature, targets, metrics):
    if not path.exists():
        result = await memory_reader.one(client, model, payload)
        temporary = path.with_suffix(".pending")
        temporary.write_text(json.dumps([signature, result], ensure_ascii=False), encoding="utf8")
        temporary.replace(path)
    key, result = json.loads(path.read_bytes())
    raw = result.pop("review")
    require(signature == key and result["answer_sha256"] == sha(raw), "Changed reader journal")
    return {**result, **memory_reader.grade(metrics, raw, targets), "input_sha256": sha(payload)}


async def run(folder, cases):
    folder.mkdir(parents=True, exist_ok=True)
    settings = settings_for_run(folder, True)
    require(
        settings.model == json.loads(reader.ARCHIVE.read_bytes())["model"],
        "Select the original reader",
    )
    metrics = official_mab()
    meta = dict(
        **identity(cases),
        driver=sha(Path(__file__).read_text(encoding="utf8")),
        code=experiment_digest(),
        model=settings.model,
    )
    client = MeasuredClient(api_key=settings.api_key, base_url=settings.base_url)
    rows = []
    try:
        for i, (case, (prompts, targets)) in enumerate(zip(cases, inputs(cases), strict=True)):
            order = MAIN if i % 2 == 0 else MAIN[::-1]
            row = dict(key=case["key"], first=order[0], reused=shared(case))
            for arm in (*order, "fixed"):
                if arm == "fixed" and row["reused"]:
                    require(prompts[arm] == prompts[row["reused"]], "Prompt mismatch")
                    row[arm] = row[row["reused"]]
                    continue
                signature = digest([settings.base_url, meta, arm, case["key"], prompts[arm]])
                item = await request(
                    client,
                    settings.model,
                    prompts[arm],
                    folder / f"{i:03}-{arm}.json",
                    signature,
                    targets,
                    metrics,
                )
                row[arm] = dict(item, indices=case[arm])
                validate_item(row[arm], case[arm], settings.model)
            rows.append(row)
            print(
                i + 1,
                case["key"],
                *(int(row[a]["exact"]) for a in ARMS),
                "completed",
                sum(row[a]["completed"] for a in ARMS),
                flush=True,
            )
            if not any(row[a]["completed"] for a in MAIN):
                marker = folder / f"{i:03}.unavailable"
                if not marker.exists():
                    marker.touch()
                    raise RuntimeError("Pair unavailable, retained both failures")
    finally:
        await client.close()
    require(
        meta["code"] == experiment_digest()
        and meta["driver"] == sha(Path(__file__).read_text(encoding="utf8"))
        and all(meta[k] == v for k, v in identity(cases).items()),
        "Code changed during run",
    )
    result = dict(**meta, rows=rows)
    verify(result, cases)
    save(folder / ARCHIVE.name, result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--selection", type=Path, default=paths.ARCHIVE)
    cli.add_argument("--run")
    cli.add_argument("--live", action="store_true")
    args = cli.parse_args()
    archive = ARCHIVE
    if args.run:
        if not re.fullmatch("[A-Za-z0-9_-]{1,64}", args.run):
            cli.error("Invalid journal name")
        archive = ROOT / "logs" / args.run / ARCHIVE.name
    cases = sample(json.loads(args.selection.read_bytes()))
    if args.live:
        if not args.run or archive.exists():
            cli.error("Choose a new local journal")
        report = asyncio.run(run(archive.parent, cases))
    else:
        report = json.loads(archive.read_bytes())
    result = verify(report, cases)
    print(json.dumps(result, indent=2))
    require(result["passed"], "Paired target not reached")
