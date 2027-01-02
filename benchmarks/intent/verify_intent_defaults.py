"""Compare minority recall with and without the optional support bank on identical Live replies."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.intent import intent_focus as study
from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.recheck_intent_failures import fingerprint
from benchmarks.shipping.verify_shipping import settings_for_run

ARCHIVE = study.RECOVERY.with_name("intent_defaults_v6.json")
CONFIGS = ("default", "support")


def minority():
    """Take every relevant gold row, independently of the archived predictions."""
    _, groups = study.references()
    return [
        [name, i, label]
        for name in study.SPLITS
        for i, label in enumerate(groups[name]["gold"])
        if label in study.LABELS
    ]


def version():
    return study.sources() | {"defaults": file_hash(Path(__file__))}


async def compare(client, model, case, index, bank):
    shared = study.PairedRequests(client)
    ordered = CONFIGS if index % 2 == 0 else CONFIGS[::-1]
    result = {}
    for key in ordered:
        support = bank if key == "support" else None
        row, confirm = await study.classify(shared, model, case, index, support, current=True)
        require(row[1] != "escalation" or row[0] == row[1] or confirm, "Unconfirmed transfer")
        result[key] = row
    require(len(shared.calls) <= 1, "Optional bank changed the generation request")
    return result


def summarize_frozen(data):
    require(data["sources"] == baseline.intent_sources("defaults"), "Changed defaults experiment")
    return summarize(data)


def summarize(data, *, partial=False, check_code=False):
    subset = minority()
    require(
        data["sample"] == fingerprint(subset) and data["bank"] == study.references()[0],
        "Changed sample or support data",
    )
    if check_code:
        require(data["sources"] == version(), "Changed defaults experiment")
    answers = data["rows"]
    n = len(answers)
    require(n <= len(subset) and (partial or n == len(subset)), "Incomplete bank comparison")
    require(set(data["models"]) <= {data["model"]}, "Changed model")
    calls = completed = 0
    for reply in answers:
        require(set(reply) == set(CONFIGS), "Missing settings")
        a, b = reply["default"], reply["support"]
        require(a[2:4] == b[2:4] and a[-1] == b[-1], "Different model observations")
        calls += a[-1] != "rule"
        completed += a[-1] == "completed"
    usage = data["usage"]
    require(
        set(usage) == set(study.COUNTERS)
        and all(type(v) is int and v >= 0 for v in usage.values())
        and usage["requests"] == calls
        and usage["completed"] == completed
        and usage["reported_requests"] <= completed,
        "Invalid bank comparison usage",
    )
    gold = [label for _, _, label in subset[:n]]
    return {key: study.results([r[key] for r in answers], gold) for key in CONFIGS} if n else {}


def cases():
    source = json.loads(study.RECOVERY.read_bytes())
    study.validate(source, check_splits=True)
    inputs = study.cases_for(source)
    return [inputs[name][i] for name, i, _ in minority()]


async def measure(path):
    require(
        (study.ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch checkpoint"
    )
    config = settings_for_run(study.ROOT / "logs", True)
    batch = 4
    subset = cases()
    bank_path = study.v4.v3.BANK
    meta = dict(
        model=config.model,
        endpoint=hashlib.sha256(config.base_url.rstrip("/").encode()).hexdigest(),
        sample=fingerprint(minority()),
        bank=hashlib.sha256(bank_path.read_bytes()).hexdigest(),
        sources=version(),
    )
    data = meta | dict(
        started=study.now(), models=[], rows=[], usage=dict.fromkeys(study.COUNTERS, 0)
    )
    if path.exists():
        data = json.loads(path.read_bytes())
        require(all(data[k] == v for k, v in meta.items()), "Different experiment")
    summarize(data, partial=True, check_code=True)
    bank = study.IntentSupport.load(bank_path, contrast=True)
    client = study.OpenAIResponsesClient(api_key=config.api_key, base_url=config.base_url)
    try:
        rows = data["rows"]
        for start in range(len(rows), len(subset), batch):
            require(data["sources"] == version(), "Changed classifier")
            before = study.snapshot(client)
            current = await asyncio.gather(
                *(
                    compare(client, config.model, c, i, bank)
                    for i, c in enumerate(subset[start : start + batch], start)
                )
            )
            after = study.snapshot(client)
            for key in study.COUNTERS:
                data["usage"][key] += after[key] - before[key]
            data["models"] = sorted(set(data["models"]) | client.response_models)
            data["updated"] = study.now()
            rows.extend(current)
            study.save(path, data)
            summarize(data, partial=True)
            print(len(rows), data["usage"], flush=True)
            if all(r["default"][-1] not in ("rule", "completed") for r in current):
                raise RuntimeError("Provider unavailable. Failed observations retained.")
        data["summary"] = summarize(data)
        study.save(path, data)
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Up to 82 billable public and demo probes"
    )
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    parser.add_argument("--check-code", action="store_true")
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    if args.live:
        asyncio.run(measure(args.report))
    elif args.check_splits:
        cases()
    data = json.loads(args.report.read_bytes())
    result = summarize(data, check_code=args.check_code)
    require(result == data["summary"], "Inconsistent recall estimates")
    for key, values in result.items():
        print(
            key,
            {
                label: [values[label][arm]["tp"] for arm in ("before", "after")]
                for label in study.LABELS
            },
        )
    print(data["usage"])


if __name__ == "__main__":
    main()
