"""Repeat only failed Live pairs. Always retain the original as the primary estimate."""

import argparse
import asyncio
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from benchmarks.intent import intent_focus as study
from benchmarks.intent.intent_boundary_benchmark import require
from benchmarks.intent.live_intent_benchmark import now, save, snapshot

ARCHIVE = study.ARCHIVE.with_name("intent_focus_retry.json")


def failures(source):
    return [
        (name, index)
        for name, split in source["splits"].items()
        for index, row in enumerate(split["rows"])
        if row[4] or row[5]
    ]


def fingerprint(source):
    content = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def replay(source, retry, *, partial=False):
    """Reconstruct a separate, hypothetical result with one retry per failed input."""
    require(retry["original"] == fingerprint(source), "Different original observations")
    require(retry["model"] == source["model"], "Different model")
    expected = failures(source)
    rows = retry["rows"]
    require(expected and 0 <= len(rows) <= len(expected), "Invalid retry size")
    require(partial or len(rows) == len(expected), "Missing retries")
    require(set(retry["models"]) <= set(source["models"]), "Different response model")
    updated = deepcopy(source)
    updated.pop("results", None)
    completed = 0
    for (name, index), entry in zip(expected[: len(rows)], rows, strict=True):
        require(entry[:2] == [name, index], "Unexpected retry order or scope")
        _, _, row, confirmation = entry
        group = updated["splits"][name]
        first = group["rows"][index]
        require(row[2] is True and first[2] is True, "Expected a real provider request")
        require(row[3] == first[3], "Changed local shortcut")
        require(type(confirmation) is bool, "Bad confirmation flag")
        completed += row[-1] == "completed"
        group["rows"][index] = row
        if index in group["confirm"]:
            group["confirm"].remove(index)
        if confirmation:
            group["confirm"].append(index)
            group["confirm"].sort()
    usage = retry["usage"]
    require(
        set(usage) == set(study.COUNTERS)
        and all(type(n) is int and n >= 0 for n in usage.values())
        and usage["requests"] == len(rows)
        and usage["completed"] == completed
        and usage["reported_requests"] <= completed,
        "Inconsistent retry usage",
    )
    # Only the two request counts are recoverable for the hypothetical sample.
    # Token usage is available for each run separately, never imputed per row.
    updated["usage"]["completed"] = sum(
        row[-1] == "completed" for s in updated["splits"].values() for row in s["rows"]
    )
    for field in ("reported_requests", "input_tokens", "output_tokens"):
        updated["usage"][field] = 0
    study.validate(updated)
    return updated


def report(source, retry):
    updated = replay(source, retry)
    scores = study.summarize(updated)
    return {
        key: {
            "correct": [scores[key][arm]["correct"] for arm in ("before", "after")],
            "macro_f1": [scores[key][arm]["macro_f1"] for arm in ("before", "after")],
            "paired": scores[key]["paired"],
            **{label: scores[key][label] for label in study.LABELS},
        }
        for key in (
            "primary",
            "transfer",
            study.FOCUS,
            *([study.recovery.NEW] if study.is_recovery(source) else []),
        )
    } | {"remaining_failures": len(failures(updated))}


async def measure(source, path):
    from benchmarks.shipping.verify_shipping import settings_for_run

    require((study.ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch path")
    cases = study.cases_for(source)
    settings = settings_for_run(study.ROOT / "logs", True)
    endpoint = hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest()
    require(
        settings.model == source["model"] and endpoint == source["endpoint"], "Changed provider"
    )
    bank_path = study.v4.v3.BANK
    require(hashlib.sha256(bank_path.read_bytes()).hexdigest() == source["bank"], "Changed bank")
    data = {
        "original": fingerprint(source),
        "model": source["model"],
        "models": [],
        "started": now(),
        "usage": dict.fromkeys(study.COUNTERS, 0),
        "rows": [],
    }
    if path.exists():
        data = json.loads(path.read_bytes())
    replay(source, data, partial=True)
    remaining = failures(source)[len(data["rows"]) :]
    if not remaining:
        return
    bank = study.IntentSupport.load(bank_path, contrast=True)
    client = study.OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
    try:
        for name, index in remaining:
            require(study.sources() == source["sources"], "Changed classifier")
            before = snapshot(client)
            row, confirm = await study.classify(
                client,
                settings.model,
                cases[name][index],
                index,
                bank,
                current=study.is_recovery(source),
            )
            after = snapshot(client)
            for k in study.COUNTERS:
                data["usage"][k] += after[k] - before[k]
            data["models"] = sorted(set(data["models"]) | client.response_models)
            data["rows"].append([name, index, row, confirm])
            data["updated"] = now()
            save(path, data)
            print(
                "rechecked", len(data["rows"]), "completed", data["usage"]["completed"], flush=True
            )
            if row[-1] in {"401", "402", "403", "404", "429"}:
                raise RuntimeError("Gateway unavailable. Partial recheck saved.")
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="One billable attempt per failed pair")
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    parser.add_argument("--first", type=Path, default=study.ARCHIVE)
    args = parser.parse_args()
    first = json.loads(args.first.read_bytes())
    require(
        study.summarize(
            first, check_splits=args.live, check_code=args.live or study.is_recovery(first)
        )
        == first["results"],
        "Changed primary results",
    )
    if args.live:
        asyncio.run(measure(first, args.report))
    retry = json.loads(args.report.read_bytes())
    print(retry["usage"])
    print(json.dumps(report(first, retry), indent=2))


if __name__ == "__main__":
    main()
