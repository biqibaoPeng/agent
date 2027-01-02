"""V3 versus contrastive intent routing. One shared Live response per query, no raw text."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np

from benchmarks.intent import intent_consensus as v3
from benchmarks.intent.intent_boundary_benchmark import describe, file_hash, repeat_indices, require
from benchmarks.intent.live_intent_benchmark import (
    COUNTERS,
    SPLITS,
    PairedRequests,
    digest,
    fingerprint,
    now,
    save,
    snapshot,
)
from echomind.intent.contrast import _TOPICS
from echomind.intent.recognizer import IntentRecognizer
from echomind.intent.support import IntentSupport, normalize
from echomind.providers.openai_responses import OpenAIResponsesClient

ROOT = v3.ROOT
ARCHIVE = ROOT / "docs/evidence/intent_revision.json"
ADDITIONAL = "bitext_next"
NEXT_SHA = "0ad66056dc66cdabd78036ded18e7acd4f90e8510105c1b66c93a03ccce910db"


def inputs():
    groups = v3.inputs()
    previous = {normalize(row.message) for group in groups.values() for row in group}
    examples = {normalize(t) for _, *items in _TOPICS.values() for t in items}
    require(not examples.intersection(previous), "An authored example duplicates a benchmark case")
    training = {text for text, _ in v3.public_examples()}
    more = v3.transfer_cases(training | previous | examples)
    require(
        digest(more) == NEXT_SHA and len({normalize(r.message) for r in more}) == len(more),
        "Changed second transfer sample",
    )
    return groups | {ADDITIONAL: more}


def split_info(group):
    return {
        "digest": digest(group),
        "duplicates": repeat_indices(group),
        "gold": [row.expected_intent for row in group],
    }


def summarize(data, *, check_splits=False):
    old = json.loads(v3.ARCHIVE.read_bytes())
    require(data["training"] == old["training"] == v3.BANK_SHA, "Changed training rows")
    require(data["bank"] == old["bank"], "Changed training vectors")
    parts = data["splits"]
    require(set(parts) == {*old["splits"], ADDITIONAL}, "Changed evaluation splits")
    groups = inputs() if check_splits else None
    results, main, unique = {}, [], []
    for name in (*old["splits"], ADDITIONAL):
        reference = old["splits"].get(name)
        if reference is None:
            reference = old["splits"][v3.TRANSFER] | {"digest": NEXT_SHA, "duplicates": []}
        part = parts[name]
        info = {k: reference[k] for k in ("digest", "duplicates", "gold")}
        require(part == info | {"rows": part["rows"]}, "Changed cases or labels")
        if groups:
            require(split_info(groups[name]) == info, "Split does not match public inputs")
        rows, gold = part["rows"], part["gold"]
        results[name] = describe(rows, gold)
        for i, (left, right, ca, cb, fa, fb, status) in enumerate(rows):
            require(ca == cb and fa == fb, "Mismatched usage")
            if left != right:
                require(
                    status == "completed" and not fa and "escalation" not in (left, right),
                    "Changed fallback, rule or consent",
                )
            if name in SPLITS:
                main.append((rows[i], gold[i]))
                if i not in info["duplicates"]:
                    unique.append((rows[i], gold[i]))
    usage = data["usage"]
    require(
        set(usage) == set(COUNTERS)
        and all(type(n) is int and n >= 0 for n in usage.values())
        and usage["requests"] == sum(v["before"]["calls"] for v in results.values())
        and usage["completed"] == sum(v["statuses"].get("completed", 0) for v in results.values())
        and 0 < usage["completed"] <= usage["requests"]
        and usage["reported_requests"] <= usage["completed"],
        "Inconsistent provider counts",
    )
    require(len(main) == 1022 and len(unique) == 1017, "Wrong main population")
    for key, pairs in (("primary", main), ("deduplicated", unique)):
        results[key] = describe(*map(list, zip(*pairs, strict=True)))
    return results


async def classify(client, model, case, index, banks):
    provider = PairedRequests(client)
    results = {}
    for arm in (0, 1) if index % 2 == 0 else (1, 0):
        recognizer = IntentRecognizer(
            "", client=provider, model=model, intent_strategy="retrieval", support=banks[arm]
        )
        provider.ids = []
        answer = await recognizer.recognize(case.message, (case.context or {}).get("history"))
        require(provider.ids in ([], [0]), "Different prompts or multiple model calls")
        results[arm] = [answer.intent.value, bool(provider.ids), answer.provider_failed]
    require(results[0][1:] == results[1][1:], "V3 and V4 requests diverged")
    status = provider.calls[0][0] if provider.calls else "rule"
    return [value for pair in zip(results[0], results[1], strict=True) for value in pair] + [status]


def sources():
    return {
        "code": fingerprint(),
        "support": file_hash(ROOT / "echomind/intent/support.py"),
        "contrasts": file_hash(ROOT / "echomind/intent/contrast.py"),
        "driver": file_hash(Path(__file__)),
    }


async def measure(output, path, batch):
    from benchmarks.shipping.verify_shipping import settings_for_run

    require(
        output.resolve() not in {ARCHIVE.resolve(), v3.ARCHIVE.resolve()}, "New checkpoint required"
    )
    settings = settings_for_run(ROOT / "logs", True)
    groups = inputs()
    with np.load(path, allow_pickle=False) as raw:
        require(raw["digest"].item() == v3.BANK_SHA, "Incorrect training data")
    current = IntentSupport.load(path, contrast=True)
    previous = copy(current)
    previous.contrasts = None
    banks = (previous, current)
    meta = sources() | {
        "model": settings.model,
        "endpoint": hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest(),
        "training": v3.BANK_SHA,
        "bank": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    require(meta["bank"] == json.loads(v3.ARCHIVE.read_bytes())["bank"], "Unverified bank")
    data = meta | {
        "started": now(),
        "usage": dict.fromkeys(COUNTERS, 0),
        "models": [],
        "splits": {k: split_info(group) | {"rows": []} for k, group in groups.items()},
    }
    if output.exists():
        old = json.loads(output.read_bytes())
        require(all(old[k] == v for k, v in meta.items()), "Changed run settings")
        for name, part in data["splits"].items():
            require(old["splits"][name] | {"rows": []} == part, "Different inputs")
        data = old
    client = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
    try:
        for name, group in groups.items():
            rows = data["splits"][name]["rows"]
            for start in range(len(rows), len(group), batch):
                require(all(meta[k] == v for k, v in sources().items()), "Changed source")
                before = snapshot(client)
                replies = await asyncio.gather(
                    *(
                        classify(client, settings.model, case, i, banks)
                        for i, case in enumerate(group[start : start + batch], start)
                    )
                )
                after = snapshot(client)
                for key in COUNTERS:
                    data["usage"][key] += after[key] - before[key]
                rows.extend(replies)
                data["models"] = sorted(set(data["models"]) | client.response_models)
                data["updated"] = now()
                save(output, data)
                if len(rows) == len(group) or start // 40 != len(rows) // 40:
                    print(name, len(rows), data["usage"], flush=True)
                attempts = [row[-1] for row in rows if row[-1] != "rule"]
                if any(r[-1] in ("401", "402", "403", "404", "429") for r in replies) or (
                    len(attempts) >= 6 and "completed" not in attempts[-6:]
                ):
                    raise RuntimeError("Gateway unavailable. Failed pairs kept in checkpoint.")
        data["results"] = summarize(data)
        save(output, data)
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Billable paired run on 1626 inputs")
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    parser.add_argument("--bank", type=Path, default=v3.BANK)
    parser.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    if args.live:
        asyncio.run(measure(args.report, args.bank, args.batch))
    data = json.loads(args.report.read_bytes())
    results = summarize(data, check_splits=args.check_splits)
    require(results == data["results"], "Archived summary and paired decisions differ")
    for name, result in results.items():
        print(name, result["before"]["correct"], result["after"]["correct"], result["paired"])


if __name__ == "__main__":
    main()
