"""A/B test Retrieval against its pinned predecessor with shared, identical Live inputs."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

from core.intent_recognizer import IntentCategory, IntentRecognizer
from core.openai_responses import OpenAIResponsesClient
from evaluation.dynamic_label_benchmark import DATA, ROOT, digest, load_dataset, paired, score
from evaluation.evaluator import IntentTestCase
from evaluation.live_intent_benchmark import (
    COUNTERS,
    SPLITS,
    PairedRequests,
    fingerprint,
    now,
    save,
    snapshot,
)

ORIGIN = "8adb51f552a85bd93c6beb888fc5e1e133536203"
BASELINE = "50a4989a0bce6e9d34c733cfce8d544102e9e573be85ba681cc6627943198b22"
EXTRA = "boundaries"
ORDER = (EXTRA, *SPLITS)
ARCHIVE = ROOT / "docs/evidence/intent_boundaries.json"
VOCAB = {label.value for label in IntentCategory}
COLUMNS = [
    "before",
    "after",
    "before_call",
    "after_call",
    "before_failed",
    "after_failed",
    "status",
]
# Only reviewed snapshots are allowed. 3c260f0 added missing_delivery_policy and an
# import. It left all five symbols imported by the original recognizer unchanged.
SHIPPING_WITH_GUIDANCE = "8f0053937f154eb2c4937ae541f6217f767ae7d3fda15a1e104440babe03a43c"
SHARED = {
    "intent_examples.py": "a0ff934c75b6780fe79705eff755e6271550035e4a39278464456bf8d9a40401",
    "shipping.py": "edb7ffa78078f328fade4c239c31fc97ad0a18ccd0a964dedd29a652b9cae352",
    "openai_responses.py": "fb67ddc292ee164a582a17d79f424d24eaa7425041b2f6a3538bc19517fd3afd",
    "llm_utils.py": "88cd14e9d9e7b9472c51abafe9e3a58ac5731019425d6ab6f379d1d0c37d2db2",
}


def require(value, detail):
    if not value:
        raise ValueError(detail)


def file_hash(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def reference_class(path):
    source = path.read_text(encoding="utf8")
    require(
        path.name == "intent_recognizer.py"
        and hashlib.sha256(source.encode()).hexdigest() == BASELINE,
        "Use the pinned recognizer at " + ORIGIN,
    )
    for name, expected in SHARED.items():
        allowed = {expected, SHIPPING_WITH_GUIDANCE} if name == "shipping.py" else {expected}
        require(file_hash(ROOT / "core" / name) in allowed, f"Shared dependency changed: {name}")
    spec = importlib.util.spec_from_file_location("echomind_reference_intent", path)
    module = importlib.util.module_from_spec(spec)
    # Execute exactly the text that was checked, never a neighbouring bytecode cache.
    exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    return module.IntentRecognizer


def split(name):
    if name == EXTRA:
        raw = json.loads((DATA / "intent_boundaries.json").read_bytes())
        return [IntentTestCase(**row) for row in raw["intent_cases"]]
    rows, _, _ = load_dataset(name, False)
    return rows


def expected(name):
    if name == EXTRA:
        rows = split(name)
        return digest(rows), [row.expected_intent for row in rows]
    archived = json.loads((ROOT / f"docs/evidence/intent_live/{name}.json").read_bytes())
    return archived["test_sha256"], archived["gold"]


def repeat_indices(cases):
    seen = set()
    out = []
    for idx, case in enumerate(cases):
        key = (" ".join(case.message.casefold().split()), json.dumps(case.context, sort_keys=True))
        if key in seen:
            out.append(idx)
        seen.add(key)
    return out


async def classify(client, model, case, idx, reference):
    shared = PairedRequests(client)
    results = {}
    classes = [reference, IntentRecognizer]
    order = (0, 1) if idx % 2 == 0 else (1, 0)
    for branch in order:
        classifier = classes[branch]("", model=model, client=shared, intent_strategy="retrieval")
        shared.ids = []
        result = await classifier.recognize(case.message, (case.context or {}).get("history"))
        require(shared.ids in ([], [0]), "Expected a single identical classification input")
        results[branch] = (result.intent.value, bool(shared.ids), result.provider_failed)
    require(len(shared.calls) <= 1, "Classifier prompt changed")
    status = shared.calls[0][0] if shared.calls else "rule"
    a, b = results[0], results[1]
    return [a[0], b[0], a[1], b[1], a[2], b[2], status]


def describe(rows, gold):
    require(bool(rows) and len(rows) == len(gold), "Incomplete dataset")
    for row in rows:
        require(isinstance(row, list) and len(row) == len(COLUMNS), "Unexpected record")
        a, b, c, d, f, g, status = row
        require(a in VOCAB and b in VOCAB, "Unknown classification")
        require(all(type(x) is bool for x in [c, d, f, g]), "Invalid event flags")
        require(
            status in {"rule", "completed", "deadline", "transport_or_protocol"}
            or re.fullmatch("[45][0-9]{2}", status),
            "Unknown provider status",
        )
        require((status == "rule") == (not c and not d), "Changed call flags")
        require((not f or c) and (not g or d), "Failed without a model request")
        if status not in ("rule", "completed"):
            require((c, d) == (f, g), "Transport failure was not counted")
    pred = [[row[i] for row in rows] for i in (0, 1)]
    return {
        "size": len(gold),
        **{
            key: score(gold, pred[i])
            | {"calls": sum(r[i + 2] for r in rows), "failed": sum(r[i + 4] for r in rows)}
            for i, key in enumerate(("before", "after"))
        },
        "paired": paired(gold, *pred),
        "statuses": dict(Counter(r[-1] for r in rows)),
    }


def summary(data, check_splits=False):
    require(
        data["origin"] == ORIGIN and data["columns"] == COLUMNS and data["version"] == 1,
        "Wrong protocol",
    )
    require(set(data["splits"]) == set(ORDER), "Dataset list changed")
    out = {}
    main = []
    unique = []
    for name in ORDER:
        part = data["splits"][name]
        sha, gold = expected(name)
        require(part["digest"] == sha, "Test split changed")
        dup = part["duplicates"]
        require(
            dup == sorted(set(dup)) and all(type(i) is int and 0 < i < len(gold) for i in dup),
            "Invalid repeat record",
        )
        if check_splits:
            cases = split(name)
            require(digest(cases) == sha and repeat_indices(cases) == dup, "Source cases changed")
        out[name] = describe(part["rows"], gold)
        if name != EXTRA:
            pairs = list(zip(part["rows"], gold, strict=True))
            main.extend(pairs)
            unique.extend(pair for i, pair in enumerate(pairs) if i not in dup)
    statuses = sum((Counter(out[name]["statuses"]) for name in ORDER), Counter())
    usage = data["usage"]
    require(
        set(usage) == set(COUNTERS) and all(type(v) is int and v >= 0 for v in usage.values()),
        "Invalid usage",
    )
    require(
        usage["requests"] == sum(statuses.values()) - statuses["rule"]
        and usage["completed"] == statuses["completed"] > 0
        and usage["reported_requests"] <= usage["completed"],
        "Unreconciled Live requests",
    )
    out["primary"] = describe(*map(list, zip(*main, strict=True)))
    out["deduplicated"] = describe(*map(list, zip(*unique, strict=True)))
    return out


def read_report(path, check_splits=False):
    data = json.loads(path.read_bytes())
    stats = summary(data, check_splits)
    require(data.get("results") == stats, "Results differ from paired records")
    return data


def prepare(path, settings):
    cases = {n: split(n) for n in ORDER}
    for n, rows in cases.items():
        require(
            (digest(rows), [r.expected_intent for r in rows]) == expected(n),
            f"{n}: changed order, labels or questions",
        )
    meta = dict(
        version=1,
        origin=ORIGIN,
        code=fingerprint(),
        driver=file_hash(Path(__file__)),
        model=settings.model,
        columns=COLUMNS,
        endpoint=hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest(),
    )
    if path.is_file():
        data = json.loads(path.read_bytes())
        require(all(data[k] == v for k, v in meta.items()), "Mismatched checkpoint or model")
        for name, items in cases.items():
            part = data["splits"][name]
            n = len(part["rows"])
            require(
                n <= len(items)
                and part["digest"] == digest(items)
                and part["duplicates"] == repeat_indices(items),
                "Changed checkpoint",
            )
            if n:
                describe(part["rows"], [r.expected_intent for r in items[:n]])
    else:
        data = meta | dict(
            started=now(),
            usage=dict.fromkeys(COUNTERS, 0),
            models=[],
            splits={
                n: dict(digest=digest(items), duplicates=repeat_indices(items), rows=[])
                for n, items in cases.items()
            },
        )
    return cases, data


async def measure(client, cases, data, reference, path, batch):
    for name in ORDER:
        records = data["splits"][name]["rows"]
        items = cases[name]
        print(name, len(records), len(items), flush=True)
        for start in range(len(records), len(items), batch):
            require(
                data["code"] == fingerprint() and data["driver"] == file_hash(Path(__file__)),
                "Source changed during the run",
            )
            before = snapshot(client)
            results = await asyncio.gather(
                *(
                    classify(client, data["model"], item, i, reference)
                    for i, item in enumerate(items[start : start + batch], start)
                )
            )
            after = snapshot(client)
            for key in COUNTERS:
                data["usage"][key] += after[key] - before[key]
            data["models"] = sorted(set(data["models"]) | client.response_models)
            records.extend(results)
            data["updated"] = now()
            save(path, data)
            if len(records) == len(items) or len(records) // 25 != start // 25 or start == 0:
                print(name, len(records), data["usage"], flush=True)
            attempts = [r[-1] for r in records if r[-1] != "rule"]
            if any(row[-1] in ("401", "402", "403", "404", "429") for row in results) or (
                len(attempts) >= 6 and "completed" not in attempts[-6:]
            ):
                raise RuntimeError("Gateway unavailable. Saved all attempts. No automatic retries.")
        print(name, describe(records, expected(name)[1])["paired"], flush=True)
    data["results"] = summary(data, check_splits=True)
    save(path, data)


async def run_live(args):
    from scripts.verify_shipping import settings_for_run

    require(
        args.reference is not None and args.report != ARCHIVE,
        "Supply a reference and new output path",
    )
    reference = reference_class(args.reference)
    config = settings_for_run(ROOT / "logs", True)
    cases, data = prepare(args.report, config)
    client = OpenAIResponsesClient(api_key=config.api_key, base_url=config.base_url)
    try:
        await measure(client, cases, data, reference, args.report, args.batch)
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Billable, sends all six splits")
    parser.add_argument("--reference", type=Path, help="Pinned original core/intent_recognizer.py")
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    parser.add_argument("--check-splits", action="store_true")
    parser.add_argument("--batch", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    if args.live:
        asyncio.run(run_live(args))
    data = read_report(args.report, args.check_splits)
    print(data["usage"])
    for name, row in data["results"].items():
        print(name, row["size"], row["before"]["correct"], row["after"]["correct"], row["paired"])


if __name__ == "__main__":
    main()
