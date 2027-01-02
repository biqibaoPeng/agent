"""One identical Responses request per pair. Default action only scores archived labels."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.intent.dynamic_label_benchmark import ROOT, digest
from benchmarks.intent.intent_boundary_benchmark import (
    ORDER,
    describe,
    expected,
    file_hash,
    repeat_indices,
    require,
    split,
)
from benchmarks.intent.live_intent_benchmark import (
    COUNTERS,
    SPLITS,
    PairedRequests,
    fingerprint,
    now,
    save,
    snapshot,
)
from echomind.evaluation.models import IntentTestCase
from echomind.intent.recognizer import IntentRecognizer
from echomind.intent.support import IntentSupport, normalize
from echomind.providers.openai_responses import OpenAIResponsesClient
from scripts.build_intent_support import digest_examples, public_examples

ARCHIVE = ROOT / "docs/evidence/intent_consensus.json"
BANK = ROOT / "data/models/intent-support-v1.npz"
BANK_SHA = "2d19e4038174e606a736f1df980559fc84c67fcf8f2b743681a004257e954625"
TRANSFER = "bitext"
BITEXT_SHA = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"
TRANSFER_SHA = "04833c15dfa5e8d2cb8e1dbe2c41674644d737432b28b9649ab730ec6f8006bc"
GROUPS = {
    "query": "contact_customer_service delivery_options delivery_period track_order",
    "account": "create_account delete_account edit_account recover_password registration_problems switch_account",
    "request": "cancel_order change_order change_shipping_address newsletter_subscription place_order set_up_shipping_address",
    "billing": "check_cancellation_fee check_invoice check_payment_methods check_refund_policy get_invoice get_refund payment_issue track_refund",
    "escalation": "contact_human_agent",
    "complaint": "complaint",
    "feedback": "review",
}
MAPPING = {label: intent for intent, labels in GROUPS.items() for label in labels.split()}


def transfer_cases(blocked):
    """Sample ten distinct prompts per original class by stable hash, never by prediction."""
    path = ROOT / "data/benchmarks/bitext-v11.csv"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == BITEXT_SHA, "Changed Bitext corpus")
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            text = row["instruction"].strip()
            key = normalize(text)
            if key and key not in blocked:
                groups[row["intent"]].setdefault(key, text)
    require(groups.keys() == MAPPING.keys(), "Bitext inventory changed")
    result = []
    for label in sorted(groups):
        keys = sorted(groups[label], key=lambda s: hashlib.sha256(s.encode()).digest())
        result.extend(IntentTestCase(groups[label][k], MAPPING[label]) for k in keys[:10])
    require(len(result) == 270, "Incomplete transfer set")
    return result


def inputs():
    rows = public_examples()
    require(digest_examples(rows) == BANK_SHA, "Wrong training set")
    cases = {name: split(name) for name in ORDER}
    cases[TRANSFER] = transfer_cases({s for s, _ in rows})
    return cases


def summarize(data, *, check_splits=False):
    parts = data["splits"]
    require(data["training"] == BANK_SHA, "Changed support bank")
    require(set(parts) == {*ORDER, TRANSFER}, "Incomplete evaluation")
    cases = inputs() if check_splits else None
    results, main, unique = {}, [], []
    for name, part in parts.items():
        rows, gold = part["rows"], part["gold"]
        if name == TRANSFER:
            require(
                part["digest"] == TRANSFER_SHA
                and len(rows) == 270
                and gold == [MAPPING[k] for k in sorted(MAPPING) for _ in range(10)],
                "Wrong transfer labels",
            )
        else:
            require((part["digest"], gold) == expected(name), "Changed intent set")
        if cases:
            require(
                part["digest"] == digest(cases[name])
                and part["duplicates"] == repeat_indices(cases[name]),
                "Changed data or repeat indices",
            )
        for a, b, ca, cb, fa, fb, status in rows:
            require(ca == cb and fa == fb, "Mismatched request or failure")
            if a != b:
                require(
                    "escalation" not in (a, b) and status == "completed" and not fa,
                    "Changed priority or fallback",
                )
        results[name] = describe(rows, gold)
        if name in SPLITS:
            pairs = list(zip(rows, gold, strict=True))
            main.extend(pairs)
            unique.extend(pair for i, pair in enumerate(pairs) if i not in part["duplicates"])
    require(len(main) == 1022 and len(unique) == 1017, "Wrong primary size")
    usage = data["usage"]
    require(
        usage["requests"] == sum(v["before"]["calls"] for v in results.values())
        and usage["completed"] == sum(v["statuses"].get("completed", 0) for v in results.values())
        and 0 < usage["completed"] <= usage["requests"],
        "Inconsistent usage",
    )
    results["primary"] = describe(*map(list, zip(*main, strict=True)))
    results["deduplicated"] = describe(*map(list, zip(*unique, strict=True)))
    return results


async def classify(client, model, case, index, bank):
    shared = PairedRequests(client)
    records = {}
    for arm in (0, 1) if index % 2 == 0 else (1, 0):
        rec = IntentRecognizer(
            "",
            model=model,
            client=shared,
            intent_strategy="retrieval",
            support=bank if arm else None,
        )
        shared.ids = []
        result = await rec.recognize(case.message, (case.context or {}).get("history"))
        require(shared.ids in ([], [0]), "Model prompt changed")
        records[arm] = result.intent.value, bool(shared.ids), result.provider_failed
    left, right = records[0], records[1]
    status = shared.calls[0][0] if shared.calls else "rule"
    return [left[0], right[0], left[1], right[1], left[2], right[2], status]


async def measure(output, path, batch):
    from benchmarks.shipping.verify_shipping import settings_for_run

    require(output.resolve() != ARCHIVE.resolve(), "Use a new checkpoint")
    conf = settings_for_run(ROOT / "logs", True)
    cases = inputs()
    with np.load(path, allow_pickle=False) as bank_file:
        require(bank_file["digest"].item() == BANK_SHA, "Wrong support bank")
    bank = IntentSupport.load(path)
    require(len(bank.labels) == 1179, "Wrong bank size")
    meta = {
        "model": conf.model,
        "endpoint": hashlib.sha256(conf.base_url.rstrip("/").encode()).hexdigest(),
        "code": fingerprint(),
        "support": file_hash(ROOT / "echomind/intent/support.py"),
        "driver": file_hash(Path(__file__)),
        "training": BANK_SHA,
        "bank": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    data = meta | {
        "started": now(),
        "usage": dict.fromkeys(COUNTERS, 0),
        "models": [],
        "splits": {
            name: {
                "digest": digest(group),
                "duplicates": repeat_indices(group),
                "gold": [c.expected_intent for c in group],
                "rows": [],
            }
            for name, group in cases.items()
        },
    }
    if output.exists():
        old = json.loads(output.read_bytes())
        require(all(old[k] == v for k, v in meta.items()), "Changed run settings")
        for name, part in data["splits"].items():
            require(old["splits"][name] | {"rows": []} == part, "Changed questions")
        data = old
    client = OpenAIResponsesClient(api_key=conf.api_key, base_url=conf.base_url)
    try:
        for name, group in cases.items():
            records = data["splits"][name]["rows"]
            for start in range(len(records), len(group), batch):
                before = snapshot(client)
                replies = await asyncio.gather(
                    *(
                        classify(client, conf.model, case, i, bank)
                        for i, case in enumerate(group[start : start + batch], start)
                    )
                )
                after = snapshot(client)
                for key in COUNTERS:
                    data["usage"][key] += after[key] - before[key]
                records.extend(replies)
                data["models"] = sorted(set(data["models"]) | client.response_models)
                data["updated"] = now()
                save(output, data)
                if len(records) == len(group) or start // 40 != len(records) // 40:
                    print(name, len(records), data["usage"], flush=True)
                attempts = [r[-1] for r in records if r[-1] != "rule"]
                if any(r[-1] in ("401", "402", "403", "404", "429") for r in replies) or (
                    len(attempts) >= 6 and "completed" not in attempts[-6:]
                ):
                    raise RuntimeError("Gateway unavailable, attempts retained")
        data["results"] = summarize(data)
        save(output, data)
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Billable paired run on 1356 inputs")
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    parser.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    if args.live:
        asyncio.run(measure(args.report, args.bank, args.batch))
    data = json.loads(args.report.read_bytes())
    results = summarize(data, check_splits=args.check_splits)
    require(data["results"] == results, "Archived results do not match predictions")
    for name, part in results.items():
        print(name, part["before"]["correct"], part["after"]["correct"], part["paired"])


if __name__ == "__main__":
    main()
