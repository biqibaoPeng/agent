"""Paired V4/V5 Live evaluation with a separate, fixed minority-class challenge."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from core.intent_recognizer import IntentRecognizer
from core.intent_support import IntentSupport
from core.openai_responses import OpenAIResponsesClient
from evaluation import intent_revision as v4
from evaluation.dynamic_label_benchmark import paired
from evaluation.intent_boundary_benchmark import describe, file_hash, require
from evaluation.intent_focus_split import FOCUS, FOCUS_SHA, QUOTAS, inputs
from evaluation.live_intent_benchmark import COUNTERS, SPLITS, PairedRequests, now, save, snapshot
from scripts.audit_intent_changes import intervals

ROOT = v4.ROOT
ARCHIVE = ROOT / "docs/evidence/intent_focus.json"
LABELS = ("complaint", "escalation")
TRANSFER = (v4.v3.TRANSFER, v4.ADDITIONAL)


def sources():
    return v4.sources() | {
        "service": file_hash(ROOT / "core/service_intents.py"),
        "splitter": file_hash(ROOT / "evaluation/intent_focus_split.py"),
        "experiment": file_hash(Path(__file__)),
    }


def metrics(gold, pred, label):
    tp = sum(g == p == label for g, p in zip(gold, pred, strict=True))
    total, hits = gold.count(label), pred.count(label)
    return {
        "tp": tp,
        "fp": hits - tp,
        "fn": total - tp,
        "precision": tp / hits if hits else 0.0,
        "recall": tp / total if total else 0.0,
        "f1": 2 * tp / (total + hits) if total + hits else 0.0,
    }


def results(rows, gold, *, bootstrap=False):
    scores = describe(rows, gold)
    before, after = ([row[i] for row in rows] for i in (0, 1))
    for label in LABELS:
        if label not in gold:
            continue
        selected = [i for i, g in enumerate(gold) if g == label]
        both = paired(
            [label] * len(selected),
            [before[i] for i in selected],
            [after[i] for i in selected],
        )
        scores[label] = {
            "before": metrics(gold, before, label),
            "after": metrics(gold, after, label),
            "recall_p": both["mcnemar_p"],
        }
    if bootstrap:
        scores["ci95"] = intervals(list(zip(gold, before, after, strict=True)))
    return scores


def references():
    ref = json.loads(v4.ARCHIVE.read_bytes())
    previous = {
        k: {x: group[x] for x in ("digest", "gold", "duplicates")}
        for k, group in ref["splits"].items()
    }
    return ref["bank"], previous | {
        FOCUS: {
            "digest": FOCUS_SHA,
            "duplicates": [],
            "gold": [v4.v3.MAPPING[label] for label, n in QUOTAS.items() for _ in range(n)],
        }
    }


def validate(data, *, partial=False, check_splits=False, check_code=False):
    bank, ref = references()
    require(data["bank"] == bank and data["training"] == v4.v3.BANK_SHA, "Changed support")
    require(set(ref) == set(data["splits"]), "Missing evaluation split")
    if check_code:
        require(data["sources"] == sources(), "Changed inference code")
    groups = inputs() if check_splits else None
    requests = completed = 0
    for name, info in ref.items():
        group = data["splits"][name]
        if groups:
            require(v4.split_info(groups[name]) == info, "Split disagrees with public cases")
        rows, confirm = group["rows"], group["confirm"]
        require(group == info | {"rows": rows, "confirm": confirm}, "Changed gold or cases")
        require(len(rows) <= len(info["gold"]), "Too many observations")
        if not partial or rows:
            describe(rows, info["gold"][: len(rows)] if partial else info["gold"])
        expected = []
        for i, (a, b, ca, cb, fa, fb, status) in enumerate(rows):
            if a == "escalation":
                require(a == b and not ca and not cb, "Lost a direct request")
            elif b == "escalation":
                expected.append(i)
            require(ca or not cb, "Additional V5 call")
            require(
                (ca, fa) == (cb, fb) or (ca and not cb and b == "escalation"),
                "Divergent provider path",
            )
            requests += ca
            completed += status == "completed"
        require(confirm == expected and all(type(i) is int for i in confirm), "Unverified consent")
    usage = data["usage"]
    require(
        set(usage) == set(COUNTERS)
        and all(type(v) is int and v >= 0 for v in usage.values())
        and usage["requests"] == requests
        and usage["completed"] == completed
        and usage["reported_requests"] <= completed
        and (partial or completed > 0),
        "Inconsistent Live totals",
    )


def summarize(data, **checks):
    validate(data, **checks)
    groups = data["splits"]
    output = {}
    for name, g in groups.items():
        output[name] = results(g["rows"], g["gold"], bootstrap=name == FOCUS)
        output[name]["confirmations"] = len(g["confirm"])
    for key, names in (("primary", SPLITS), ("deduplicated", SPLITS), ("transfer", TRANSFER)):
        samples = [
            (row, group["gold"][i])
            for name in names
            for group in [groups[name]]
            for i, row in enumerate(group["rows"])
            if key != "deduplicated" or i not in group["duplicates"]
        ]
        output[key] = results(*map(list, zip(*samples, strict=True)), bootstrap=True)
    return output


async def classify(client, model, case, index, bank):
    shared = PairedRequests(client)
    pair = {}
    confirmation = False
    for arm in (0, 1) if index % 2 == 0 else (1, 0):
        recognizer = IntentRecognizer(
            "",
            model=model,
            client=shared,
            intent_strategy="retrieval",
            support=bank,
            service_review=bool(arm),
        )
        shared.ids = []
        answer = await recognizer.recognize(case.message, (case.context or {}).get("history"))
        require(shared.ids in ([], [0]), "Multiple calls or different prompts")
        pair[arm] = (answer.intent.value, bool(shared.ids), answer.provider_failed)
        if arm and answer.intent.value == "escalation":
            confirmation = not recognizer.permits_handoff(case.message)
    require(len(shared.calls) <= 1, "Different provider requests")
    status = shared.calls[0][0] if shared.calls else "rule"
    row = [x for column in zip(pair[0], pair[1], strict=True) for x in column]
    return row + [status], confirmation


async def measure(path, batch):
    from scripts.verify_shipping import settings_for_run

    require((ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch checkpoint")
    settings = settings_for_run(ROOT / "logs", True)
    groups = inputs()
    bank_path = v4.v3.BANK
    meta = {
        "sources": sources(),
        "model": settings.model,
        "endpoint": hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest(),
        "training": v4.v3.BANK_SHA,
        "bank": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
    }
    data = meta | {
        "started": now(),
        "models": [],
        "usage": dict.fromkeys(COUNTERS, 0),
        "splits": {k: v4.split_info(v) | {"rows": [], "confirm": []} for k, v in groups.items()},
    }
    if path.exists():
        data = json.loads(path.read_bytes())
        require(all(data[k] == v for k, v in meta.items()), "Changed run settings")
    validate(data, partial=True)
    bank = IntentSupport.load(bank_path, contrast=True)
    client = OpenAIResponsesClient(api_key=settings.api_key, base_url=settings.base_url)
    try:
        for name, cases in groups.items():
            part = data["splits"][name]
            rows = part["rows"]
            for start in range(len(rows), len(cases), batch):
                require(sources() == meta["sources"], "Changed source during Live run")
                before = snapshot(client)
                pairs = await asyncio.gather(
                    *(
                        classify(client, settings.model, c, i, bank)
                        for i, c in enumerate(cases[start : start + batch], start)
                    )
                )
                after = snapshot(client)
                for key in COUNTERS:
                    data["usage"][key] += after[key] - before[key]
                for row, confirm in pairs:
                    if confirm:
                        part["confirm"].append(len(rows))
                    rows.append(row)
                data["models"] = sorted(set(data["models"]) | client.response_models)
                data["updated"] = now()
                save(path, data)
                if start // 40 != len(rows) // 40 or len(rows) == len(cases):
                    print(name, len(rows), data["usage"], flush=True)
                attempts = [r[-1] for r in rows if r[-1] != "rule"]
                if any(row[-1] in {"401", "402", "403", "404", "429"} for row, _ in pairs) or (
                    len(attempts) >= 6 and "completed" not in attempts[-6:]
                ):
                    raise RuntimeError("Gateway unavailable. Failed pairs retained.")
        data["results"] = summarize(data)
        save(path, data)
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Billable paired run on 2,126 inputs")
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    parser.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--check-splits", action="store_true")
    parser.add_argument("--check-code", action="store_true")
    args = parser.parse_args()
    if args.live:
        asyncio.run(measure(args.report, args.batch))
    data = json.loads(args.report.read_bytes())
    report = summarize(data, check_splits=args.check_splits, check_code=args.check_code)
    require(data["results"] == report, "Changed metrics")
    for name in ("primary", "transfer", FOCUS):
        print(name, report[name]["paired"], report[name]["ci95"])


if __name__ == "__main__":
    main()
