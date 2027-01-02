"""Paired V4/V5 and V5/V6 service studies. Share only identical requests within a pair."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from benchmarks.intent import intent_recovery_split as recovery
from benchmarks.intent import intent_revision as v4
from benchmarks.intent.audit_intent_changes import intervals
from benchmarks.intent.dynamic_label_benchmark import paired
from benchmarks.intent.intent_boundary_benchmark import describe, file_hash, require
from benchmarks.intent.intent_focus_split import FOCUS, FOCUS_SHA, QUOTAS, inputs
from benchmarks.intent.live_intent_benchmark import (
    COUNTERS,
    SPLITS,
    PairedRequests,
    now,
    save,
    snapshot,
)
from echomind.intent.recognizer import IntentRecognizer
from echomind.intent.support import IntentSupport
from echomind.providers.openai_responses import OpenAIResponsesClient

ROOT = v4.ROOT
ARCHIVE = ROOT / "docs/evidence/intent_focus.json"
RECOVERY = ARCHIVE.with_name("intent_recovery.json")
V5_DIGEST = "299fc03aec2f502b620de35bf5d85baf083982b236e0c8c3dd6909ce1a168b68"
LABELS = ("complaint", "escalation")
TRANSFER = (v4.v3.TRANSFER, v4.ADDITIONAL)


def sources():
    return v4.sources() | {
        "service": file_hash(ROOT / "echomind/intent/service.py"),
        "splitter": file_hash(ROOT / "benchmarks/intent/intent_focus_split.py"),
        "experiment": file_hash(Path(__file__)),
        "recovery": file_hash(ROOT / "echomind/intent/recovery.py"),
        "holdout": file_hash(ROOT / "benchmarks/intent/intent_recovery_split.py"),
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


def is_recovery(data):
    require(data.get("comparison", "v4-v5") in ("v4-v5", "v5-v6"), "Unknown comparison")
    return data.get("comparison") == "v5-v6"


def cases_for(data):
    return recovery.inputs() if is_recovery(data) else inputs()


def validate(data, *, partial=False, check_splits=False, check_code=False):
    bank, ref = references()
    current = is_recovery(data)
    if current:
        ref[recovery.NEW] = {
            "digest": recovery.SIGNATURE,
            "duplicates": [],
            "gold": [
                v4.v3.MAPPING[label] for label, n in recovery.QUOTAS.items() for _ in range(n)
            ],
        }
    require(data["bank"] == bank and data["training"] == v4.v3.BANK_SHA, "Changed support")
    require(set(ref) == set(data["splits"]), "Missing evaluation split")
    if check_code:
        require(data["sources"] == sources(), "Changed inference code")
    groups = cases_for(data) if check_splits else None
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
                require(a == b and (current or not ca and not cb), "Lost a contact request")
            elif b == "escalation":
                expected.append(i)
            require(ca or not cb, "Unexpected additional call")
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
        output[name] = results(g["rows"], g["gold"], bootstrap=name in (FOCUS, recovery.NEW))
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
    if is_recovery(data):
        for key, names in (
            ("primary", SPLITS),
            ("transfer", TRANSFER),
            (FOCUS, [FOCUS]),
            (recovery.NEW, [recovery.NEW]),
        ):
            parts = [groups[name] for name in names]
            rows = [r for part in parts for r in part["rows"]]
            gold = [g for part in parts for g in part["gold"]]
            output[key]["commerce"] = {
                arm: {
                    label: metrics(gold, [r[i] for r in rows], label)
                    | {
                        "as_" + other: sum(
                            g == label and r[i] == other for g, r in zip(gold, rows, strict=True)
                        )
                    }
                    for label, other in (("query", "request"), ("request", "query"))
                }
                for i, arm in enumerate(("before", "after"))
            }
    return output


async def classify(client, model, case, index, bank, *, current=False):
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
            service_review=current or bool(arm),
            service_recovery=current and bool(arm),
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
    return row + [status], confirmation and pair[0][0] != "escalation"


async def measure(path, batch, *, current=False):
    from benchmarks.shipping.verify_shipping import settings_for_run

    require((ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch checkpoint")
    settings = settings_for_run(ROOT / "logs", True)
    groups = recovery.inputs() if current else inputs()
    bank_path = v4.v3.BANK
    meta = {
        "sources": sources(),
        "model": settings.model,
        "endpoint": hashlib.sha256(settings.base_url.rstrip("/").encode()).hexdigest(),
        "training": v4.v3.BANK_SHA,
        "bank": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
    }
    if current:
        meta["comparison"] = "v5-v6"
    data = meta | {
        "started": now(),
        "models": [],
        "usage": dict.fromkeys(COUNTERS, 0),
        "splits": {k: v4.split_info(v) | {"rows": [], "confirm": []} for k, v in groups.items()},
    }
    if path.exists():
        data = json.loads(path.read_bytes())
        require(is_recovery(data) == current, "Different comparison")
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
                        classify(
                            client,
                            settings.model,
                            c,
                            i,
                            bank,
                            **({"current": True} if current else {}),
                        )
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
    parser.add_argument(
        "--live", action="store_true", help="Billable paired run on the selected splits"
    )
    parser.add_argument(
        "--recovery", action="store_true", help="V5 vs V6, including a new 600-case split"
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--check-splits", action="store_true")
    parser.add_argument("--check-code", action="store_true")
    args = parser.parse_args()
    args.report = args.report or (RECOVERY if args.recovery else ARCHIVE)
    if args.report.resolve() == ARCHIVE.resolve():
        require(file_hash(ARCHIVE) == V5_DIGEST, "Changed V5 evidence")
    if args.live:
        asyncio.run(measure(args.report, args.batch, current=args.recovery))
    data = json.loads(args.report.read_bytes())
    require(is_recovery(data) == args.recovery, "Use --recovery for V6")
    report = summarize(data, check_splits=args.check_splits, check_code=args.check_code)
    require(data["results"] == report, "Changed metrics")
    for name in ("primary", "transfer", FOCUS, *([recovery.NEW] if args.recovery else [])):
        print(name, report[name]["paired"], report[name]["ci95"])


if __name__ == "__main__":
    main()
