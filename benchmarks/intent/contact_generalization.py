"""Independent after removing training, templates, earlier evaluations and ambiguous duplicates."""

import argparse
import asyncio
import collections
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.intent import intent_focus as study
from benchmarks.intent import intent_recovery_split as frozen
from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.recheck_intent_failures import fingerprint
from echomind.intent.recovery import _base_contact, _spelling_contact
from echomind.intent.service import wants_person

EXTRA = "contact_generalization"
SIGNATURE = "354905fb27bffec43f3ada50ba06697dcd599292b2efb76ebb6c206919defc52"
QUOTAS = [
    ("contact_human_agent", 300),
    ("contact_customer_service", 300),
    ("complaint", 50),
    ("review", 50),
    ("change_shipping_address", 50),
    ("place_order", 50),
]


def additional():
    seen = {frozen.normalize(x.message) for v in frozen.inputs().values() for x in v}
    seen.update(text for text, _ in frozen.v3.public_examples())
    seen.update(frozen.normalize(t) for _, *items in frozen._TOPICS.values() for t in items)
    seen.update(frozen.normalize(t) for items in frozen._TEMPLATES.values() for t in items)
    cases = {}
    labels = collections.defaultdict(set)
    path = frozen.v3.ROOT / "data/benchmarks/bitext-v11.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            text = frozen.normalize(r["instruction"])
            if text and text not in seen:
                labels[text].add(r["intent"])
                cases.setdefault(text, r["instruction"].strip())
    dataset = []
    for label, n in QUOTAS:
        keys = [k for k, v in labels.items() if v == {label}]
        ordered = sorted(
            keys, key=lambda k: hashlib.sha256(("contact-reliability:1:" + k).encode()).digest()
        )
        dataset.extend(
            frozen.IntentTestCase(cases[t], frozen.v3.MAPPING[label]) for t in ordered[:n]
        )
    require(frozen.digest(dataset) == SIGNATURE, "Changed unseen service sample")
    return dataset


ARCHIVE = study.ARCHIVE.with_name("intent_generalization.json")
INITIAL = "f15218b099d1c6d01c49a1ffe511977b0844c78c4948c08494cf58ca5e468585"


def sources():
    return study.sources() | {"extension": file_hash(Path(__file__))}


def initial_digest():
    """Prove the additions leave the first-round commerce and classification path intact."""
    path = study.ROOT / "echomind/intent/recovery.py"
    first = path.read_text(encoding="utf8").partition("# Negation of knowledge")[0].rstrip()
    original = first.replace("def _base_contact(", "def contact_intent(") + "\n"
    # The experiment hashed the exact imports from the flat package.
    original = original.replace(
        "from echomind.intent.service import ", "from core.service_intents import ", 1
    )
    return hashlib.sha256(original.encode()).hexdigest()


def retrospective(source, groups):
    """Run just the new priority gate. All other message paths must remain unchanged."""
    recognizer = study.IntentRecognizer("", intent_strategy="retrieval")
    changes = []
    for name, cases in groups.items():
        for i, case in enumerate(cases):
            msg = case.message
            if not _spelling_contact(msg) or _base_contact(msg) or wants_person(msg):
                continue
            priority = recognizer.priority_intent(msg)
            if (
                priority is None
                or priority.value != "escalation"
                or recognizer.permits_handoff(msg)
            ):
                continue
            row = source["splits"][name]["rows"][i]
            if row[1] != "escalation":
                changes.append([name, i])
    return changes


def project(source, data):
    """Return a view. No new model response is attributed to a historical query."""
    projected = deepcopy(source)
    seen = set()
    for name, i in data["priority_changes"]:
        require(type(i) is int and (name, i) not in seen, "Duplicate priority change")
        seen.add((name, i))
        group = projected["splits"][name]
        require(0 <= i < len(group["rows"]), "Unknown contact case")
        row = group["rows"][i]
        require(row[1] != "escalation" and row[2], "Not a new contact")
        row[1], row[3], row[5] = "escalation", False, False
        group["confirm"] = sorted([*group["confirm"], i])
    projected.pop("results", None)
    study.validate(projected)
    return projected


def verify_frozen(source, data):
    """Use only for the archived comparison. A live resume must verify the new checkout."""
    require(data["sources"] == baseline.intent_sources("extension"), "Changed implementation")
    require(
        source["sources"] == baseline.intent_sources() | {"recovery": INITIAL},
        "Changed baseline computation",
    )
    return verify(source, data)


def verify(source, data, *, partial=False, check_code=False, check_splits=False):
    study.validate(source)
    require(
        study.is_recovery(source) and data["original"] == fingerprint(source),
        "Wrong first comparison",
    )
    require(
        source["model"] == data["model"] and source["endpoint"] == data["endpoint"],
        "Changed provider",
    )
    require(data["digest"] == SIGNATURE, "Changed sample")
    if check_code:
        require(data["sources"] == sources(), "Changed implementation")
        if source["sources"]["recovery"] == INITIAL:
            require(initial_digest() == INITIAL, "The initial classifier cannot be replayed")
        require(
            source["sources"] in (study.sources(), study.sources() | {"recovery": INITIAL}),
            "Changed baseline computation",
        )
    if check_splits:
        groups = study.cases_for(source)
        require(
            retrospective(source, groups) == data["priority_changes"], "Changed priority decisions"
        )
        additional()
    rows = data["rows"]
    gold = [frozen.v3.MAPPING[k] for k, n in QUOTAS for _ in range(n)]
    require(len(rows) <= len(gold) and (partial or len(rows) == len(gold)), "Incomplete holdout")
    if rows:
        study.describe(rows, gold[: len(rows)])
    confirms = []
    for i, (a, b, ca, cb, fa, fb, status) in enumerate(rows):
        require(not cb or ca, "Unexpected extra call")
        require(
            (ca, fa) == (cb, fb) or (ca and not cb and b == "escalation"), "Divergent inference"
        )
        require(a != "escalation" or a == b, "Lost a prior escalation")
        if b == "escalation" and a != b:
            confirms.append(i)
    require(data["confirm"] == confirms, "Missing consent cases")
    u = data["usage"]
    require(
        set(u) == set(study.COUNTERS)
        and all(type(x) is int and x >= 0 for x in u.values())
        and u["requests"] == sum(r[2] for r in rows)
        and u["reported_requests"] <= u["completed"] == sum(r[-1] == "completed" for r in rows)
        and (partial or u["completed"] > 0),
        "Invalid provider totals",
    )
    if partial:
        return
    projected = project(source, data)
    result = study.results(rows, gold, bootstrap=True)
    result["confirmations"] = len(confirms)
    projected["splits"][EXTRA] = dict(
        gold=gold, rows=rows, confirm=confirms, digest=SIGNATURE, duplicates=[]
    )
    projected["extension"] = fingerprint(data)
    return result, projected


async def measure(source, path, batch):
    from benchmarks.shipping.verify_shipping import settings_for_run

    require(
        (study.ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch checkpoint"
    )
    config = settings_for_run(study.ROOT / "logs", True)
    study.validate(source, check_splits=True)
    cases = additional()
    meta = dict(
        model=config.model,
        endpoint=hashlib.sha256(config.base_url.rstrip("/").encode()).hexdigest(),
        sources=sources(),
        original=fingerprint(source),
        digest=SIGNATURE,
        priority_changes=retrospective(source, study.cases_for(source)),
    )
    data = meta | dict(
        rows=[], confirm=[], models=[], usage=dict.fromkeys(study.COUNTERS, 0), started=study.now()
    )
    if path.exists():
        data = json.loads(path.read_bytes())
        require(all(data[k] == v for k, v in meta.items()), "Changed experiment")
    verify(source, data, partial=True, check_code=True)
    rows = data["rows"]
    bank = study.IntentSupport.load(frozen.v3.BANK, contrast=True)
    client = study.OpenAIResponsesClient(api_key=config.api_key, base_url=config.base_url)
    try:
        for start in range(len(rows), len(cases), batch):
            require(data["sources"] == sources(), "Implementation changed during Live benchmark")
            before = study.snapshot(client)
            pairs = await asyncio.gather(
                *(
                    study.classify(client, config.model, c, i, bank, current=True)
                    for i, c in enumerate(cases[start : start + batch], start)
                )
            )
            after = study.snapshot(client)
            for k in study.COUNTERS:
                data["usage"][k] += after[k] - before[k]
            for row, confirmation in pairs:
                if confirmation:
                    data["confirm"].append(len(rows))
                rows.append(row)
            data["models"] = sorted(set(data["models"]) | client.response_models)
            data["updated"] = study.now()
            study.save(path, data)
            if len(rows) % 40 == 0:
                print(len(rows), data["usage"], flush=True)
            attempts = [r[-1] for r in rows if r[-1] != "rule"]
            if any(p[0][-1] in {"401", "402", "403", "404", "429"} for p in pairs) or (
                len(attempts) >= 6 and "completed" not in attempts[-6:]
            ):
                raise RuntimeError("Gateway unavailable. Failed pairs retained.")
    finally:
        await client.close()
    data["results"], _ = verify(source, data, check_code=True)
    study.save(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, default=study.RECOVERY)
    parser.add_argument("--report", type=Path, default=ARCHIVE)
    parser.add_argument("--live", action="store_true", help="At most 800 additional requests")
    parser.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--check-code", action="store_true")
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    source = json.loads(args.first.read_bytes())
    if args.live:
        asyncio.run(measure(source, args.report, args.batch))
    data = json.loads(args.report.read_bytes())
    result, combined = verify(
        source, data, check_code=args.check_code, check_splits=args.check_splits
    )
    require(result == data["results"], "Changed generalization metrics")
    print("Live", result)
    print(
        "priority changes",
        len(data["priority_changes"]),
        "new confirmations",
        sum(len(g["confirm"]) for g in combined["splits"].values()),
    )


if __name__ == "__main__":
    main()
