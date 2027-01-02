"""Paired EchoMind intent benchmark. Only the optional local runner requires PyTorch."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

from benchmarks.intent.intent_benchmark import FINEEC_LABELS, macro_f1
from echomind.evaluation.models import IntentTestCase
from echomind.intent.models import IntentCategory
from echomind.intent.recognizer import IntentRecognizer

ROOT = Path(__file__).resolve().parents[2]
HINT = ROOT / "third_party" / "official_dynamic" / "datasets" / "Hint3"
FINE = ROOT / "data" / "benchmarks" / "FineEC-10" / "data"
DATA = ROOT / "fixtures"
OFFICIAL_COMMIT = "b0665e615cc59d4bc90211a395dc9bae02ccfba2"
FINE_COMMIT = "352079069bb49ca27f97cde99ef6a1f27de1320b"
DATASETS = ("support_zh", "shipping", "fineec", "curekart")
# Keep the original benchmark reproducible. Opt into this held-out domain explicitly.
HOLDOUT = "sofmattress"

# A project-side transfer task. Many-to-one mappings cannot measure native accuracy.
CUREKART = {
    "query": (
        "order_status",
        "check_pincode",
        "store_information",
        "expiry_date",
        "original_product",
        "recommend_product",
        "consult_start",
        "call_center",
        "franchise",
        "side_effect",
        "order_query",
        "immunity",
        "international_shipping",
        "refer_earn",
        "work_from_home",
    ),
    "complaint": ("delay_in_parcel",),
    "request": (
        "order_taking",
        "resume_delivery",
        "cancel_order",
        "modify_address",
        "user_goal_form",
        "start_over",
    ),
    "billing": ("refunds_returns_replacements", "payment_and_bill", "modes_of_payments"),
    "escalation": ("chat_with_agent",),
    "account": ("sign_up",),
    "technical": ("portal_issue",),
}
CUREKART_LABELS = {label: intent for intent, labels in CUREKART.items() for label in labels}

# Chosen from the training taxonomy, before running either model on the test split.
SOFMATTRESS = {
    "query": (
        "100_night_trial_offer",
        "about_sof_mattress",
        "check_pincode",
        "comparison",
        "distributors",
        "ergo_features",
        "mattress_cost",
        "offers",
        "order_status",
        "ortho_features",
        "pillows",
        "product_variants",
        "warranty",
        "what_size_to_order",
    ),
    "billing": ("cod", "emi", "return_exchange"),
    "request": ("cancel_order", "lead_gen", "size_customization"),
    "complaint": ("delay_in_delivery",),
}
SOFMATTRESS_LABELS = {label: intent for intent, labels in SOFMATTRESS.items() for label in labels}


def public_cases(path: Path, mapping: dict[str, str]) -> list[IntentTestCase]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".csv":
            rows = csv.DictReader(f)
            field = "sentence"
        else:
            rows = (json.loads(line) for line in f if line.strip())
            field = "text"
        return [IntentTestCase(row[field], mapping[row["label"]]) for row in rows]


def clean_support(train, test):
    """Drop exact text overlaps from the support pool, retaining the complete test set."""

    def key(row):
        return " ".join(row.message.casefold().split())

    blocked = {key(row) for row in test}
    return [row for row in train if key(row) not in blocked]


def digest(cases):
    payload = json.dumps([vars(row) for row in cases], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_dataset(name, use_train):
    train = []
    meta = {}
    if name in ("support_zh", "shipping"):
        path = DATA / ("intent_support_zh.json" if name == "support_zh" else "shipping.json")
        raw = json.loads(path.read_text(encoding="utf-8"))
        cases = [IntentTestCase(**row) for row in raw["intent_cases"]]
    elif name == "fineec":
        mapping = {k: v.value for k, v in FINEEC_LABELS.items()}
        cases = public_cases(FINE / "test.jsonl", mapping)
        train = public_cases(FINE / "train.jsonl", mapping)
        meta = {"revision": FINE_COMMIT, "mapping": mapping}
    elif name in ("curekart", HOLDOUT):
        mapping = CUREKART_LABELS if name == "curekart" else SOFMATTRESS_LABELS
        cases = public_cases(HINT / "test" / f"{name}_test.csv", mapping)
        train = public_cases(HINT / "train" / f"{name}_train.csv", mapping)
        meta = {"revision": OFFICIAL_COMMIT, "mapping": mapping}
    else:
        raise ValueError(name)
    if not cases or any(not c.message.strip() for c in cases):
        raise ValueError("empty dataset or message")
    support = clean_support(train, cases) if use_train else []
    return (
        cases,
        support,
        {
            **meta,
            "full_test_size": len(cases),
            "train_size": len(train),
            "support_size": len(support),
            "support_sha256": digest(support),
        },
    )


def score(gold, predicted):
    if not gold or len(gold) != len(predicted):
        raise ValueError("need one prediction per labeled case")
    correct = sum(g == p for g, p in zip(gold, predicted, strict=True))
    labels = sorted(set(gold))
    return {
        "correct": correct,
        "accuracy": correct / len(gold),
        "macro_f1": macro_f1(gold, predicted, labels=labels),
        "correct_by_class": {
            lbl: sum(g == p == lbl for g, p in zip(gold, predicted, strict=True)) for lbl in labels
        },
    }


def paired(gold, before, after):
    base, current = score(gold, before), score(gold, after)
    outcomes = Counter((g == a, g == b) for g, a, b in zip(gold, before, after, strict=True))
    wins = outcomes[False, True]
    losses = outcomes[True, False]
    n = wins + losses
    # Two-sided exact McNemar test, conditional on discordant pairs.
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return {
        "accuracy_pp": round(100 * (wins - losses) / len(gold), 4),
        "macro_f1_pp": round(100 * (current["macro_f1"] - base["macro_f1"]), 4),
        "corrected": wins,
        "regressed": losses,
        "both_correct": outcomes[True, True],
        "both_wrong": outcomes[False, False],
        "mcnemar_p": min(1.0, 2 * tail / (2**n)),
    }


async def evaluate(name, client, cases, support, batch_size):
    strategy = {"before": "static", "retrieval": "retrieval", "after": "dynamic"}[name]
    rec = IntentRecognizer("", model=client.info["model"], client=client, intent_strategy=strategy)
    for row in support:
        rec.learn(row.message, IntentCategory(row.expected_intent))
    calls, inputs, outputs = client.calls, client.inputs, client.outputs
    predictions = []
    failed = []
    started = time.perf_counter()
    for i in range(0, len(cases), batch_size):
        batch = cases[i : i + batch_size]
        results = await asyncio.gather(
            *(rec.recognize(row.message, (row.context or {}).get("history")) for row in batch)
        )
        if client.error is not None:
            raise client.error
        for j, result in enumerate(results):
            predictions.append(result.intent.value)
            if result.provider_failed:
                failed.append(i + j)
        if len(predictions) == len(cases) or i % (batch_size * 5) == 0:
            print(f"{name}: {len(predictions)}/{len(cases)}", flush=True)
    elapsed = time.perf_counter() - started
    gold = [row.expected_intent for row in cases]
    return {
        **score(gold, predictions),
        "calls": client.calls - calls,
        "input_tokens": client.inputs - inputs,
        "output_tokens": client.outputs - outputs,
        "elapsed_s": round(elapsed, 3),
        "ms_per_case": round(elapsed * 1000 / len(cases), 2),
        "classification_failed_indices": failed,
        "retrievals": rec.dynamic_stats["retrievals"],
        "refinement": rec.dynamic_stats if name == "after" else None,
        "cache_hits": rec.cache_hits,
        "predictions": predictions,
    }


async def compare(client, name, *, batch_size=1, use_train=False, limit=None):
    cases, support, meta = load_dataset(name, use_train)
    cases = cases[:limit]
    gold = [c.expected_intent for c in cases]
    methods = {}
    for method in ("before", "retrieval", "after"):
        methods[method] = await evaluate(method, client, cases, support, batch_size)
    changes = {}
    for a, b in (("before", "after"), ("before", "retrieval"), ("retrieval", "after")):
        changes[f"{a}_to_{b}"] = paired(gold, methods[a]["predictions"], methods[b]["predictions"])
    return {
        "dataset": name,
        **meta,
        "samples": len(gold),
        "test_sha256": digest(cases),
        "gold": gold,
        "support_by_class": dict(Counter(gold)),
        "systems": methods,
        "changes": changes,
    }


async def main():
    from benchmarks.intent.intent_local_model import LocalModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "data/models/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset", nargs="+", choices=(*DATASETS, HOLDOUT), default=DATASETS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Smoke only. Omit for complete test splits.")
    parser.add_argument(
        "--learn", action="store_true", help="Add the same clean support split to every arm."
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch-size and limit must be positive")
    if not args.model.is_dir():
        parser.error(f"missing local model directory {args.model}")
    client = LocalModel(args.model)
    await client.create(messages=[{"role": "user", "content": "你好"}], max_tokens=8)
    report = {"runtime": client.info, "batch_size": args.batch_size, "datasets": {}}
    for name in args.dataset:
        print(f"Evaluating {name}", flush=True)
        result = await compare(
            client, name, batch_size=args.batch_size, use_train=args.learn, limit=args.limit
        )
        report["datasets"][name] = result
        print(json.dumps(result["changes"], indent=2), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    asyncio.run(main())
