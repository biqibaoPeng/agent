"""Recalculate the saved comparison on a CPU, optionally checking the source splits."""

import argparse
import asyncio
import json
import math
from collections import Counter
from pathlib import Path

from benchmarks.intent.dynamic_label_benchmark import (
    DATASETS,
    ROOT,
    digest,
    load_dataset,
    paired,
    score,
)
from echomind.intent.models import IntentCategory
from echomind.intent.recognizer import IntentRecognizer

ARMS = ("before", "retrieval", "after")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_scores(dataset):
    name, gold = dataset["dataset"], dataset["gold"]
    check(len(gold) == dataset["samples"] == dataset["full_test_size"], f"{name}: partial split")
    check(Counter(gold) == dataset["support_by_class"], f"{name}: incorrect class counts")
    labels = {category.value for category in IntentCategory}
    check(set(gold) <= labels, f"{name}: invalid gold")
    systems = dataset["systems"]
    for arm in ARMS:
        result = systems[arm]
        predictions = result["predictions"]
        check(set(predictions) <= labels, f"{name}/{arm}: invalid predictions")
        for key, value in score(gold, predictions).items():
            # The final float can differ by an ulp across Python versions.
            valid = (
                math.isclose(result[key], value, rel_tol=0, abs_tol=1e-12)
                if isinstance(value, float)
                else result[key] == value
            )
            check(valid, f"{name}/{arm}: inconsistent {key}")
    for first, second in (("before", "retrieval"), ("before", "after"), ("retrieval", "after")):
        key = f"{first}_to_{second}"
        delta = paired(gold, systems[first]["predictions"], systems[second]["predictions"])
        check(delta == dataset["changes"][key], f"{name}: inconsistent {key}")
    stats = systems["after"]["refinement"]
    total = sum(stats[f"refinement_{k}"] for k in ("successes", "unchanged", "fallbacks"))
    check(total == stats["refinement_attempts"], f"{name}: inconsistent refinement counts")


async def verify_split(dataset, learn):
    name = dataset["dataset"]
    cases, _, metadata = load_dataset(name, learn)
    check(digest(cases) == dataset["test_sha256"], f"{name}: examples or order changed")
    check([case.expected_intent for case in cases] == dataset["gold"], f"{name}: gold changed")
    for key, value in metadata.items():
        check(dataset[key] == value, f"{name}: changed {key}")
    if learn:
        return ""
    reference = None
    for strategy in ("static", "retrieval", "dynamic"):
        rec = IntentRecognizer("", intent_strategy=strategy)
        predicted = [
            (await rec.recognize(case.message, (case.context or {}).get("history"))).intent.value
            for case in cases
        ]
        check(not any(rec.dynamic_stats.values()), f"{name}: unexpected demo retrieval")
        if reference is None:
            reference = predicted
        check(reference == predicted, f"{name}: demo predictions changed with {strategy}")
    return f"  demo={score(dataset['gold'], reference)['accuracy']:.2%}"


async def verify_reference():
    """Exercise the authors' top-k function with EchoMind's features on both sides."""
    import pandas as pd
    import torch
    from third_party.official_dynamic.scripts import model as upstream

    from echomind.intent.recognizer import _cosine

    rec = IntentRecognizer("", intent_strategy="retrieval")
    rows = [(text, cat.value) for cat, texts in rec._templates.items() for text in texts]
    frame = pd.DataFrame(rows, columns=["sentence", "label"])

    class Encoder:
        def encode(self, text, *, convert_to_tensor):
            if isinstance(text, str):
                return torch.tensor(rec._local_embedding(text), dtype=torch.float64)
            return torch.stack([self.encode(t, convert_to_tensor=True) for t in text])

    cases, _, _ = load_dataset("support_zh", False)
    same_order = 0
    for i, case in enumerate(cases):
        query = case.message
        examples = upstream.retrieve_similar_examples(query, frame, Encoder(), 20)
        expected = [(text, label) for _, text, label in examples]
        actual = await rec._retrieve_intent_examples(query)
        check(set(expected) == set(actual), f"reference: different top 20 on row {i}")
        same_order += int(expected == actual)
        vector = rec._local_embedding(query)
        for (similarity, _, _), (text, _) in zip(examples, actual, strict=True):
            ours = _cosine(vector, rec._local_embedding(text))
            check(math.isclose(similarity, ours, abs_tol=1e-12), f"reference: ranking on row {i}")
        prompt = upstream.get_intent_renaming_prompt(examples)
        for label in {label for _, label in actual}:
            check(f"Intent: {label}\n" in prompt, f"reference: missing group {label}")
    print(f"Reference retrieval: {len(cases)} matching sets and scores, {same_order} same order.")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "docs/evidence")
    parser.add_argument("--check-splits", action="store_true", help="Require public data on disk.")
    parser.add_argument(
        "--check-reference",
        action="store_true",
        help="Compare retrieval to the optional submodule.",
    )
    args = parser.parse_args()
    if args.check_reference:
        await verify_reference()
    reference = {}
    for pool, names in (("builtin", DATASETS), ("support", ("fineec", "curekart"))):
        path = args.directory / f"intent_paired_{pool}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        check(set(report["datasets"]) == set(names), f"{pool}: missing or extra dataset")
        for name in names:
            dataset = report["datasets"][name]
            check(dataset["dataset"] == name, f"{name}: wrong dataset")
            check((dataset["support_size"] > 0) == (pool == "support"), f"{name}: wrong pool")
            signature = (
                report["runtime"],
                report["batch_size"],
                dataset["test_sha256"],
                dataset["gold"],
            )
            check(reference.setdefault(name, signature) == signature, f"{name}: conditions differ")
            verify_scores(dataset)
            demo = await verify_split(dataset, pool == "support") if args.check_splits else ""
            summary = "  ".join(f"{arm}={dataset['systems'][arm]['accuracy']:.2%}" for arm in ARMS)
            print(f"{pool}/{name} (n={dataset['samples']})  {summary}{demo}")


if __name__ == "__main__":
    asyncio.run(main())
