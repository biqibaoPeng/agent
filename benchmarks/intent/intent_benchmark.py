"""Run the reproducible module-3 intent benchmarks.

FineEC-10 is an external English e-commerce benchmark. Its ten labels are
mapped to EchoMind's coarser support intents for an engineering regression.
The result is a project-side transfer score, not the official benchmark score.
"""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from echomind.intent.models import IntentCategory
from echomind.intent.recognizer import IntentRecognizer

FINEEC_LABELS = {
    "order_tracking": IntentCategory.QUERY,
    "delivery_delay": IntentCategory.COMPLAINT,
    "cancel_order": IntentCategory.REQUEST,
    "return_item": IntentCategory.BILLING,
    "payment_issue": IntentCategory.BILLING,
    "refund_query": IntentCategory.BILLING,
    "product_stock": IntentCategory.QUERY,
    "restock_request": IntentCategory.REQUEST,
    "account_access": IntentCategory.ACCOUNT,
    "security_alert": IntentCategory.ACCOUNT,
}


def macro_f1(
    expected: list[str], predicted: list[str], *, labels: list[str] | None = None
) -> float:
    if labels is None:
        labels = sorted(set(expected) | set(predicted))
    # The paired archives were created with sequential additions. CPython 3.12's
    # sum on floats can otherwise change the final bit of a frozen Macro-F1.
    total = 0.0
    for label in labels:
        tp = sum(a == b == label for a, b in zip(expected, predicted, strict=True))
        fp = sum(a != label and b == label for a, b in zip(expected, predicted, strict=True))
        fn = sum(a == label and b != label for a, b in zip(expected, predicted, strict=True))
        denominator = 2 * tp + fp + fn
        if denominator:
            total += 2 * tp / denominator
    return total / len(labels) if labels else 0.0


async def evaluate_fineec(path: Path) -> dict:
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()
    ]
    recognizer = IntentRecognizer("")
    predicted = [(await recognizer.recognize(row["text"])).intent.value for row in rows]
    expected = [FINEEC_LABELS[row["label"]].value for row in rows]
    correct = sum(a == b for a, b in zip(expected, predicted, strict=True))
    confusion = Counter(
        (row["label"], actual, gold)
        for row, actual, gold in zip(rows, predicted, expected, strict=True)
        if actual != gold
    )
    return {
        "dataset": "FineEC-10",
        "mapping": {key: value.value for key, value in FINEEC_LABELS.items()},
        "samples": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 4) if rows else 0.0,
        "macro_f1": round(macro_f1(expected, predicted), 4),
        "top_confusions": [
            {"source_label": k[0], "predicted": k[1], "expected": k[2], "count": count}
            for k, count in confusion.most_common(10)
        ],
    }


async def evaluate_shipping(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf8"))
    rows = data["intent_cases"]
    recognizer = IntentRecognizer("")
    predicted = [(await recognizer.recognize(row["message"])).intent.value for row in rows]
    expected = [row["expected_intent"] for row in rows]
    correct = sum(a == b for a, b in zip(expected, predicted, strict=True))
    return {
        "dataset": str(path).replace("\\", "/"),
        "samples": len(rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 4) if rows else 0.0,
        "macro_f1": round(macro_f1(expected, predicted), 4),
        "predicted": predicted,
    }


async def run(args) -> dict:
    result = {"module": "intent_recognizer", "version": 1}
    if args.fineec_test:
        result["fineec"] = await evaluate_fineec(args.fineec_test)
    if args.shipping:
        result["shipping"] = await evaluate_shipping(args.shipping)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fineec-test", type=Path)
    parser.add_argument("--shipping", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.fineec_test and not args.shipping:
        parser.error("至少指定 --fineec-test 或 --shipping")
    result = asyncio.run(run(args))
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
