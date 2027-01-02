"""Aggregate per-class intent counts and classification metrics."""

import logging
import statistics
from typing import Any, Dict, List

from echomind.evaluation.models import IntentTestCase
from echomind.intent.recognizer import IntentRecognizer

logger = logging.getLogger(__name__)


class IntentEvaluator:
    """评测意图识别的准确率和 F1。"""

    def __init__(self, recognizer: IntentRecognizer):
        self._recognizer = recognizer

    async def evaluate(self, cases: List[IntentTestCase]) -> Dict[str, Any]:
        case_details: List[Dict[str, Any]] = []

        for case in cases:
            result = await self._recognizer.recognize(
                case.message, history=(case.context or {}).get("history")
            )
            predicted = result.intent.value
            case_details.append(
                {
                    "message": case.message,
                    "expected": case.expected_intent,
                    "predicted": predicted,
                    "confidence": result.confidence,
                    "provider_failed": result.provider_failed,
                }
            )

        return self.score(case_details)

    @staticmethod
    def score(case_details: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Score the whole sample once, even when HTTP evaluation ran in batches."""
        predictions = [row["predicted"] for row in case_details]
        ground_truth = [row["expected"] for row in case_details]
        correct = sum(p == g for p, g in zip(predictions, ground_truth, strict=True))
        accuracy = correct / len(predictions) if predictions else 0.0

        # 每类 F1
        labels = sorted(set(ground_truth + predictions))
        per_class: Dict[str, Dict[str, float]] = {}
        for label in labels:
            tp = sum(p == label and g == label for p, g in zip(predictions, ground_truth))
            fp = sum(p == label and g != label for p, g in zip(predictions, ground_truth))
            fn = sum(p != label and g == label for p, g in zip(predictions, ground_truth))
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            per_class[label] = {"precision": prec, "recall": rec, "f1": f1}

        macro_f1 = statistics.mean(v["f1"] for v in per_class.values()) if per_class else 0.0

        return {
            "accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "per_class": per_class,
            "total": len(case_details),
            "correct": correct,
            "cases": case_details,
        }
