import json

import pytest

from benchmarks.intent.intent_benchmark import (
    FINEEC_LABELS,
    evaluate_fineec,
    evaluate_shipping,
    macro_f1,
)


def test_fineec_mapping_is_explicit_and_coarser_than_source():
    assert len(FINEEC_LABELS) == 10
    assert FINEEC_LABELS["refund_query"].value == "billing"
    assert FINEEC_LABELS["delivery_delay"].value == "complaint"


@pytest.mark.parametrize(
    "expected,predicted,value",
    [
        (["a", "b"], ["a", "b"], 1.0),
        (["a", "b"], ["a", "a"], 1 / 3),
        (["a"], ["b"], 0.0),
    ],
)
def test_macro_f1(expected, predicted, value):
    assert macro_f1(expected, predicted) == pytest.approx(value)


def test_benchmark_output_is_json_serializable():
    assert json.dumps({key: value.value for key, value in FINEEC_LABELS.items()})


async def test_original_demo_scores_include_incorrect_predictions(tmp_path):
    path = tmp_path / "test.jsonl"
    rows = [
        {"text": "转人工", "label": "order_tracking"},
        {"text": "查询工单进度", "label": "order_tracking"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf8")
    result = await evaluate_fineec(path)
    assert result["samples"] == 2 and result["correct"] == 1
    assert result["top_confusions"] == [
        {
            "source_label": "order_tracking",
            "predicted": "escalation",
            "expected": "query",
            "count": 1,
        }
    ]
    cases = [{"message": row["text"], "expected_intent": "query"} for row in rows]
    path = tmp_path / "shipping.json"
    path.write_text(json.dumps({"intent_cases": cases}), encoding="utf8")
    shipping = await evaluate_shipping(path)
    assert shipping["predicted"] == ["escalation", "query"]
    assert shipping["accuracy"] == result["accuracy"] == 0.5
