import json

import pytest

from evaluation.intent_benchmark import FINEEC_LABELS, macro_f1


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
