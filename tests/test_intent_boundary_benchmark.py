"""The Live comparison is paired per case and can be audited without credentials."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.intent_recognizer import IntentRecognizer
from core.openai_responses import ResponsesError
from evaluation.evaluator import IntentTestCase
from evaluation.intent_boundary_benchmark import (
    EXTRA,
    classify,
    describe,
    reference_class,
    repeat_indices,
    split,
)


@pytest.mark.parametrize("index", [0, 1])
async def test_each_pair_shares_only_one_request(index):
    result = SimpleNamespace(
        content=[{"type": "text", "text": '{"intent":"query","confidence":0.95}'}]
    )
    provider = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=result)))
    case = IntentTestCase("What is the price of a wool sweater?", "query")
    row = await classify(provider, "paired", case, index, IntentRecognizer)
    assert row == ["query", "query", True, True, False, False, "completed"]
    assert provider.messages.create.await_count == 1
    assert case.message not in str(row)
    assert describe([row], ["query"])["paired"]["mcnemar_p"] == 1


async def test_provider_outage_kept_in_both_arms():
    provider = SimpleNamespace(
        messages=SimpleNamespace(create=AsyncMock(side_effect=ResponsesError()))
    )
    row = await classify(
        provider, "paired", IntentTestCase("ETA for shipping?", "query"), 1, IntentRecognizer
    )
    assert row[2:] == [True, True, True, True, "transport_or_protocol"]
    assert describe([row], ["query"])["after"]["failed"] == 1
    assert provider.messages.create.await_count == 1


def test_reject_altered_rows_and_unknown_reference(tmp_path):
    row = ["query", "billing", True, True, False, False, "completed"]
    assert describe([row], ["billing"])["paired"]["corrected"] == 1
    for broken in [row[:-1], row[:-1] + ["rule"], row[:-1] + ["deadline"], ["bad"] + row[1:]]:
        with pytest.raises(ValueError):
            describe([broken], ["billing"])
    untrusted = tmp_path / "intent_recognizer.py"
    untrusted.write_text(
        "raise AssertionError('this file must never be executed')", encoding="utf8"
    )
    with pytest.raises(ValueError, match="pinned"):
        reference_class(untrusted)


def test_count_repeat_text_only_for_the_same_context():
    items = split(EXTRA)
    assert len(items) == 64 and not repeat_indices(items)
    assert repeat_indices(
        [
            IntentTestCase("Foo", "query"),
            IntentTestCase(" foo ", "query"),
            IntentTestCase("FOO", "query", {"history": [{"role": "user", "content": "store"}]}),
        ]
    ) == [1]
