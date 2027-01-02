"""The Live comparison is paired per case and can be audited without credentials."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmarks.intent.intent_boundary_benchmark import (
    EXTRA,
    classify,
    describe,
    reference_class,
    repeat_indices,
    split,
)
from echomind.evaluation.models import IntentTestCase
from echomind.intent.recognizer import IntentRecognizer
from echomind.providers.openai_responses import ResponsesError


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


def test_live_archive_replays_with_the_original_gate_and_all_errors(tmp_path):
    import json

    from benchmarks.intent.intent_boundary_benchmark import ARCHIVE, read_report

    data = read_report(ARCHIVE)
    assert data["code"] == "05d8e05e203690e63e19d0b8f75a592bad58558a957089c30028c916120ee82d"
    assert data["driver"] == "b5f3aa008046808dfbe62e775c2233ff8e2d63b7cd85c537c54a0dd4a685b7d2"
    assert data["models"] == [data["model"]]
    assert data["usage"]["requests"] == 1060 and data["usage"]["completed"] == 1059
    primary = data["results"]["primary"]
    assert primary["size"] == 1022 and data["results"]["deduplicated"]["size"] == 1017
    assert primary["paired"]["accuracy_pp"] >= 2 and primary["paired"]["mcnemar_p"] < 0.05
    assert primary["before"]["failed"] == primary["after"]["failed"] == 1
    assert all(data["results"][k]["paired"]["accuracy_pp"] >= 0 for k in ["support_zh", "shipping"])
    row = data["splits"]["shipping"]["rows"][0]
    row[1] = "other" if row[1] != "other" else "query"
    path = tmp_path / "altered.json"
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="differ"):
        read_report(path)
