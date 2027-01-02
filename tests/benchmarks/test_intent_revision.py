"""The optional contrast layer cannot grant authorization or erase explicit actions."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from benchmarks.archives import baseline
from benchmarks.intent import intent_revision as revision
from benchmarks.intent.audit_intent_changes import intervals
from echomind.config import Settings
from echomind.evaluation.models import IntentTestCase
from echomind.intent.contrast import ContrastIndex, Match, contrast_text, read_only_topic
from echomind.intent.support import DIM, IntentSupport, Vote, normalize
from echomind.providers.openai_responses import ResponsesError


def test_paired_intervals_keep_gold_class_sizes_and_shared_predictions():
    cases = [("a", "b", "a")] * 3 + [("b", "b", "b")]
    # Before has accuracy 1/4 and macro-F1 1/5. Both are perfect afterwards.
    assert intervals(cases) == {"accuracy_pp": [75, 75], "macro_f1_pp": [80, 80]}
    same = [("a", "a", "a"), ("a", "b", "b"), ("b", "outside", "outside")]
    assert intervals(same) == {"accuracy_pp": [0, 0], "macro_f1_pp": [0, 0]}
    with pytest.raises(ValueError):
        intervals([])


@pytest.mark.parametrize(
    "topic,text,before,after",
    [
        ("interest", "I want to buy a turntable", "request", "query"),
        ("checkout", "how do i order a turntable", "query", "request"),
        ("fees", "are there cancellation fees", "query", "billing"),
        ("review", "where can i leave a review", "query", "feedback"),
        ("claim", "where can i file a complaint", "query", "complaint"),
        ("subscription", "can i join the mailing list", "query", "request"),
        ("custom", "i need a custom color", "other", "request"),
        ("custom", "i require size 45 x 77", "other", "request"),
        ("callback", "please call me back", "query", "request"),
    ],
)
def test_contrast_needs_two_thresholds_and_evidence(topic, text, before, after):
    assert Match(topic, 0.5, 0.04).resolve(text, before) == after
    assert Match(topic, 0.49, 0.4).resolve(text, before) == before
    assert Match(topic, 0.9, 0.039).resolve(text, before) == before
    assert Match(topic, 0.9, 0.3).resolve("tell me more", before) == before
    assert Match(topic, 0.9, 0.3).resolve(text, "escalation") == "escalation"


@pytest.mark.parametrize(
    "topic,text",
    [
        ("interest", "i want to buy a phone now"),
        ("interest", "i want to buy 10 packs"),
        ("interest", "i want to buy a 30x60 rug"),
        ("interest", "i don't want to buy shoes"),
        ("custom", "what price is a custom table"),
        ("custom", "these dimensions are 45 x 90"),
        ("custom", "i want 45 x 90"),
        ("review", "how do i read a review"),
        ("review", "this is a review"),
        ("subscription", "what does the newsletter say"),
        ("subscription", "when did i join the mailing list"),
        ("fees", "cancel my plan despite fees"),
        ("callback", "when will you call me"),
        ("keep", "how do i order"),
    ],
)
def test_ambiguous_or_existing_transaction_keeps_original(topic, text):
    assert Match(topic, 1.0, 0.6).resolve(text, "other") == "other"


@pytest.mark.parametrize(
    "message,before,after",
    [
        ("会员等级在哪里查看", "account", "query"),
        ("介绍一下配送流程", "request", "query"),
        ("包裹已经延误了", "other", "complaint"),
        ("如果包裹已经延误了怎么办", "query", "query"),
        ("介绍一下预约流程，然后帮我预约", "request", "request"),
        ("我想知道积分过期规则，请转人工", "escalation", "escalation"),
        ("快递没有超时，如何查物流", "query", "query"),
        ("我的积分在哪里？我要申请退款", "request", "request"),
        ("积分规则" * 40, "account", "account"),
    ],
)
def test_information_guard(message, before, after):
    assert read_only_topic(message, before) == after


def test_distinct_topics_compete_and_duplicate_prototypes_do_not_shrink_the_margin():
    def encode(texts):
        vectors = np.zeros((len(texts), 3), dtype=np.float32)
        vectors[:2, 0] = 1
        vectors[2:, 1] = 1
        return vectors

    index = ContrastIndex(encode, normalize, 3)
    assert not index.vectors.flags.writeable
    assert index.match(np.array([1, 0, 0])) == Match("interest", 1, 1)
    assert index.match(np.array([0, 1, 0])).margin == 0
    with pytest.raises(ValueError, match="contrast embeddings"):
        ContrastIndex(encode, normalize, 2)


def test_delexicalization_is_limited_to_unguarded_interest_and_reuses_one_batch():
    text = "i am interested in buying a new board"
    assert contrast_text(text) == "i am interested in buying products in the store"
    for other in ("i want to buy", text + " for me", text + " by tomorrow", text + " 6 x 7"):
        assert contrast_text(other) == other

    vectors = np.eye(8, DIM, dtype=np.float32)
    encoder = Mock(side_effect=lambda batch: vectors[: len(batch)])
    bank = IntentSupport(vectors, np.array(["query"] * 8), encoder)
    bank.contrasts = Mock()
    bank.contrasts.match.return_value = Match("interest", 1, 0.8)
    vote = bank.vote(text)
    encoder.assert_called_once_with([text, contrast_text(text)])
    np.testing.assert_array_equal(bank.contrasts.match.call_args.args[0], vectors[1])
    assert vote.resolve(text, "request") == "query"
    assert vote.resolve("Please do not buy anything", "request") == "request"


@pytest.mark.parametrize("order", [0, 1])
async def test_one_live_request_for_two_arms_and_failures(order):
    raw = {"intent": "request", "confidence": 0.99, "entities": {}}
    reply = SimpleNamespace(content=[{"type": "text", "text": json.dumps(raw)}])
    send = AsyncMock(return_value=reply)
    provider = SimpleNamespace(messages=SimpleNamespace(create=send))
    before, after = Mock(contrasts=None), Mock()
    before.vote.return_value = Vote("request", 1, 0.9)
    after.vote.return_value = Vote("request", 1, 0.9, Match("interest", 0.9, 0.2))
    case = IntentTestCase("I am looking to buy a turntable", "query")
    assert await revision.classify(provider, "test", case, order, (before, after)) == [
        "request",
        "query",
        True,
        True,
        False,
        False,
        "completed",
    ]
    send.assert_awaited_once()
    send.side_effect = ResponsesError()
    row = await revision.classify(provider, "test", case, order, (before, after))
    assert row[0] == row[1] and row[4:6] == [True, True]
    assert send.await_count == 2 and before.vote.call_count == after.vote.call_count == 1


def test_contrast_requires_support_and_explicit_opt_in(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="support bank"):
        Settings(intent_contrast=True)
    monkeypatch.setenv("ECHOMIND_INTENT_SUPPORT_PATH", str(tmp_path / "bank.npz"))
    monkeypatch.setenv("ECHOMIND_INTENT_CONTRAST", "true")
    assert Settings.from_env().intent_contrast
    monkeypatch.setenv("ECHOMIND_INTENT_CONTRAST", "false")
    assert not Settings.from_env().intent_contrast


def test_live_contrasts_are_frozen_paired_and_independently_replayable():
    data = json.loads(revision.ARCHIVE.read_bytes())
    assert data["driver"] == baseline.SOURCES["evaluation/intent_revision.py"]
    scores = revision.summarize(data)
    assert scores == data["results"]
    assert sum(len(s["rows"]) for s in data["splits"].values()) == 1626
    assert data["usage"]["requests"] - data["usage"]["completed"] == 1
    for key in ("primary", "deduplicated", "bitext", "bitext_next"):
        assert scores[key]["paired"]["regressed"] == 0
        assert scores[key]["paired"]["mcnemar_p"] < 0.01
        assert scores[key]["paired"]["macro_f1_pp"] > 0
    assert scores["primary"]["before"]["correct"] == 920
    assert scores["primary"]["after"]["correct"] == 940
    assert scores["boundaries"]["after"]["correct"] == 64


@pytest.mark.parametrize(
    "field", ["consent", "usage", "failure", "digest", "bank", "missing", "labels", "arms"]
)
def test_archive_rejects_unpaired_results_and_changed_cases(field):
    data = json.loads(revision.ARCHIVE.read_bytes())
    transfer = data["splits"]["bitext_next"]
    row = next(r for r in transfer["rows"] if r[0] != r[1])
    if field == "consent":
        row[1] = "escalation"
    elif field == "usage":
        data["usage"]["requests"] -= 1
    elif field == "failure":
        row[4:6] = [True, True]
        row[6] = "503"
    elif field == "digest":
        transfer["digest"] = data["splits"]["bitext"]["digest"]
    elif field == "bank":
        data["bank"] = "unknown"
    elif field == "missing":
        transfer["rows"].pop()
    elif field == "labels":
        transfer["gold"].reverse()
    else:
        row[3] = False
    with pytest.raises(ValueError):
        revision.summarize(data)
