"""Guard the optional vote, including credential-free execution of both Live arms."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from benchmarks.intent.audit_intent_consensus import variants
from benchmarks.intent.intent_consensus import classify
from echomind.config import Settings
from echomind.evaluation.models import IntentTestCase
from echomind.intent.models import IntentCategory
from echomind.intent.recognizer import IntentRecognizer
from echomind.intent.support import DIM, FORMAT, IntentSupport, Vote, eligible
from echomind.providers.openai_responses import ResponsesError
from scripts.build_intent_support import build, clean
from tests.session import session


def encoder(texts):
    vectors = np.zeros((len(texts), DIM), dtype=np.float32)
    vectors[:, 0] = 1
    return vectors


def client():
    raw = {"intent": "request", "confidence": 0.99, "entities": {"product": ["headphones"]}}
    result = SimpleNamespace(content=[{"type": "text", "text": json.dumps(raw)}])
    return SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=result)))


def test_clean_blocks_conflicts_and_normalized_overlap():
    assert clean(
        [("one", "query"), ("one...", "request"), ("two!", "query"), ("three", "billing")],
        ["ＴＷＯ"],
    ) == [("three", "billing")]
    with pytest.raises(ValueError):
        clean([("bad", "new_label")])


def test_load_checks_local_model_and_warms_before_serving(tmp_path, monkeypatch):
    path = tmp_path / "reviewed.npz"
    build([(str(i), "query") for i in range(8)], path, encoder)
    model = Mock(side_effect=encoder, DOWNLOAD_PATH=tmp_path, EXTRACTED_FOLDER_NAME="cache")
    monkeypatch.setattr("echomind.retrieval.encoders.compact_minilm.compact_minilm", lambda: model)
    with pytest.raises(ValueError, match="Prepare"):
        IntentSupport.load(path)
    model.assert_not_called()
    folder = tmp_path / "cache"
    folder.mkdir()
    for name in (
        "config.json",
        "model.onnx",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.txt",
    ):
        (folder / name).touch()
    bank = IntentSupport.load(path)
    model.assert_called_once_with(["check order status"])
    assert bank.vote("Order information") == Vote("query", 1.0, 1.0)
    model.side_effect = lambda texts: np.zeros((len(texts), DIM))
    with pytest.raises(ValueError, match="query embedding"):
        bank.vote("Order information")


def test_weak_or_mixed_votes_do_not_force_action_or_ignore_the_similarity():
    labels = np.array(["account"] + ["query"] * 7)
    bank = IntentSupport(encoder(labels), labels, encoder)
    assert variants("Studio headphones", "other", bank) == ("account", "query", "query")
    assert variants("Do not cancel", "other", bank) == ("other",) * 3
    bad = np.full((8, DIM), np.nan, dtype=np.float32)
    with pytest.raises(ValueError):
        IntentSupport(bad, labels, encoder)
    with pytest.raises(ValueError):
        IntentSupport(encoder(labels), np.array(["unauthorized"] * 8), encoder)
    with pytest.raises(ValueError):
        IntentSupport(encoder(labels)[:, :12], labels, encoder)


def test_bank_is_text_free_frozen_and_nearest_neighbor_is_not_enough(tmp_path):
    path = tmp_path / "index.npz"
    rows = [(f"private example {i}", "account" if not i else "query") for i in range(8)]
    build(rows, path, encoder)
    with np.load(path, allow_pickle=False) as data:
        assert set(data) == {"vectors", "labels", "digest", "format"}
        assert data["format"] == FORMAT
        bank = IntentSupport(data["vectors"], data["labels"], encoder)
    assert bank.vote("Hello") == Vote("query", 7 / 8, 1.0)
    with pytest.raises(ValueError):
        bank.labels[0] = "billing"
    with pytest.raises(FileExistsError):
        build(rows, path, encoder)
    with pytest.raises(ValueError, match="distinct"):
        build(rows[:3], path, encoder)
    with pytest.raises(ValueError, match="Invalid"):
        IntentSupport(encoder(["a"] * 8), np.array(["unsafe"] * 8), encoder)
    with pytest.raises(ValueError, match="Invalid"):
        IntentSupport(np.zeros((8, DIM), dtype=np.float32), np.array(["query"] * 8), encoder)
    other = tmp_path / "old.npz"
    np.savez(other, format="wrong")
    with pytest.raises(ValueError, match="Incompatible"):
        IntentSupport.load(other)


@pytest.mark.parametrize(
    "message,initial",
    [
        ("Let me speak to a supervisor", "other"),
        ("Please do not send the package", "other"),
        ("If available I would order one", "query"),
        ("Cancel everything", "request"),
        ("I need to place an order", "request"),
        ("Tea", "escalation"),
        ("Tea", "complaint"),
        ("Tea", "billing"),
        ("Tea", "account"),
        ("x" * 513, "query"),
        ("请问几天？", "query"),
        ("这个 VIP 会员怎么办理", "other"),
        ("¿Cómo iniciar sesión?", "other"),
        ("1250", "other"),
    ],
)
def test_no_unreviewed_overrides(message, initial):
    assert not eligible(message, initial)
    assert Vote("request", 1, 1).resolve(message, initial) == initial


def test_consent_threshold_and_direction_of_correction():
    assert Vote("query", 0.65, 0.55).resolve("Leather boots", "other") == "query"
    assert Vote("query", 0.84, 1).resolve("Leather boots", "request") == "request"
    assert Vote("query", 0.70, 1).resolve("I want to buy leather boots", "request") == "request"
    assert Vote("billing", 0.65, 0.55).resolve("Why was I charged?", "query") == "billing"
    assert Vote("complaint", 0.64, 0.8).resolve("Delivery was late", "query") == "query"
    assert Vote("query", 1, 0.54).resolve("Leather boots", "other") == "other"
    assert Vote("escalation", 1, 1).resolve("I am waiting", "query") == "query"
    assert Vote("request", 1, 1).resolve("Which item can I buy?", "query") == "query"
    assert Vote("request", 1, 1).resolve("Please customize it", "query") == "request"
    assert Vote("query", 1, 1).resolve("Site down", "technical") == "technical"
    assert Vote("account", 1, 1).resolve("Sign in issue", "technical") == "account"


async def test_support_preserves_observed_entities_history_and_learned_exact_match():
    model = client()
    bank = Mock()
    bank.vote.return_value = Vote("query", 0.95, 0.76)
    rec = IntentRecognizer("", client=model, intent_strategy="retrieval", support=bank)
    msg = "Studio headphones"
    answer = await rec.recognize(msg)
    assert answer.intent == IntentCategory.QUERY and answer.confidence <= 0.8
    assert answer.entities == {"product": ["headphones"]}
    assert await rec.recognize(msg) is answer
    preserved = await rec.recognize(msg, [{"role": "user", "content": "I want to order"}])
    assert preserved.intent == IntentCategory.REQUEST
    rec.learn(msg, IntentCategory.REQUEST)
    assert (await rec.recognize(msg)).intent == IntentCategory.REQUEST
    bank.vote.assert_called_once_with(msg)


async def test_local_failure_does_not_poison_cache_and_timeout_skips_vote():
    bank = Mock()
    bank.vote.side_effect = [ValueError("broken"), Vote("query", 0.95, 0.76)]
    rec = IntentRecognizer("", client=client(), intent_strategy="retrieval", support=bank)
    first = await rec.recognize("Studio headphones")
    assert first.intent == IntentCategory.REQUEST and rec.cache_stats["size"] == 0
    assert (await rec.recognize("Studio headphones")).intent == IntentCategory.QUERY
    reply = await rec.recognize("Speakers", model_until=asyncio.get_running_loop().time() - 1)
    assert reply.budget_expired and bank.vote.call_count == 2


@pytest.mark.parametrize("index", [0, 1])
async def test_pair_shares_model_request_including_failures(index):
    provider, bank = client(), Mock()
    bank.vote.return_value = Vote("query", 1, 1)
    case = IntentTestCase("Stereo headphones", "query")
    assert await classify(provider, "test", case, index, bank) == [
        "request",
        "query",
        True,
        True,
        False,
        False,
        "completed",
    ]
    provider.messages.create.assert_awaited_once()
    provider.messages.create.side_effect = ResponsesError()
    failed = await classify(provider, "test", case, index, bank)
    assert failed[0] == failed[1] and failed[4:6] == [True, True]
    assert bank.vote.call_count == 1


async def test_runtime_loads_one_optional_bank_for_chat_and_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("ECHOMIND_INTENT_SUPPORT_PATH", str(tmp_path / "support.npz"))
    settings = Settings.from_env().model_copy(update={"data_dir": tmp_path})
    bank = Mock()
    loader = Mock(return_value=bank)
    monkeypatch.setattr(IntentSupport, "load", loader)
    async with session(settings) as (_, runtime):
        assert runtime.chat.pipeline.orch.recognizer.support is bank
        assert runtime.evaluator()._intent_evaluator._recognizer.support is bank
        loader.assert_called_once_with(tmp_path / "support.npz", contrast=False)
    with pytest.raises(ValueError, match="retrieval"):
        Settings(intent_strategy="static", intent_support_path=tmp_path)
