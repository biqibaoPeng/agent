"""Check paired accounting without requiring model weights or public downloads in CI."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

import benchmarks.intent.dynamic_label_benchmark as bench
from benchmarks.intent.intent_local_model import LocalModel
from benchmarks.intent.verify_intent_evidence import verify_scores, verify_split
from echomind.evaluation.models import IntentTestCase
from echomind.intent.models import IntentCategory


def test_project_set_is_balanced_and_has_history():
    rows, support, meta = bench.load_dataset("support_zh", True)
    assert not support
    assert meta["full_test_size"] == 100
    assert Counter(row.expected_intent for row in rows) == {c.value: 10 for c in IntentCategory}
    assert any(row.context for row in rows)
    assert len({row.message for row in rows}) == len(rows)


def test_out_of_set_predictions_are_errors_with_fixed_f1_labels():
    gold = ["billing", "query", "query", "account"]
    a = ["billing", "billing", "other", "account"]
    b = ["billing", "query", "query", "other"]
    delta = bench.paired(gold, a, b)
    assert (delta["corrected"], delta["regressed"], delta["both_correct"]) == (2, 1, 1)
    assert delta["accuracy_pp"] == 25
    assert bench.score(gold, b)["macro_f1"] == pytest.approx(2 / 3)
    assert bench.paired(gold, b, b)["mcnemar_p"] == 1
    with pytest.raises(ValueError):
        bench.paired(gold, a, b[:-1])
    with pytest.raises(ValueError):
        bench.score([], [])


def test_exclude_training_overlap_without_filtering_test():
    example = IntentTestCase("Order status", "query")
    different = IntentTestCase("Other", "other")
    test = [IntentTestCase("  order  STATUS  ", "billing")]
    assert bench.clean_support([example, different], test) == [different]
    assert len(test) == 1


def test_public_loaders_preserve_native_rows_and_fail_on_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "FINE", tmp_path)
    monkeypatch.setattr(bench, "HINT", tmp_path)
    for split in ("train", "test"):
        (tmp_path / split).mkdir()
        record = {"label": "order_tracking", "text": split}
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(record))
        (tmp_path / split / f"curekart_{split}.csv").write_text(
            f",sentence,label\n0,{split},order_status\n"
        )
    for name in ("fineec", "curekart"):
        rows, support, meta = bench.load_dataset(name, True)
        assert rows == [IntentTestCase("test", "query")]
        assert support == [IntentTestCase("train", "query")]
        assert meta["revision"] and not bench.load_dataset(name, False)[1]
    with pytest.raises(KeyError):
        bench.public_cases(tmp_path / "test.jsonl", {})


async def test_paired_runner_uses_shared_inputs_and_counts_model_errors(monkeypatch):
    client = LocalModel.__new__(LocalModel)
    client.info = {"model": "test"}
    client.calls = client.inputs = client.outputs = 0
    client.error = None
    client.pending = []
    client.messages = client
    prompts = []

    def generate(messages, limit):
        assert limit == 256
        client.calls += len(messages)
        outputs = []
        for batch in messages:
            prompt = batch[0]["content"]
            prompts.append(prompt)
            if "You name customer support intents" in prompt:
                outputs.append('{"query":"ask_status"}')
            elif "ask_status" in prompt:
                outputs.append('{"intent":"query_ask_status","confidence":0.95}')
            else:
                outputs.append('{"intent":"billing","confidence":0.95}')
        return outputs

    client.generate = generate
    cases = [IntentTestCase("请查看进度", "query"), IntentTestCase("转人工", "escalation")]
    monkeypatch.setattr(
        bench,
        "load_dataset",
        lambda *_: (
            cases,
            [
                IntentTestCase("请查看处理进度", "query"),
                IntentTestCase("请查看返款进度", "billing"),
            ],
            {},
        ),
    )
    result = await bench.compare(client, "fixture", batch_size=2)
    methods = result["systems"]
    assert [m["calls"] for m in methods.values()] == [1, 1, 2]
    assert methods["after"]["refinement"]["refinement_successes"] == 1
    assert result["changes"]["before_to_after"]["accuracy_pp"] == 50
    assert "请查看进度" not in prompts[2] and "请查看进度" in prompts[3]

    def broken(*args):
        raise RuntimeError("broken device")

    client.generate = broken
    with pytest.raises(RuntimeError, match="broken device"):
        await bench.compare(client, "fixture", batch_size=1)


async def test_fallback_predictions_are_not_dropped():
    class Client:
        info = {"model": "test"}
        calls = inputs = outputs = 0
        error = None

        async def create(self, **kwargs):
            self.calls += 1
            return SimpleNamespace(content=["not json"])

    client = Client()
    client.messages = client
    result = await bench.compare(client, "shipping", batch_size=3, limit=3)
    assert result["samples"] == 3
    assert result["systems"]["after"]["classification_failed_indices"] == [0, 1, 2]
    assert result["systems"]["after"]["refinement"]["refinement_successes"] == 0
    stats = result["systems"]["after"]["refinement"]
    assert stats["refinement_fallbacks"] == stats["refinement_attempts"] == 0
    assert stats["refinement_skipped"] == 3
    assert result["systems"]["after"]["calls"] == 3
    assert result["changes"]["before_to_after"]["accuracy_pp"] == 0
    with pytest.raises(ValueError, match="partial split"):
        verify_scores(result)
    complete = await bench.compare(client, "shipping", batch_size=3)
    verify_scores(complete)
    assert "demo=100.00%" in await verify_split(complete, False)
    complete["changes"]["before_to_after"]["accuracy_pp"] = 99
    with pytest.raises(ValueError, match="inconsistent before_to_after"):
        verify_scores(complete)
    complete["gold"].reverse()
    with pytest.raises(ValueError, match="gold changed"):
        await verify_split(complete, False)
