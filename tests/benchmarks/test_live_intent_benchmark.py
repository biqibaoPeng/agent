"""Offline tests for live benchmark plumbing. Scores here are synthetic."""

import asyncio
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from benchmarks.intent import live_intent_benchmark as bench
from benchmarks.intent import verify_live_intent as offline
from benchmarks.intent.verify_live_intent import (
    aggregate,
    common_cases,
    diagnostics,
    recheck_summary,
    verify,
    verify_recheck,
)
from echomind.config import Settings
from echomind.evaluation.models import IntentTestCase
from echomind.providers.openai_responses import OpenAIResponsesClient
from tests.responses_gateway import text_output


def config():
    return Settings(
        mode="live",
        provider="openai",
        api_key="synthetic-test-key",
        base_url="https://example.invalid/v1",
        model="fixture",
        admin_key="A" * 24,
        users={"fixture": "U" * 24},
        allowed_hosts=["test"],
    )


def provider(handler):
    s = config()
    return OpenAIResponsesClient(
        api_key=s.api_key, base_url=s.base_url, transport=httpx.MockTransport(handler)
    )


def reply(text):
    return httpx.Response(
        200,
        json={
            "model": "fixture",
            "status": "completed",
            "output": text_output(text),
            "usage": {"input_tokens": 20, "output_tokens": 5},
        },
    )


QUERY = '{"intent":"query","confidence":0.98,"reasoning":"private test reply"}'


@pytest.mark.parametrize("index", [0, 1])
async def test_memo_is_local_to_one_case_and_never_saves_prompts(index):
    sent = []

    def handle(request):
        sent.append(json.loads(request.content)["input"][0]["content"])
        return reply(QUERY)

    case = IntentTestCase(
        "Which shops are open?",
        "query",
        {"history": [{"role": "user", "content": "private test history"}]},
    )
    client = provider(handle)
    try:
        for i in range(2):
            row = await bench.evaluate_case(client, "fixture", case, index)
            ids = {a: r["calls"] for a, r in row["arms"].items()}
            assert ids["adaptive"] == ids["retrieval"] == ids["dynamic"] != ids["static"]
            assert len(row["calls"]) == 2
            assert "private test" not in json.dumps(row)
            assert case.message not in json.dumps(row)
            assert len(sent) == (i + 1) * 2
            assert all("private test history" in prompt for prompt in sent)
        priority = await bench.evaluate_case(
            client, "fixture", IntentTestCase("转人工", "escalation"), 0
        )
        assert not priority["calls"] and client.requests == 4
        assert all(
            r["prediction"] == "escalation" and r["model_label"] is None
            for r in priority["arms"].values()
        )
    finally:
        await client.close()


async def test_refinement_decision_and_semantic_failure_are_separate():
    def handle(request):
        prompt = json.loads(request.content)["input"][0]["content"]
        if "You name customer support intents" in prompt:
            return reply('{"query":"delivery_lookup"}')
        if "query_delivery_lookup" in prompt:
            return reply('{"intent":"query_delivery_lookup","confidence":0.95}')
        return reply("invalid")

    client = provider(handle)
    try:
        row = await bench.evaluate_case(
            client, "fixture", IntentTestCase("我的订单发票", "query"), 0
        )
        assert client.requests == client.completed == 4
        assert row["arms"]["adaptive"]["failed"]
        assert row["arms"]["static"]["model_label"] == "failed"
        dynamic = row["arms"]["dynamic"]
        assert dynamic["stats"]["refinement_successes"] == 1
        assert dynamic["model_label"] == "query" and not dynamic["failed"]
    finally:
        await client.close()


async def test_refinement_cancellation_is_counted_and_propagated():
    async def cancelled(**params):
        raise asyncio.CancelledError()

    calls = bench.PairedRequests(SimpleNamespace(messages=SimpleNamespace(create=cancelled)))
    with pytest.raises(asyncio.CancelledError):
        await calls.create(model="fixture")
    assert calls.ids == [0] and calls.calls[0][0] == "cancelled"


async def test_checkpoint_resume_full_scores_and_verification(tmp_path, monkeypatch):
    s = config()
    monkeypatch.setattr(bench.Settings, "from_env", lambda: s)
    path = tmp_path / "shipping.checkpoint.json"
    cases, data = bench.prepare("shipping", s, path, None)
    invoked = 0

    def handle(request):
        nonlocal invoked
        invoked += 1
        if invoked == 1:
            return httpx.Response(503)
        return reply(QUERY)

    client = provider(handle)
    try:
        with pytest.raises(ValueError, match="interrupted"):
            await bench.run_split(client, cases[:3], data, path, 2)
    finally:
        await client.close()
    assert len(json.loads(path.read_text(encoding="utf-8"))["rows"]) == 3
    with pytest.raises(ValueError, match="does not match"):
        bench.prepare("shipping", s.model_copy(update={"model": "different"}), path, None)
    with pytest.raises(ValueError, match="does not match"):
        bench.prepare("shipping", s, path, 1)
    monkeypatch.setattr(bench, "OpenAIResponsesClient", lambda **kwargs: provider(handle))
    args = SimpleNamespace(
        dataset=["shipping"], directory=tmp_path, limit=None, concurrency=2, recheck_failures=False
    )
    await bench.run(args)
    result = json.loads((tmp_path / "shipping.json").read_text(encoding="utf-8"))
    verify(result, check_splits=True)
    assert result["usage"]["requests"] == invoked == 16
    assert result["usage"]["completed"] == 15
    assert result["usage"]["input_tokens"] == 300
    assert result["systems"]["static"]["classification_failed_indices"] == [0]
    assert result["systems"]["adaptive"]["classification_failed_indices"] == [0]
    assert result["systems"]["retrieval"]["classification_failed_indices"] == []
    assert result["systems"]["adaptive"]["rule_only"] == 2
    assert aggregate([result, result])["samples"] == 20
    assert s.api_key not in path.read_text(encoding="utf8")
    await bench.run(args)
    assert invoked == 16
    args.recheck_failures = True
    await bench.run(args)
    await bench.run(args)
    assert invoked == 17
    retry = json.loads((tmp_path / "shipping.recheck.json").read_text(encoding="utf-8"))
    assert list(retry["rows"]) == ["0"]
    assert set(retry["rows"]["0"]["arms"]) == {"static", "adaptive"}
    assert retry["usage"]["completed"] == 1
    assert retry["source"] == bench.report_id(result)
    assert result == json.loads((tmp_path / "shipping.json").read_text(encoding="utf-8"))
    assert common_cases([result], "static", "adaptive")["samples"] == 9
    assert common_cases([result], "retrieval", "dynamic")["samples"] == 10
    summary = recheck_summary({"shipping": result}, tmp_path)
    assert summary["samples"] == 1 and summary["usage"]["requests"] == 1
    assert summary["systems"]["adaptive"]["completed_and_parsed"] == 1
    assert not summary["systems"]["dynamic"]
    with pytest.raises(ValueError, match="wrong recheck source"):
        verify_recheck(result, {**retry, "source": "different"})
    with pytest.raises(ValueError, match="wrong recheck cases"):
        verify_recheck(result, {**retry, "rows": {}})
    del retry["rows"]["0"]["arms"]["adaptive"]
    with pytest.raises(ValueError, match="wrong recheck strategies"):
        verify_recheck(result, retry)
    result["usage"]["requests"] += 1
    with pytest.raises(ValueError, match="physical calls"):
        verify(result)
    result["usage"]["requests"] -= 1
    result["systems"]["adaptive"]["correct"] += 1
    with pytest.raises(ValueError, match="inconsistent correct"):
        verify(result)


async def test_outage_stops_run_and_preserves_failed_batch(tmp_path):
    path = tmp_path / "error.json"
    cases, data = bench.prepare("shipping", config(), path, None)
    client = provider(lambda request: httpx.Response(503))
    try:
        with pytest.raises(RuntimeError, match="provider unavailable"):
            await bench.run_split(client, cases, data, path, 1)
        assert client.requests == 2
        assert len(data["rows"]) == 1
        bench.save(path, {**data, "blocked": True})
        _, restored = bench.prepare("shipping", config(), path, None)
        assert restored["rows"] == data["rows"]
        assert not restored.get("blocked")
        with pytest.raises(ValueError, match="interrupted"):
            bench.describe(restored)
    finally:
        await client.close()


async def test_stream_without_completion_has_deadline(monkeypatch):
    async def pending(**kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(bench, "REQUEST_TIMEOUT_S", 0.01)
    requests = bench.PairedRequests(SimpleNamespace(messages=SimpleNamespace(create=pending)))
    for _ in range(2):
        with pytest.raises(bench.ResponsesError):
            await requests.create(model="fixture")
    assert requests.ids == [0, 0]
    assert len(requests.calls) == 1 and requests.calls[0][0] == "deadline"


async def test_disabled_without_live_settings(monkeypatch):
    monkeypatch.setattr(bench.Settings, "from_env", lambda: Settings(mode="demo"))
    with pytest.raises(ValueError, match="live OpenAI"):
        await bench.run(SimpleNamespace())


@pytest.mark.parametrize(
    "arguments", [[], ["--live", "--limit", "0"], ["--live", "--concurrency", "9"]]
)
def test_cli_rejects_implicit_billing_or_invalid_limits(monkeypatch, tmp_path, arguments):
    monkeypatch.setattr(sys, "argv", ["benchmark", "--directory", str(tmp_path), *arguments])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


async def test_preflight_rejects_missing_split_before_network(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.Settings, "from_env", config)
    monkeypatch.setattr(bench, "OpenAIResponsesClient", lambda **_: pytest.fail("API called"))
    monkeypatch.setattr("benchmarks.intent.dynamic_label_benchmark.FINE", tmp_path)
    args = SimpleNamespace(
        dataset=["shipping", "fineec"],
        directory=tmp_path,
        limit=None,
        concurrency=1,
        recheck_failures=False,
    )
    with pytest.raises(FileNotFoundError):
        await bench.run(args)
    args.recheck_failures = True
    with pytest.raises(ValueError, match="completed first pass"):
        await bench.run(args)


async def test_full_cli_and_offline_public_and_pooled_replay(tmp_path, monkeypatch, capsys):
    def fixture(name, learn):
        assert not learn
        meta = {"full_test_size": 1, "support_size": 0}
        if name in ("curekart", "sofmattress", "fineec"):
            meta["revision"] = "fixture"
        return [IntentTestCase("How long does delivery take?", "query")], [], meta

    monkeypatch.setattr(bench.Settings, "from_env", config)
    monkeypatch.setattr(bench, "load_dataset", fixture)
    monkeypatch.setattr(offline, "load_dataset", fixture)
    monkeypatch.setattr(
        bench, "OpenAIResponsesClient", lambda **_: provider(lambda req: reply(QUERY))
    )
    monkeypatch.setattr(sys, "argv", ["benchmark", "--live", "--directory", str(tmp_path)])
    # The CLI runs its own asyncio.run(). Keep the pytest loop on this thread.
    await asyncio.to_thread(bench.main)
    monkeypatch.setattr(bench.Settings, "from_env", lambda: pytest.fail("Loaded live settings"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify",
            "--check-splits",
            "--rechecks",
            "--directory",
            str(tmp_path),
            "--details",
            "adaptive",
        ],
    )
    offline.main()
    output = capsys.readouterr().out
    assert "pooled n=5" in output and "public n=3" in output and "internal n=2" in output
    assert "common static -> adaptive n=5" in output
    path = tmp_path / "fineec.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    bench.save(path, {**report, "model": "other"})
    with pytest.raises(ValueError, match="inconsistent model"):
        offline.load_reports(tmp_path)
    bench.save(path, {**report, "test_sha256": "tampered"})
    with pytest.raises(ValueError, match="changed inputs"):
        offline.load_reports(tmp_path, check_splits=True)


def test_diagnostics_separate_fusion_from_failures_and_rules():
    report = {
        "gold": ["query", "billing", "query", "other", "query"],
        "systems": {
            "adaptive": {
                "model_labels": ["billing", "billing", None, "failed", "query"],
                "predictions": ["query", "account", "query", "other", "query"],
            }
        },
    }
    info = diagnostics([report])
    assert info["decisions"] == {
        "rule_only": 1,
        "rules_correct": 1,
        "failed": 1,
        "fallback_correct": 1,
        "parsed": 3,
        "raw_correct": 2,
        "fusion_corrected": 1,
        "fusion_regressed": 1,
    }
    assert info["by_class"]["query"] == {"total": 3, "correct": 3}
    assert info["confusions"] == [{"gold": "billing", "predicted": "account", "count": 1}]
