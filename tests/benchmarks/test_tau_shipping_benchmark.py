"""Regression, counterfactual and protocol tests for stateful /chat evaluation."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest
from pydantic import ValidationError

from benchmarks.shipping import tau_shipping_benchmark as bench
from benchmarks.shipping.tau_shipping_score import Suite, load_tasks, pass_curve, score, summarize
from echomind.providers.openai_responses import ResponsesError
from tests.responses_gateway import gateway, text_output

TASKS = {task.id: task for task in load_tasks(bench.DATASET)}


def test_pass_k_partial_success_is_neither_first_attempt_nor_any_success():
    assert pass_curve([2], 3) == pytest.approx({"1": 2 / 3, "2": 1 / 3, "3": 0.0})
    assert pass_curve([3, 0, 2], 3) == pytest.approx({"1": 5 / 9, "2": 4 / 9, "3": 1 / 3})
    assert pass_curve([0, 1, 2, 3, 4], 4) == pytest.approx(
        {"1": 0.5, "2": 1 / 3, "3": 1 / 4, "4": 1 / 5}
    )


@pytest.mark.parametrize(("counts", "n"), [([], 2), ([-1], 2), ([3], 2), ([0], 0)])
def test_invalid_sample_counts(counts, n):
    with pytest.raises(ValueError):
        pass_curve(counts, n)


def test_unequal_or_duplicate_trials_are_never_scored():
    one = {"id": "a", "trial": 1}
    with pytest.raises(ValueError):
        summarize([one], 2)
    with pytest.raises(ValueError):
        summarize([one, one], 2)


def test_invalid_dataset_fails_before_any_provider_call():
    task = TASKS["address_before_dispatch"].model_dump(exclude_unset=True)
    for cases in (
        [],
        [task, task],
        [dict(task, invented_goal=True)],
        [dict(task, steps=task["steps"][1:])],
    ):
        with pytest.raises(ValidationError):
            Suite.model_validate({"tasks": cases})
    for change in (
        {"outputs": [""]},
        {"outputs": ["ok|"]},
        {"tool": "unknown"},
        {"destination": "家庭住址"},
        {"ticket": "query"},
        {"message": ""},
    ):
        edited = deepcopy(task)
        edited["steps"][0].update(change)
        with pytest.raises(ValidationError):
            Suite.model_validate({"tasks": [edited]})


async def test_full_demo_real_chat_both_arms_and_true_denominators():
    results = await bench.run_benchmark(mode="compare", repetitions=1)
    baseline, optimized = results["baseline"], results["optimized"]
    assert baseline["tasks"] == optimized["tasks"] == len(TASKS)
    for name in (
        "delay_escalation",
        "ticket_lifecycle",
        "declined_handoff",
        "shipping_and_refund",
        "address_policy",
        "shipping_time",
    ):
        assert baseline["task_successes"][name] == optimized["task_successes"][name] == 1
    assert baseline["task_successes"]["tracking_lookup"] == 0
    assert baseline["task_successes"]["address_before_dispatch"] == 0
    assert baseline["tool_calls"] == 0 and baseline["tool_error_rate"] is None
    assert optimized["passed"] == len(TASKS)
    assert optimized["milestone_pass_rate"] == 1
    assert optimized["tool_outcomes"]["error"] == 2
    assert optimized["tool_error_rate"] == 2 / optimized["tool_calls"]
    assert optimized["extra_calls"] == optimized["unexpected_errors"] == 0
    assert optimized["model_usage"] == {}
    summary = json.dumps(results, ensure_ascii=False)
    assert "ORD-1001" not in summary and "城北自提点" not in summary
    assert "subject" not in summary and '"ticket_id"' not in summary


async def test_journal_restarts_exact_trials_only(tmp_path, monkeypatch):
    journal = tmp_path / "steps.jsonl"
    keys = dict(
        mode="optimized", repetitions=2, task_ids=["address_before_dispatch"], journal=journal
    )
    first = await bench.run_benchmark(**keys)
    assert first["runs"] == 2 and first["pass_curve"] == {"1": 1, "2": 1}
    assert "城北自提点" not in journal.read_text(encoding="utf-8")

    async def duplicate(*args, **kwargs):
        raise AssertionError("A saved trial must not be charged twice")

    monkeypatch.setattr(bench, "replay", duplicate)
    assert await bench.run_benchmark(**keys) == first
    with pytest.raises(ValueError, match="Incompatible"):
        await bench.run_benchmark(**(keys | {"repetitions": 1}))
    with pytest.raises(ValueError, match="Unknown task"):
        await bench.run_benchmark(task_ids=["absent"])
    with pytest.raises(ValueError):
        await bench.run_benchmark(repetitions=0)


async def observed(tmp_path, name):
    task = TASKS[name]
    with bench.isolated_chroma() as db:
        rows = await bench.replay(task, "optimized", bench.settings_for_trial(tmp_path, False), db)
    assert score(task, rows)["passed"]
    return task, rows


async def test_false_receipt_premature_or_unrelated_writes_never_pass(tmp_path):
    task, rows = await observed(tmp_path, "address_before_dispatch")
    # The final answer is convincing, but the DB never changed.
    fake = deepcopy(rows)
    fake[-1].state = deepcopy(fake[0].state)
    assert not score(task, fake)["goal"]
    # Right final state, wrong order of events.
    premature = deepcopy(rows)
    premature[0].state["order"]["address"] = task.steps[-1].destination
    result = score(task, premature)
    assert result["goal"] and not result["passed"] and "state" in result["turns"][0]["failed"]
    # Matching just the requested address is insufficient.
    leaked = deepcopy(rows)
    leaked[-1].state["order"]["owner"] = "other"
    assert not score(task, leaked)["final_state"]
    invented = deepcopy(rows)
    invented[-1].calls = []
    assert not score(task, invented)["passed"]
    wrong = deepcopy(rows)
    wrong[-1].calls[0].params["new_address"] = "错误自提点"
    assert not score(task, wrong)["passed"]
    duplicated = deepcopy(rows)
    duplicated[0].calls *= 2
    result = score(task, duplicated)
    assert not result["passed"] and result["turns"][0]["extra_calls"] == 1
    reordered = deepcopy(rows)
    reordered[-1].body["trace"].reverse()
    assert not score(task, reordered)["passed"]


async def test_read_noop_is_insufficient_and_miss_checks_supplied_id(tmp_path):
    task, rows = await observed(tmp_path, "unknown_order")
    rows[0].body["response"] = ""
    result = score(task, rows)
    assert result["final_state"] and not result["goal"]
    rows[0].body["response"] = "未找到可访问的订单。"
    rows[0].calls[0].params["order_id"] = task.initial.order_id
    assert not score(task, rows)["passed"]
    rows[0].calls[0] = replace(rows[0].calls[0], user="other")
    assert not score(task, rows)["passed"]


async def test_ticket_ids_ownership_conflict_and_full_audit_trail(tmp_path):
    task, rows = await observed(tmp_path, "ticket_lifecycle")
    assert [o.status for o in rows] == [200, 404, 200, 200, 409, 200, 200, 200]
    assert rows[3].state == rows[4].state
    assert rows[-1].state["tickets"][0]["events"] == [
        ["open", 1, "system"],
        ["in_progress", 2, "admin"],
        ["resolved", 3, "admin"],
    ]
    rows[0].ticket_exists = False
    assert not score(task, rows)["passed"]
    rows[0].ticket_exists = True
    rows[-1].state["tickets"][0]["events"][0][-1] = "unknown"
    assert not score(task, rows)["goal"]


async def test_live_protocol_plan_is_used_no_real_network(monkeypatch, tmp_path, local_embeddings):
    with gateway() as stub, bench.isolated_chroma() as db:
        reply = stub.reply

        def respond(body):
            if "只做物流意图和参数提取" in body.get("instructions", ""):
                return text_output('{"action":"lookup","order_id":"ORD-1001","destination":""}')
            return reply(body)

        stub.reply = respond
        monkeypatch.setenv("ECHOMIND_OPENAI_API_KEY", "synthetic-test-key")
        monkeypatch.setenv("ECHOMIND_OPENAI_MODEL", "test-responses")
        monkeypatch.setenv("ECHOMIND_OPENAI_BASE_URL", stub.url)
        settings = bench.settings_for_trial(tmp_path, True)
        client = bench.MeasuredClient(api_key=settings.api_key, base_url=settings.base_url)
        try:
            task = TASKS["tracking_lookup"]
            rows = await bench.replay(task, "optimized", settings, db, client)
            assert score(task, rows)["passed"]
            assert "shipping_plan" in rows[0].body["trace"]
            assert client.requests == client.completed == 2
            assert not any("搜索子查询" in str(data) for _, _, data in stub.calls)
            stub.fail = True
            with pytest.raises(ResponsesError):
                await client.create(
                    model="fake", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
                )
            assert client.failures["http_503"] == 1
        finally:
            await client.close()


def test_live_missing_configuration_cannot_fall_back(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "dotenv_values", lambda *args: {})
    monkeypatch.delenv("ECHOMIND_OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ECHOMIND_OPENAI_API_KEY"):
        bench.settings_for_trial(tmp_path, True)
    assert not bench.settings_for_trial(tmp_path, False).api_key
