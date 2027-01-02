"""Keep the original global release gate when Live scoring spans several requests."""

import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from benchmarks.shipping.verify_shipping import DATASET, ROOT, evaluate
from echomind.evaluation.evaluator import EndToEndEvaluator
from echomind.evaluation.intent import IntentEvaluator
from echomind.evaluation.models import QualityScores

SAMPLE = {
    "intent_cases": [
        {"message": str(i), "expected_intent": label}
        for i, label in enumerate(["query", "query", "query", "complaint"])
    ],
    "dialog_cases": [{"turns": ["问物流", "订单已发货"], "expected": ["甲", "乙"]}],
}


def client(seen, *, failed=False, corrupt=None):
    async def post(path, *, headers, json):
        assert path == "/eval/run"
        seen.append(json)
        rows = []
        if json["intent_cases"]:
            details = [
                {
                    "message": item["message"],
                    "expected": item["expected_intent"],
                    "predicted": "query",
                    "provider_failed": failed and item["message"] == "0",
                }
                for item in json["intent_cases"]
            ]
            if corrupt == "intent":
                details.pop()
            rows.append(
                {
                    "test_id": "intent_recognition",
                    "metadata": {"cases": details},
                    "passed": False,
                    "scores": {"macro_f1": 0},
                }
            )
        if json["dialog_cases"]:
            for message in json["dialog_cases"][0]["turns"]:
                rows.append(
                    {
                        "test_id": "dialog",
                        "passed": True,
                        "metadata": {"question": message, "judge_failed": False},
                        "scores": {},
                    }
                )
            if corrupt == "turn":
                rows.reverse()
        return httpx.Response(
            200, json={"judge": "llm", "results": rows}, request=httpx.Request("POST", path)
        )

    return SimpleNamespace(post=post)


@pytest.mark.parametrize("failed", [True, False])
async def test_shipping_batches_preserve_dialogue_and_global_scores(failed):
    seen = []
    results = await evaluate(client(seen, failed=failed), {}, SAMPLE, SimpleNamespace(mode="live"))
    assert [len(batch["intent_cases"]) for batch in seen] == [3, 1, 0]
    assert seen[-1]["dialog_cases"] == SAMPLE["dialog_cases"]
    assert results["correct_intents"] == 3 and results["intents"] == 4
    # query F1 = 6/7, missing complaint F1 = 0. Averaging batch scores is biased.
    assert results["macro_f1"] == 0.4286
    assert results["total"] == 3 and results["passed_turns"] == 2
    assert results["passed"] == (2 if failed else 3)


@pytest.mark.parametrize("corrupt", ["intent", "turn"])
async def test_shipping_batches_reject_incomplete_or_out_of_order_api_results(corrupt):
    with pytest.raises(RuntimeError, match="missing, duplicated or reordered"):
        await evaluate(client([], corrupt=corrupt), {}, SAMPLE, SimpleNamespace(mode="live"))


def test_empty_evaluation_keeps_its_old_contract():
    assert IntentEvaluator.score([]) == {
        "accuracy": 0,
        "macro_f1": 0,
        "total": 0,
        "correct": 0,
        "per_class": {},
        "cases": [],
    }


def test_live_shipping_preserves_gateway_failures_timeout_and_all_scored_turns():
    archive = json.loads((ROOT / "docs/evidence/shipping_v5.json").read_bytes())
    questions = json.loads(DATASET.read_bytes())
    assert (
        archive["dataset"]
        == hashlib.sha256(DATASET.read_text(encoding="utf8").encode()).hexdigest()
    )
    first, timeout, final = archive["attempts"]
    assert first["failed_checks"] == ["provider error"]
    assert first["model_requests"] - first["model_completed"] == 1
    assert timeout["error"] == "EchoMind HTTP 504" and not timeout["completed_batches"]
    assert "evaluation" not in timeout
    assert final["completed_batches"] == final["batch_count"] == 14
    assert not final["failed_checks"] and not final["isolation_changes"]["business"]
    assert final["model_requests"] == final["model_completed"] == 108
    assert sum(t["matched"] for t in final["chat"]) == 11
    assert (
        final["code"]
        == json.loads((ROOT / "docs/evidence/intent_contact_flow.json").read_bytes())["code"]
    )
    for attempt in archive["attempts"]:
        assert len(attempt["chat"]) == 13
        assert attempt["chat"][-1]["trace"] == ["intent", "create_ticket"]
        assert attempt["chat"][-1]["model_requests"] == 0
        assert [t["state"] for t in attempt["ticket_reads"]] == ["open", "resolved"]
        assert all(
            "ticket_status" in t["trace"] and not t["degraded"] for t in attempt["ticket_reads"]
        )
    for attempt in (first, final):
        evaluation = attempt["evaluation"]
        assert evaluation["judge"] == "llm"
        assert [row["expected"] for row in evaluation["intents"]] == [
            case["expected_intent"] for case in questions["intent_cases"]
        ]
        details = IntentEvaluator.score(evaluation["intents"])
        assert details["correct"] == evaluation["correct"] == 10
        assert details["macro_f1"] == evaluation["macro_f1"] == 1
        passed = int(EndToEndEvaluator.intent_passed(details))
        for row in evaluation["dialogs"]:
            raw = row["scores"].copy()
            overall = raw.pop("overall")
            assert QualityScores(**raw).overall == pytest.approx(overall)
            ok = (
                not row["judge_failed"]
                and not row["degraded"]
                and overall >= EndToEndEvaluator.PASS_THRESHOLD
            )
            assert row["passed"] == ok
            passed += int(ok)
        assert evaluation["dialogs"][-1]["isolated_ticket_status"] == "open"
        assert passed == evaluation["passed"] == evaluation["total"] == 14
