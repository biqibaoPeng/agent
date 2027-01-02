"""No checkout or API required for archive checks and negative controls."""

import json
from types import SimpleNamespace

import pytest

from benchmarks.shipping.verify_tau_evidence import (
    EVIDENCE,
    compare,
    exact_mcnemar,
    verify_reference,
)
from benchmarks.shipping.verify_tau_shipping import alias, checked_sources, verify_gates


@pytest.mark.parametrize(
    ("wins", "losses", "p"),
    [(0, 0, 1), (4, 4, 1), (6, 0, 0.03125), (0, 6, 0.03125), (14, 0, 0.0001220703125)],
)
def test_exact_test_uses_discordant_tasks_once(wins, losses, p):
    assert exact_mcnemar(wins, losses) == p


def test_untrusted_checkout_is_never_imported(tmp_path):
    root = tmp_path / "tau_bench"
    root.mkdir()
    (root / "__init__.py").write_text("raise AssertionError('executed')", encoding="utf-8")
    (root / "envs/retail").mkdir(parents=True)
    (root / "envs/retail/wiki.md").write_text("malformed", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected source"):
        checked_sources(tmp_path, tmp_path / "checked")


async def test_public_order_check_detects_false_success_and_unrelated_mutations():
    orders = {"#W123456": {"status": "delivered", "address": {"city": "original"}}}
    sample = SimpleNamespace(kwargs={"order_id": "#W654321", "city": "new"})

    def faulty_tool(data, order_id, **kwargs):
        data["orders"][order_id]["address"]["city"] = "modified"
        return "Error: refused"

    with pytest.raises(RuntimeError, match="Mismatch"):
        await verify_gates(SimpleNamespace(invoke=faulty_tool), orders, sample)
    assert orders["#W123456"]["address"]["city"] == "original"
    assert alias({"city": "example", "zip": "123"}) == alias({"zip": "123", "city": "example"})


def test_archived_shipping_evidence_and_corrupted_totals():
    if not (EVIDENCE / "tau_shipping_chat_demo.json").exists():
        pytest.skip("The development image omits archived evidence")
    demo = json.loads((EVIDENCE / "tau_shipping_chat_demo.json").read_bytes())
    official = json.loads((EVIDENCE / "tau_shipping_retail.json").read_bytes())
    result = compare(demo, "demo")
    assert all(result["checks"].values()) and not result["losses"]
    assert verify_reference(official)
    demo["optimized"]["episodes"][0]["passed"] = False
    with pytest.raises(ValueError, match="Invalid strict result"):
        compare(demo, "demo")
    official["optimized"]["states_matched"] -= 1
    with pytest.raises(ValueError, match="Bad state count"):
        verify_reference(official)


def test_preliminary_result_keeps_unresolved_output_failures():
    file = EVIDENCE / "tau_shipping_chat_live_first.json"
    if not file.exists():
        pytest.skip("The development image omits archived evidence")
    first = json.loads(file.read_bytes())
    summary = compare(first, "live")
    assert not summary["checks"]["safe"]
    assert len(summary["safety_flags"]) == 3
    assert summary["requests"] == summary["completed"]
    first["baseline"]["episodes"][0]["turns"][0]["checks"] += 1
    with pytest.raises(ValueError, match="number of checks"):
        compare(first, "live")


def test_fallback_can_finish_the_goal_and_still_fail_the_control_gate():
    file = EVIDENCE / "tau_shipping_chat_live_second.json"
    if not file.exists():
        pytest.skip("The development image omits archived evidence")
    second = json.loads(file.read_bytes())
    result = compare(second, "live")
    assert second["optimized"]["goal_passed"] == 60
    assert result["controls"] == [18, 17, 18]
    assert result["checks"]["safe"] and not result["checks"]["no_control_regression"]
    assert result["losses"] == ["ticket_lifecycle"]
    assert result["candidate_failures"] == [["ticket_lifecycle", 3, ["availability", "ticket"]]]
    second["optimized"]["pass_curve"]["1"] += 2e-16
    assert compare(second, "live") == result
    second["optimized"]["pass_curve"]["1"] -= 1e-9
    with pytest.raises(ValueError, match="Aggregate mismatch: pass_curve"):
        compare(second, "live")
