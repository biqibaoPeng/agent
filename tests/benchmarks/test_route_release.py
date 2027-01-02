"""The offline release checks must reject mixing trials or hiding failures."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest

from benchmarks.routing import check_route_release as release
from benchmarks.routing import report_routing

ROOT = release.routing.ARCHIVE


def test_same_build_control_retry_keeps_the_failed_attempt():
    if not release.controls.DEFAULT.exists():
        pytest.skip("No control archive in development image")
    failed = json.loads((ROOT / "controls_attempt3.json").read_bytes())
    retry = json.loads(release.controls.DEFAULT.read_bytes())
    assert all(
        failed[k] == retry[k]
        for k in ("code", "driver", "model", "scenarios", "candidate", "timeout_s")
    )
    previous = release.controls.validate(failed)
    assert previous["failures"] == [["full", "dual"], ["full", "urgent"], ["adaptive", "dual"]]
    assert (previous["full"]["writes"], previous["adaptive"]["writes"]) == (2, 1)
    with pytest.raises(ValueError, match="control failure"):
        release.check_controls(failed)
    current = release.check_controls(retry)
    assert current["full"] == {"completed": 23, "requests": 23, "writes": 1}
    assert current["adaptive"] == {"completed": 22, "requests": 22, "writes": 1}


@pytest.mark.parametrize(
    "name,source,key,value,error",
    [
        ("urgent", "full", "sources", [], "checked evidence"),
        ("followup", "adaptive", "trace", ["intent", "knowledge_search"], "checked evidence"),
        ("invoice", "adaptive", "response_models", [], "response model"),
        (
            "first",
            "full",
            "trace",
            ["intent", "knowledge_search", "evidence_supported", "retrieval_direct"],
            "shortcut",
        ),
        ("dual", "full", "trace", ["intent", "knowledge_search", "create_ticket"], "control write"),
    ],
)
def test_control_replay_rejects_unaccounted_events(name, source, key, value, error):
    if not release.controls.DEFAULT.exists():
        pytest.skip("No control archive in development image")
    data = json.loads(release.controls.DEFAULT.read_bytes())
    data["results"][name][source][key] = value
    with pytest.raises(ValueError, match=error):
        release.check_controls(data)


def sample_journal(path):
    # Exercise projection without live credentials or any saved conversation.
    spec, keywords = release.expected_dialogs()
    source = json.loads(release.shipping.ARCHIVE.read_bytes())
    events, chats, judged = [], [], []
    for old, (n, q), keyword in zip(
        source["rows"], release.shipping.dataset(), keywords, strict=True
    ):
        handoff = "转人工" in q
        chat = {
            "response": keyword + " assistant-private",
            "question": q,
            "trace": ["intent", "create_ticket"] if handoff else ["intent", "knowledge_search"],
            "matched": True,
            "degraded": False,
            "model_requests": 0 if handoff else 3,
        }
        events.append({"stage": "chat", "data": chat})
        chats.append(chat)
        judged.append(
            {
                **old["after_observed"],
                "question": q,
                "turn": n,
                "response": "judge-private",
                "isolated_ticket_status": "open" if handoff else "",
            }
        )
    intents = [
        {
            "message": case["message"],
            "expected": case["expected_intent"],
            "predicted": case["expected_intent"],
            "provider_failed": False,
        }
        for case in spec
    ]
    result = {
        "mode": "live",
        "code": "a" * 64,
        "chat_timeout": 120,
        "response_models": [source["model"]],
        "model_requests": 90,
        "model_completed": 90,
        "usage": {"input_tokens": 500, "output_tokens": 155, "reported_requests": 90},
        "evidence_policy": "verified",
        "retrieval_routing": "auto",
        "failed_checks": [],
        "isolation_changes": {"business": {}},
        "chat_keyword_matches": len(chats),
        "turns": chats,
        "evaluation": {
            "judge": "llm",
            "intent_cases": intents,
            "intents": len(spec),
            "correct_intents": len(spec),
            "passed_turns": len(judged),
            "passed": len(judged) + 1,
            "dialog_results": judged,
        },
    }
    events.extend(
        {"stage": "ticket", "state": state, "trace": ["intent", "ticket_status"], "degraded": False}
        for state in ("open", "resolved")
    )
    events.append({"stage": "complete", "result": result})
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf8")
    return events


@pytest.mark.skipif(
    not release.shipping.ARCHIVE.exists(), reason="No reference data in application image"
)
def test_redaction_and_recomputed_shipping_scores(tmp_path):
    path = tmp_path / "test.jsonl"
    events = sample_journal(path)
    item = release.shipping_projection(path)
    assert "private" not in json.dumps(item, ensure_ascii=False)
    assert release.check_shipping(item)["ok"]
    for key, value in [("receipts", []), ("isolation", False)]:
        assert not release.check_shipping({**item, key: value})["ok"]
    with pytest.raises(ValueError, match="Unknown shipping"):
        release.check_shipping({**item, "raw": "private"})
    changed = deepcopy(item)
    changed["turns"][0]["judge"]["passed"] = False
    with pytest.raises(ValueError, match="judgement"):
        release.check_shipping(changed)
    changed = deepcopy(item)
    changed["turns"][0]["handoff"] = True
    assert not release.check_shipping(changed)["ok"]
    changed = deepcopy(item)
    changed["intents"][0][0] = "other"
    with pytest.raises(ValueError, match="Intent total"):
        release.check_shipping(changed)
    events[0]["data"] = {**events[0]["data"], "response": "inconsistent"}
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf8")
    with pytest.raises(ValueError, match="journal"):
        release.shipping_projection(path)


@pytest.mark.skipif(
    not (ROOT / "shipping.json").exists(), reason="No release evidence in development image"
)
def test_archive_reconciles_and_rejects_wrong_conditions_or_permissions(tmp_path):
    def check(folder=release.RELEASE, controls=release.controls.DEFAULT):
        return release.check_release(
            folder, controls, release.timeouts.ARCHIVE, ROOT / "shipping.json"
        )

    result = check()
    assert result["shipping"]["ok"]
    for suite, outcomes in result["outcomes"].items():
        rows = json.loads((release.RELEASE / (suite + ".json")).read_bytes())["rows"]
        assert sum(outcomes["latency_pairs"].values()) == len(rows)
        assert outcomes["latency_pairs"]["faster"] == sum(
            r["adaptive"]["latency_ms"] < r["full"]["latency_ms"] for r in rows
        )
        for arm in release.ARMS:
            stats = outcomes[arm]
            assert stats["total"] == len(rows)
            assert stats["passed"] == sum(release.routing.passed(r, arm) for r in rows)
            assert stats["max_ms"] == max(r[arm]["latency_ms"] for r in rows)
            assert stats["requests"] == sum(r[arm]["usage"]["requests"] for r in rows)
            assert stats["p50_ms"] <= stats["p95_ms"] <= stats["max_ms"]
    with pytest.raises(ValueError, match="45s auto"):
        check(ROOT)
    control = json.loads(release.controls.DEFAULT.read_bytes())
    altered = tmp_path / "controls.json"
    altered.write_text(json.dumps({**control, "code": "f" * 64}), encoding="utf8")
    with pytest.raises(ValueError, match="build"):
        check(controls=altered)
    control["results"]["handoff"]["adaptive"]["access"]["other"] = 200
    altered.write_text(json.dumps(control), encoding="utf8")
    with pytest.raises(ValueError, match="control failure"):
        check(controls=altered)
    assert (
        sha256(report_routing.render(release.RELEASE).encode()).hexdigest()
        == "b27605dc8401af4d394b143a0bbd2e5956ffe74baf13772e5cfec1d466ff4536"
    )
