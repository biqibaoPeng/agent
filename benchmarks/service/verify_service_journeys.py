"""Verify two independent Live journeys from the same source snapshot, offline by default."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.service import check_support_journey as mixed
from benchmarks.shipping import audit_shipping_quality as shipping
from echomind.config import ROOT

ARCHIVE = ROOT / "docs/evidence"
SHIPPING = "round2_shipping.json"
MIXED = "round2_journey.json"


def intent_labels():
    items = json.loads(shipping.DATASET.read_bytes())["intent_cases"]
    return [(sha(t["message"]), t["expected_intent"]) for t in items]


def project(result):
    ev = result["evaluation"]
    require(
        not result["failed_checks"]
        and result["isolation_changes"] == {"business": {}, "routing": {}},
        "Incomplete or changing run",
    )
    require(result["retrieval_routing"] == "auto" and result["skills"] > 0, "Wrong workflow")
    expected = [
        w for c in json.loads(shipping.DATASET.read_bytes())["dialog_cases"] for w in c["expected"]
    ]
    rows = []
    for chat, observed, word in zip(result["turns"], ev["dialog_results"], expected, strict=True):
        require(chat["matched"] == (word in chat["response"]), "Keyword mismatch")
        rows.append(
            dict(
                question_sha=sha(chat["question"]),
                turn=observed["turn"],
                chat_sha=sha(chat["response"]),
                matched=chat["matched"],
                degraded=chat["degraded"],
                evaluation=shipping.compact(observed),
            )
        )
    require(sum(r["evaluation"]["passed"] for r in rows) == ev["passed_turns"], "Wrong grade")
    return dict(
        code=result["code"],
        model=result["response_models"][0],
        dataset_sha=sha(shipping.DATASET.read_text(encoding="utf8")),
        threshold=shipping.THRESHOLD,
        overview=shipping.overview(result),
        intents=[
            dict(
                message_sha=sha(x["message"]),
                expected=x["expected"],
                predicted=x["predicted"],
                failed=x["provider_failed"],
            )
            for x in ev["intent_cases"]
        ],
        rows=rows,
    )


def verify(data, journey):
    require(
        data["model"] == journey["model"] and data["code"] == journey["code"],
        "Different model or source",
    )
    require(
        data["dataset_sha"] == sha(shipping.DATASET.read_text(encoding="utf8"))
        and data["threshold"] == shipping.THRESHOLD,
        "Changed benchmark",
    )
    require(
        [(t["message_sha"], t["expected"]) for t in data["intents"]] == intent_labels(),
        "Wrong intent set",
    )
    require(
        [(r["turn"], r["question_sha"]) for r in data["rows"]]
        == [(i, sha(q)) for i, q in shipping.dataset()],
        "Wrong chat set",
    )
    require(
        set(data) == {"code", "model", "dataset_sha", "threshold", "overview", "intents", "rows"},
        "Unexpected fields",
    )
    for x in data["intents"]:
        require(
            set(x) == {"message_sha", "expected", "predicted", "failed"} and x["failed"] is False,
            "Bad intent",
        )
    for r in data["rows"]:
        require(
            set(r) == {"question_sha", "turn", "chat_sha", "matched", "degraded", "evaluation"}
            and set(r["evaluation"])
            == {"answer_sha", "scores", "judge_failed", "degraded", "passed"},
            "Unexpected output",
        )
        require(
            type(r["matched"]) is bool
            and r["degraded"] is False
            and all(
                re.fullmatch("[0-9a-f]{64}", v)
                for v in (r["chat_sha"], r["evaluation"]["answer_sha"])
            ),
            "Invalid chat",
        )
    info = data["overview"]
    passed = sum(shipping.score(r["evaluation"]) for r in data["rows"])
    hits = sum(r["matched"] for r in data["rows"])
    require(
        hits == info["chat_keyword_matches"]
        and info["chat_degraded"] == info["checks_failed"] == 0
        and not info["evaluation_failed"]
        and info["isolated_receipts"] == 1,
        "Wrong checks",
    )
    require(
        info["intents"]
        == info["correct_intents"]
        == sum(x["expected"] == x["predicted"] for x in data["intents"])
        == len(data["intents"]),
        "Wrong intent results",
    )
    require(
        info["requests"] == info["completed"] == info["usage"]["reported_requests"] > 0
        and info["usage"]["input_tokens"] > 0
        and info["usage"]["output_tokens"] > 0,
        "Incomplete requests",
    )
    summary = mixed.score(journey)
    require(passed == len(data["rows"]) and summary["passed"], "Journey failure")
    return dict(
        chat_keywords=hits,
        judged_turns=passed,
        intents=info["correct_intents"],
        requests=info["requests"],
        mixed=summary,
    )


def read(path):
    return json.loads(path.read_bytes())


def build(log, folder):
    data = project(shipping.read_journey(log))
    journey = read(folder / "journey.json")
    mixed.local(journey, read(folder / "local.json"))
    verify(data, journey)
    return data, journey


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--local", nargs=2, type=Path, metavar=("SHIPPING_LOG", "MIXED_DIR"))
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    if args.export and (not args.local or args.export.exists()):
        cli.error("Provide local recordings and a new output directory")
    pair = build(*args.local) if args.local else (read(ARCHIVE / SHIPPING), read(ARCHIVE / MIXED))
    if args.export:
        save(args.export / SHIPPING, pair[0])
        save(args.export / MIXED, pair[1])
    print(json.dumps(verify(*pair), ensure_ascii=False))
