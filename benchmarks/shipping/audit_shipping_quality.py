"""Regrade one fixed synthetic shipping journey with the original history-only judge."""

import argparse
import asyncio
import hashlib
import json
import math
import re
import statistics
import tempfile
from pathlib import Path

from benchmarks.shipping.tau_shipping_benchmark import MeasuredClient, settings_for_trial
from benchmarks.shipping.verify_shipping import DATASET
from benchmarks.shipping.verify_tau_evidence import exact_mcnemar
from echomind.config import ROOT
from echomind.evaluation.evaluator import EndToEndEvaluator
from echomind.evaluation.judge import LLMJudge

ARCHIVE = ROOT / "docs/evidence/abstention/shipping_quality.json"
DIMENSIONS = ("relevance", "accuracy", "completeness", "helpfulness")
THRESHOLD = EndToEndEvaluator.PASS_THRESHOLD


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dataset():
    raw = json.loads(DATASET.read_bytes())
    return [
        (turn, q)
        for case in raw["dialog_cases"]
        for turn, q in enumerate(EndToEndEvaluator._dialog_turns(case))
    ]


def read_journey(path):
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    require([e["stage"] for e in events].count("complete") == 1, "Use one complete journey")
    result = events[-1]["result"]
    ev = result["evaluation"]
    require(result["mode"] == "live" and ev["judge"] == "llm", "Requires Live answers")
    require(result["evidence_policy"] == "verified", "Check evidence policy")
    expected = dataset()
    require([(r["turn"], r["question"]) for r in ev["dialog_results"]] == expected, "Wrong set")
    require([t["question"] for t in result["turns"]] == [q for _, q in expected], "Wrong chats")
    require(len(result["response_models"]) == 1, "One observed model required")
    require(
        all(isinstance(r["response"], str) and r["response"] for r in ev["dialog_results"]),
        "Missing answer",
    )
    return result


def score(row):
    s = row["scores"]
    require(set(s) == {*DIMENSIONS, "overall"}, "Missing rubric")
    for v in s.values():
        require(type(v) in (float, int) and 0 <= v <= 1, "Invalid score")
    require(math.isclose(statistics.mean(s[d] for d in DIMENSIONS), s["overall"]), "Bad mean")
    require(all(type(row[k]) is bool for k in ("judge_failed", "degraded", "passed")), "Bad status")
    passed = not (row["judge_failed"] or row["degraded"]) and s["overall"] >= THRESHOLD
    require(passed == row["passed"], "Inconsistent judgement")
    return passed


def compact(row):
    score(row)
    return {
        "answer_sha": sha(row["response"]),
        **{k: row[k] for k in ("scores", "judge_failed", "degraded", "passed")},
    }


def overview(result):
    ev = result["evaluation"]
    return {
        "requests": result["model_requests"],
        "completed": result["model_completed"],
        "usage": result["usage"],
        "chat_keyword_matches": result["chat_keyword_matches"],
        "chat_degraded": sum(t["degraded"] for t in result["turns"]),
        "correct_intents": ev["correct_intents"],
        "intents": ev["intents"],
        "checks_failed": len(result["failed_checks"]),
        "evaluation_failed": "evaluation" in result["failed_checks"],
        "isolated_receipts": sum(
            bool(r.get("isolated_ticket_status")) for r in ev["dialog_results"]
        ),
    }


async def regrade(before, after, model, client):
    require(before["response_models"] == after["response_models"] == [model], "Model mismatch")
    judge = LLMJudge(client, model)
    rows = []
    history = []
    for old, new in zip(
        before["evaluation"]["dialog_results"], after["evaluation"]["dialog_results"], strict=True
    ):
        if not new["turn"]:
            history.clear()
        q, answer = new["question"], new["response"]
        context = EndToEndEvaluator._history_context(history)
        s = await judge.judge(q, answer, context=context or None)
        blind = {
            "response": answer,
            "scores": {k: getattr(s, k) for k in (*DIMENSIONS, "overall")},
            "degraded": new["degraded"],
            "judge_failed": s.judge_failed,
            "passed": s.overall >= THRESHOLD and not s.judge_failed and not new["degraded"],
        }
        rows.append(
            {
                "question_sha": sha(q),
                "turn": new["turn"],
                "before": compact(old),
                "after_blind": compact(blind),
                "after_observed": compact(new),
            }
        )
        history.extend([{"role": "user", "content": q}, {"role": "assistant", "content": answer}])
    return {
        "model": model,
        "judge_sha": sha(LLMJudge.JUDGE_PROMPT),
        "threshold": THRESHOLD,
        "before": overview(before),
        "after": overview(after),
        "blind": {
            "requests": client.requests,
            "completed": client.completed,
            "usage": client.usage,
        },
        "rows": rows,
    }


def verify(report):
    require(
        report["judge_sha"] == sha(LLMJudge.JUDGE_PROMPT) and report["threshold"] == THRESHOLD,
        "Rubric drift",
    )
    rows = report["rows"]
    require(
        [(r["turn"], r["question_sha"]) for r in rows] == [(i, sha(q)) for i, q in dataset()],
        "Incomplete sample",
    )
    require(report["blind"]["requests"] == len(rows), "Missing blind calls")
    summary = {"turns": len(rows)}
    for condition in ("before", "after_blind", "after_observed"):
        series = [r[condition] for r in rows]
        require(all(re.fullmatch("[a-f0-9]{64}", s["answer_sha"]) for s in series), "Bad digest")
        summary[condition] = {
            "passed": sum(map(score, series)),
            "judge_failures": sum(s["judge_failed"] for s in series),
            "mean": round(statistics.mean(s["scores"]["overall"] for s in series), 4),
            "missed_turns": [i for i, s in enumerate(series, 1) if not s["passed"]],
        }
    for r in rows:
        for k in ("answer_sha", "degraded"):
            require(r["after_blind"][k] == r["after_observed"][k], "Not paired")
    for a, b in (("before", "after_blind"), ("after_blind", "after_observed")):
        wins = sum(r[b]["passed"] and not r[a]["passed"] for r in rows)
        losses = sum(r[a]["passed"] and not r[b]["passed"] for r in rows)
        summary[f"{a}_to_{b}"] = {"wins": wins, "losses": losses, "p": exact_mcnemar(wins, losses)}
    for k, label in (("before", "before"), ("after", "after_observed")):
        item = report[k]
        require(
            item["intents"] == len(json.loads(DATASET.read_bytes())["intent_cases"]),
            "Wrong intents",
        )
        require(0 <= item["correct_intents"] <= item["intents"], "Impossible intent count")
        require(0 <= item["chat_keyword_matches"] <= len(rows), "Wrong keyword count")
        require(0 < item["completed"] <= item["requests"], "Wrong provider counters")
        require(item["checks_failed"] >= int(item["evaluation_failed"]), "Missing failed check")
        needs_check = (
            summary[label]["passed"] != len(rows)
            or item["correct_intents"] / item["intents"] < THRESHOLD
        )
        require(not needs_check or item["evaluation_failed"], "Evaluation failure was suppressed")
    return summary


async def live(args):
    before, after = read_journey(args.before), read_journey(args.after)
    with tempfile.TemporaryDirectory() as tmp:
        settings = settings_for_trial(Path(tmp), True)
        client = MeasuredClient(api_key=settings.api_key, base_url=settings.base_url)
        try:
            report = await regrade(before, after, settings.model, client)
        finally:
            await client.close()
    verify(report)
    with args.archive.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="13 additional billable judge calls")
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.live:
        if not args.before or not args.after or args.archive.exists():
            parser.error("Provide --before, --after and an unused --archive path")
        report = asyncio.run(live(args))
    else:
        report = json.loads(args.archive.read_bytes())
    print(json.dumps(verify(report), indent=2))


if __name__ == "__main__":
    main()
