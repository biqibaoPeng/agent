"""Keep only workflow decisions and scoring evidence from isolated Live shipping runs."""

import argparse
import json
from pathlib import Path

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import save
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from benchmarks.shipping.verify_shipping import DATASET, ROOT
from echomind.evaluation.evaluator import EndToEndEvaluator
from echomind.evaluation.intent import IntentEvaluator
from echomind.evaluation.models import QualityScores

REPORT = ROOT / "docs/evidence/shipping_v6.json"
CHAT = ("intent", "matched", "degraded", "model_requests", "trace")
READ = ("state", "trace", "degraded")
CLASSIFICATION = ("expected", "predicted", "provider_failed")
DIALOG = ("intent", "judge_failed", "degraded", "isolated_ticket_status")


def pick(record, fields):
    return {k: record[k] for k in fields}


def compact(events):
    """Drop chat text, raw model data, questions, credentials and generated IDs."""
    end = events[-1]
    require(
        events[0]["stage"] == "starting" and end["stage"] in {"error", "complete"}, "Unfinished run"
    )
    batches = [e for e in events if e["stage"] == "evaluated"]
    plans = [e for e in events if e["stage"] == "evaluation"]
    require([e["batch"] for e in batches] == list(range(1, len(batches) + 1)), "Reordered batches")
    data = dict(
        started=events[0]["time"],
        finished=end["time"],
        stage=end["stage"],
        chat=[pick(e["data"], CHAT) for e in events if e["stage"] == "chat"],
        ticket_reads=[pick(e, READ) for e in events if e["stage"] == "ticket"],
        batch_count=plans[0]["batches"] if plans else 0,
        completed_batches=len(batches),
    )
    if end["stage"] == "error":
        reason = end["reason"]
        data["error"] = (
            reason
            if reason.startswith("EchoMind HTTP ") and reason[14:].isdecimal()
            else "interrupted"
        )
        return data
    metrics = end["result"]
    data.update(
        pick(
            metrics,
            (
                "code",
                "mode",
                "chat_timeout",
                "model_requests",
                "model_completed",
                "response_models",
                "usage",
                "isolation_changes",
                "evidence_policy",
                "retrieval_routing",
            ),
        )
    )
    # Only check names are exported. A detailed check may contain a user question.
    data["failed_checks"] = [
        k
        if k in {"evaluation", "provider error", "application changed during evaluation"}
        else "workflow"
        for k in metrics["failed_checks"]
    ]
    intents, dialogs = [], []
    for e in batches:
        for row in e["rows"]:
            if row["test_id"] == "intent_recognition":
                intents.extend(pick(c, CLASSIFICATION) for c in row["metadata"]["cases"])
            else:
                dialogs.append(pick(row, ("scores", "passed")) | pick(row["metadata"], DIALOG))
    summary = metrics["evaluation"]
    data["evaluation"] = dict(
        intents=intents,
        dialogs=dialogs,
        correct=summary["correct_intents"],
        **pick(summary, ("judge", "macro_f1", "passed", "total")),
    )
    return data


def validate(data, *, check_code=False):
    require(data["dataset"] == file_hash(DATASET), "Different shipping test cases")
    expected = json.loads(DATASET.read_bytes())
    labels = [c["expected_intent"] for c in expected["intent_cases"]]
    turns = sum(len(c.get("turns") or [c["question"]]) for c in expected["dialog_cases"])
    require(data["attempts"] and data["attempts"][-1]["stage"] == "complete", "No completed run")
    counts = []
    for obs in data["attempts"]:
        chat = obs["chat"]
        require(all(set(row) == set(CHAT) for row in chat), "Unexpected reply fields")
        require(
            all(set(row) == set(READ) for row in obs["ticket_reads"]), "Unexpected ticket fields"
        )
        if obs["stage"] == "error":
            require(obs.get("error") and "evaluation" not in obs, "Invalid interrupted run")
            continue
        if check_code:
            require(obs["code"] == experiment_digest(), "Different application")
        require(obs["mode"] == "live" and len(chat) == turns, "Wrong run")
        require(obs["completed_batches"] == obs["batch_count"] == 14, "Incomplete evaluation")
        require(0 < obs["model_completed"] <= obs["model_requests"], "Missing provider counters")
        evaluation = obs["evaluation"]
        require(
            evaluation["judge"] == "llm"
            and [i["expected"] for i in evaluation["intents"]] == labels,
            "Changed labels",
        )
        require(len(evaluation["dialogs"]) == turns, "Missing scores")
        intents = IntentEvaluator.score(evaluation["intents"])
        require(
            intents["correct"] == evaluation["correct"]
            and intents["macro_f1"] == evaluation["macro_f1"],
            "Incorrect intent result",
        )
        passed = 0
        for row in evaluation["dialogs"]:
            raw = row["scores"].copy()
            score = raw.pop("overall")
            require(abs(QualityScores(**raw).overall - score) < 1e-9, "Changed turn score")
            ok = (
                not row["judge_failed"]
                and not row["degraded"]
                and score >= EndToEndEvaluator.PASS_THRESHOLD
            )
            require(row["passed"] is ok, "Incorrect turn decision")
            passed += ok
        require(
            evaluation["total"] == turns + 1
            and evaluation["passed"] == passed + int(EndToEndEvaluator.intent_passed(intents)),
            "Incorrect release decision",
        )
        counts.append(
            dict(
                matched=sum(t["matched"] for t in chat),
                turns=turns,
                judged=passed,
                correct=intents["correct"],
                intents=len(labels),
                requests=obs["model_requests"],
                completed=obs["model_completed"],
                failed=obs["failed_checks"],
            )
        )
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument(
        "--pack", type=Path, nargs="+", help="Local JSONL logs in chronological order"
    )
    parser.add_argument("--check-code", action="store_true")
    args = parser.parse_args()
    if args.pack:
        require(not args.report.exists(), "Use a new output file")
        results = [
            compact([json.loads(line) for line in path.read_text(encoding="utf8").splitlines()])
            for path in args.pack
        ]
        data = dict(dataset=file_hash(DATASET), attempts=results)
        validate(data, check_code=args.check_code)
        save(args.report, data)
    print(validate(json.loads(args.report.read_bytes()), check_code=args.check_code))


if __name__ == "__main__":
    main()
