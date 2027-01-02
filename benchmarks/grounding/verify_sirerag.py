"""Recalculate 2Wiki retrieval and paired reader results. No network calls."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from benchmarks.grounding import evaluate_sirerag as ranking
from benchmarks.grounding import reader_sirerag as reader
from benchmarks.grounding import sirerag_reference as ref
from benchmarks.grounding.evaluate_sirerag import ARCHIVE, digest, metrics, outcomes, read
from benchmarks.memory.memory_reference import require, sha
from benchmarks.shipping.verify_tau_evidence import exact_mcnemar

CODE = "06eb805872abb426fe40b98f623b0dca8b44e8dd3b086c6bddef5b3f7926c27e"
RANKING = "bf4e2eb06e6be9839dfa12f01d7bf05a8dce39ffa8f553a6f165cd6fc0ceeecd"
READER = "0b87591699a8a72fd36164a1427bb956ee48efdbdfc2c501be3288ff30b7165d"
PROBE = "0d81d120d42cac8c95394f39341fa78b1040fc48aef6bf111b2bc721cf9359ec"
TIMING = "8c0b7bb5c2a2026dd5b4ba0624b546d46c05bfa1243b9baa47ea812cb6a5ff38"
SNAPSHOTS = {
    "pools": "fab8eff9e6642a7b03a87aa64ed07dc38535512e9f44abaef3e44a37fd9a22b6",
    "dev": "ccb08f9b597d40ce5ba5376ada0087bffd71257bdc04feed091432ec3da8be86",
    "test": "d0167d56d57e1a1489a79fce91bf52eeadea999f144495f21757af6eb540ee3a",
    "reader": "4542a0d5f324ac2cba05ed4a2f3f54b504ad4c1e1a2cb0244dd36a0661bc0e44",
}


def check_row(row, chunks):
    def valid(t, c):
        return type(t) is int and 0 <= t < len(chunks) and type(c) is int and 0 <= c < chunks[t]

    require(
        set(row) == {"key", "kind", "read", "targets", "evidence", *ranking.ARMS},
        "Unexpected ranking fields",
    )
    for arm in ranking.ARMS:
        hits = row[arm]
        require(
            1 <= len(hits) <= 5
            and all(valid(t, c) for t, c in hits)
            and len(set(map(tuple, hits))) == len(hits),
            "Bad source position",
        )
    require(len({t for t, _ in row["distinct"]}) == len(row["distinct"]), "Repeated title")
    targets = set(row["targets"])
    require(
        len(targets) == len(row["targets"])
        and len(targets) == (4 if row["kind"] == "bridge_comparison" else 2),
        "Missing target",
    )
    require(targets == {t for t, _ in row["evidence"]}, "Wrong evidence owner")
    for t, spans in row["evidence"]:
        require(
            valid(t, 0) and all(valid(t, lo) and valid(t, hi) and lo <= hi for lo, hi in spans),
            "Wrong sentence span",
        )


def check_inputs(pool, dev, test):
    require(
        pool["code"] == ranking.BASE_CODE
        and pool["driver"] == ranking.BASE_DRIVER
        and pool["k"] == 5
        and pool["chunks"] == 8679
        and pool["reference"]["digest"] == ranking.REFERENCE,
        "Unknown base",
    )
    require(
        pool["corpus"] == ref.FILES["2wikimultihopqa_corpus.json"]
        and digest(pool) == SNAPSHOTS["pools"],
        "Altered candidate pool",
    )
    chunks = test["chunks"]
    require(
        len(chunks) == 6119
        and sum(chunks) == 8679
        and all(type(n) is int and n > 0 for n in chunks)
        and chunks == dev["chunks"],
        "Bad chunk layout",
    )
    combined = {}
    spans = Counter()
    for split, trial in (("dev", dev), ("test", test)):
        require(
            trial["revision"] == ref.REV
            and trial["files"] == ref.FILES
            and trial["driver"] == RANKING
            and trial["pool"] == SNAPSHOTS["pools"]
            and trial["code"] == CODE
            and trial["split"] == split,
            "Different ranking inputs",
        )
        keys = [r["key"] for r in trial["rows"]]
        require(keys == sorted(keys), "Wrong order")
        for row in trial["rows"]:
            key = row["key"]
            require(key not in combined, "Repeated question")
            combined[key] = (row["kind"], split, row["read"])
            check_row(row, chunks)
            for _, moves in row["evidence"]:
                spans[
                    "unknown"
                    if not moves
                    else "single"
                    if any(a == b for a, b in moves)
                    else "split"
                ] += 1
    require(spans == dict(single=2411, split=51, unknown=9), "Missing annotations")
    require(sorted(combined) == [q["key"] for q in pool["rows"]], "Different questions")
    seen = Counter()
    for key in sorted(combined):
        kind, split, use = combined[key]
        i = seen[kind]
        d = ref.DEV[kind]
        require(
            split == ("dev" if i < d else "test") and use is (d <= i < d + ref.READER[kind]),
            "Invalid reader selection",
        )
        seen[kind] += 1
    require(seen == ref.COUNTS, "Wrong question types")
    for split, trial in (("dev", dev), ("test", test)):
        require(digest(trial) == SNAPSHOTS[split], "Changed ranking trial")


def check_call(item, model):
    fields = {
        "answer_sha256",
        "completed",
        "observed",
        "usage",
        "ms",
        "input_sha256",
        "em",
        "f1",
        "abstain",
    }
    require(
        set(item) == fields
        and all(re.fullmatch("[a-f0-9]{64}", item[k]) for k in ("answer_sha256", "input_sha256")),
        "Unexpected reader fields",
    )
    cost = item["usage"]
    require(
        set(cost) == {"requests", "completed", "reported_requests", "input_tokens", "output_tokens"}
        and all(type(v) is int and v >= 0 for v in cost.values())
        and cost["requests"] == 1
        and cost["reported_requests"] <= cost["completed"] <= 1,
        "Invalid request count",
    )
    require(
        type(item["ms"]) is int
        and item["ms"] >= 0
        and all(type(item[k]) is bool for k in ("completed", "em", "abstain"))
        and type(item["f1"]) is float
        and 0 <= item["f1"] <= 1,
        "Bad score",
    )
    if item["completed"]:
        require(
            item["observed"] == [model]
            and cost["completed"] == 1
            and item["answer_sha256"] != sha(""),
            "Different model",
        )
    else:
        require(
            not item["em"]
            and item["f1"] == 0
            and not item["abstain"]
            and item["answer_sha256"] == sha(""),
            "Credit for failure",
        )


def reader_metrics(rows):
    require(bool(rows), "No reader rows")
    scores = {}
    for arm in reader.ARMS:
        data = [r[arm] for r in rows]
        timing = sorted(r["ms"] for r in data)
        scores[arm] = dict(
            n=len(data),
            **{k: sum(r[k] for r in data) for k in ("em", "completed", "abstain")},
            f1=math.fsum(r["f1"] for r in data) / len(data),
            p50_ms=timing[math.ceil(len(data) * 0.5) - 1],
            p95_ms=timing[math.ceil(len(data) * 0.95) - 1],
            usage={k: sum(r["usage"][k] for r in data) for k in data[0]["usage"]},
        )
    deltas = [int(r["linked"]["em"]) - int(r["original"]["em"]) for r in rows]
    wins, losses = deltas.count(1), deltas.count(-1)
    return dict(scores=scores, wins=wins, losses=losses, p=exact_mcnemar(wins, losses))


def check_answers(test, answers):
    meta = {
        "model": "gpt-6.1-sol",
        "source": ref.REV,
        "trial": SNAPSHOTS["test"],
        "code": CODE,
        "ranking": RANKING,
        "driver": READER,
        "timeout_s": 45,
    }
    require({k: v for k, v in answers.items() if k != "rows"} == meta, "Different reader run")
    expected = [r["key"] for r in test["rows"] if r["read"]]
    rows = answers["rows"]
    require([r["key"] for r in rows] == expected and len(rows) == 80, "Wrong reader sample")
    for i, row in enumerate(rows):
        require(
            set(row) == {"key", "first", *reader.ARMS} and row["first"] == reader.ARMS[i % 2],
            "Changed arm order",
        )
        for arm in reader.ARMS:
            check_call(row[arm], meta["model"])
    require(digest(answers) == SNAPSHOTS["reader"], "Changed reader records")
    report = reader_metrics(rows)
    a, b = (report["scores"][arm] for arm in reader.ARMS)
    report["passed"] = (
        min(a["completed"], b["completed"]) >= 78 and b["em"] >= a["em"] and b["f1"] >= a["f1"]
    )
    return report


def replay_rankings(dev, test):
    require(ranking.driver() == RANKING, "Check out the frozen ranking code")
    for trial in (dev, test):
        replay = ranking.evaluate(trial["split"], ARCHIVE / "pools.json")
        # Other modules may have changed since the trial. Compare every retrieval decision.
        require(
            {**replay, "timing": trial["timing"], "code": CODE} == trial, "Ranking replay changed"
        )


def replay_answers(folder, test, answers):
    from benchmarks.shipping.verify_shipping import settings_for_run

    require(reader.driver() == READER, "Check out the frozen reader code")
    url = settings_for_run(folder, True).base_url
    score = ref.official_score()
    meta = {k: v for k, v in answers.items() if k != "rows"}
    for i, ((q, contents), row) in enumerate(
        zip(reader.prompts(test), answers["rows"], strict=True)
    ):
        for arm in reader.ARMS:
            key = digest([url, meta, arm, q["key"], contents[arm]])
            local = reader.checkpoint(folder / f"{i:02}-{arm}.json", key)
            recalculated = reader.grade(score, q["answer"], local, contents[arm])
            require(recalculated == row[arm], "Official reader grading changed")


def summary(dev, test, answers):
    result = metrics(test["rows"])
    report = check_answers(test, answers)
    seen = {t for r in dev["rows"] for t in r["targets"]}
    result["disjoint_support"] = metrics([r for r in test["rows"] if seen.isdisjoint(r["targets"])])
    reader_items = {q["key"]: q for q in answers["rows"]}
    fixed = [r for r in test["rows"] if r["read"]]
    result["reader_subset"] = metrics(fixed)
    report["evidence_alignment"] = {}
    for arm in reader.ARMS:
        outcomes_by_status = Counter()
        for r in fixed:
            strict = outcomes(r, arm)["sentences"]
            correct = reader_items[r["key"]][arm]["em"]
            status = "complete" if strict else "missing"
            outcomes_by_status[status + ("_right" if correct else "_wrong")] += 1
        report["evidence_alignment"][arm] = dict(outcomes_by_status)
    for kind in ref.COUNTS:
        subset = [r for r in test["rows"] if r["kind"] == kind]
        keys = {r["key"] for r in subset}
        selected = [r for r in answers["rows"] if r["key"] in keys]
        result[kind] = {"retrieval": metrics(subset), "reader": reader_metrics(selected)}
    return dict(
        dev=metrics(dev["rows"]),
        test=result,
        reader=report,
        passed=result["passed"] and report["passed"],
    )


def check_timings(test, timing):
    """Audit the second index build separately from the locked six-way comparison."""
    require(
        timing["code"] == CODE
        and timing["trial"] == SNAPSHOTS["test"]
        and timing["driver"] == PROBE,
        "Wrong latency inputs",
    )
    sample = [r for r in test["rows"] if r["read"]]
    measured = timing["rows"]
    require(
        [r["key"] for r in sample] == [r["key"] for r in measured] and len(measured) == 80,
        "Wrong latency sample",
    )
    summary = {}
    for arm in reader.ARMS:
        times = []
        same = 0
        scores = Counter()
        for i, (frozen, timed) in enumerate(zip(sample, measured, strict=True)):
            item = timed[arm]
            require(
                timed["first"] == reader.ARMS[i % 2] and type(item["us"]) is int and item["us"] > 0,
                "Bad latency record",
            )
            times.append(item["us"])
            same += frozen[arm] == item["positions"]
            current = {**frozen, arm: item["positions"]}
            check_row(current, test["chunks"])
            result = outcomes(current, arm)
            scores.update({k: int(result[k]) for k in ("hit1", "all5", "sentences")})
        times.sort()
        summary[arm] = dict(
            n=len(times), same_ranking=same, p50_us=times[39], p95_us=times[75], **scores
        )
    require(digest(timing) == TIMING, "Changed timing records")
    return summary


def example(key, test, answers, *, titles=False):
    rows = [r for r in test["rows"] if r["key"] == key]
    require(len(rows) == 1, "Unknown test key")
    row = rows[0]
    qa = next((a for a in answers["rows"] if a["key"] == key), None)
    case = dict(
        key=key,
        kind=row["kind"],
        targets=row["targets"],
        evidence=row["evidence"],
        arms={
            arm: dict(
                positions=row[arm],
                **outcomes(row, arm),
                em=qa[arm]["em"] if qa else None,
                f1=qa[arm]["f1"] if qa else None,
            )
            for arm in reader.ARMS
        },
    )
    if titles:
        articles, _ = ref.corpus()
        case["question"] = next(q["question"] for q in ref.questions() if q["key"] == key)
        case["support"] = [articles[t]["title"] for t in row["targets"]]
        for arm in reader.ARMS:
            case["arms"][arm]["titles"] = [articles[t]["title"] for t, c in row[arm]]
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true")
    parser.add_argument(
        "--replay", action="store_true", help="Rebuild the relation index with cached public files"
    )
    parser.add_argument(
        "--local", type=Path, help="Regrade all local replies using the original scoring functions"
    )
    parser.add_argument("--case", help="20-character test key")
    parser.add_argument(
        "--titles",
        action="store_true",
        help="Use the cached public corpus to show question and titles",
    )
    args = parser.parse_args()
    if args.titles and not args.case:
        parser.error("--titles requires --case")
    pool, dev, test, answers = (read(ARCHIVE / f"{name}.json") for name in SNAPSHOTS)
    check_inputs(pool, dev, test)
    result = summary(dev, test, answers)
    result["timing"] = check_timings(test, read(ARCHIVE / "timing.json"))
    if args.replay:
        replay_rankings(dev, test)
    if args.local:
        replay_answers(args.local, test, answers)
    if args.case:
        print(
            json.dumps(
                example(args.case, test, answers, titles=args.titles), indent=2, ensure_ascii=False
            )
        )
    elif args.details:
        print(json.dumps(result, indent=2))
    else:
        print("retrieval", json.dumps(metrics(test["rows"])))
        print("reader", json.dumps(result["reader"]))
        print("rebuilt", json.dumps(result["timing"]))
    require(result["passed"], "Retrieval or reader gate failed")


if __name__ == "__main__":
    main()
