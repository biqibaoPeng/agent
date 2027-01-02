"""Recompute the public snapshot cost comparison and check every Live input ID."""

import argparse
import itertools
import json

from benchmarks.grounding.evaluate_sirerag import ARCHIVE, digest, outcomes, read
from benchmarks.grounding.verify_sirerag import SNAPSHOTS
from benchmarks.memory.memory_reference import require

DRIVER = "7efc3a2dfb6a09f9db53efb4a30fc515b65b4c1b7cc36cc7b519525d14e7def3"
CODE = "ca0ea9baeb519731b3dc60b5cc4869e57bc332b3e95ac7434a305053fcb0b618"
TRIAL = "afa9843b93050f7cc6fd8c004e612e234591782bc01a78c45f0292e6c971ae16"
METHODS = ("original", "checked", "snapshot")
ORDERS = tuple(itertools.permutations(METHODS))


def metrics(trial, test, answers):
    require(
        trial["code"] == CODE
        and trial["driver"] == DRIVER
        and trial["trial"] == digest(test) == SNAPSHOTS["test"]
        and trial["reader"] == digest(answers) == SNAPSHOTS["reader"],
        "Unrelated snapshot inputs",
    )
    sample = [r for r in test["rows"] if r["read"]]
    times = {k: [] for k in METHODS}
    rows = trial["rows"]
    require(len(rows) == len(sample) == 80, "Wrong snapshot sample")
    changed = {arm: [] for arm in METHODS}
    counts = {arm: {"all5": 0, "sentences": 0} for arm in METHODS}
    for i, (row, prior, answer) in enumerate(zip(rows, sample, answers["rows"], strict=True)):
        require(
            row["key"] == prior["key"] == answer["key"] and row["order"] == list(ORDERS[i % 6]),
            "Wrong trial order",
        )
        for arm in METHODS:
            frozen = "original" if arm == "original" else "linked"
            result = row[arm]
            same_order = result["positions"] == prior[frozen]
            same_text = result["input_sha256"] == answer[frozen]["input_sha256"]
            require(same_order == same_text, "Changed ranking or model input")
            if not same_order:
                changed[arm].append(row["key"])
            observed = outcomes({**prior, frozen: result["positions"]}, frozen)
            for k in counts[arm]:
                counts[arm][k] += int(observed[k])
            require(type(result["us"]) is int and result["us"] > 0, "Invalid timing")
            times[arm].append(result["us"])
    # The safety gate concerns the two modes of the relation adapter.
    # Also report every independent rebuild difference in the plain hybrid control.
    require(not changed["checked"] and not changed["snapshot"], "Changed ranking or model input")
    require(digest(trial) == TRIAL, "Unexpected snapshot report")
    summary = {
        method: {"p50_us": sorted(t)[39], "p95_us": sorted(t)[75]} for method, t in times.items()
    }
    gains = {k: 100 * (1 - v / summary["checked"][k]) for k, v in summary["snapshot"].items()}
    wins = sum(x < y for x, y in zip(times["snapshot"], times["checked"], strict=True))
    return dict(
        n=len(rows),
        timings=summary,
        gain_pct=gains,
        faster=wins,
        changed=changed,
        counts=counts,
        exact_rebuild=not any(changed.values()),
        passed=min(gains.values()) >= 30,
    )


def replay(trial):
    from benchmarks.grounding import sirerag_reference as ref
    from benchmarks.grounding.index_sirerag import chunks
    from benchmarks.grounding.reader_sirerag import prompt
    from benchmarks.memory.memory_reference import sha

    articles, _ = ref.corpus()
    positions = {a["title"]: i for i, a in enumerate(articles)}
    sources = {(positions[d["title"]], d["chunk"]): d for d in chunks(articles).values()}
    questions = {q["key"]: q["question"] for q in ref.questions() if q["read"]}
    for row in trial["rows"]:
        for method in METHODS:
            item = row[method]
            payload = prompt(questions[row["key"]], sources, item["positions"])
            require(sha(payload) == item["input_sha256"], "Input not reproduced from public text")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-rebuild", action="store_true", help="Also fail on plain hybrid control drift"
    )
    parser.add_argument(
        "--replay", action="store_true", help="Check every prompt against cached public articles"
    )
    args = parser.parse_args()
    trial, test, answers = (read(ARCHIVE / f"{k}.json") for k in ("snapshot", "test", "reader"))
    result = metrics(trial, test, answers)
    if args.replay:
        replay(trial)
    print(json.dumps(result))
    if args.strict_rebuild:
        require(result["exact_rebuild"], "Plain hybrid control did not reproduce every source")
    require(result["passed"], "Snapshot did not meet the speed target")


if __name__ == "__main__":
    main()
