"""Post-hoc diagnosis of selection changes with a fixed semantic prefix. No model calls."""

import argparse
import json
import random
from collections import Counter
from datetime import date
from pathlib import Path

from benchmarks.memory import benchmark_memory as chat
from benchmarks.memory.memory_reference import require, save, sha
from echomind.memory.episode_ranking import POOL, Episode, select

PREFIXES = ("pilot", "semantic", "reader")
ARMS = (*PREFIXES, "temporal")
SHUFFLES = 128


def examples():
    return [case for case in chat.cases() if case["kind"] in ("current", "dated")]


def raw_text(item, timed):
    return (f"[窗口截至 {item['on']}] " if timed else "") + item["text"]


def render(documents, recall):
    if recall:
        return "\n".join(f"[{i}] {text}" for i, text in enumerate(documents))
    return "[相关历史]\n" + "\n".join("- " + text for text in documents)


def export(pilot, release, path):
    rows = []
    for n, case in enumerate(examples()):
        row = {"id": case["id"]}
        for name in ARMS:
            folder, arm = (pilot, "semantic") if name == "pilot" else (release, name)
            key, local = json.loads((folder / f"{n:02}-{arm}.json").read_bytes())
            require(key[1:] == [n, arm], "Wrong response")
            chat.project(case, local)
            lines = local["background"].splitlines()
            numbered = "memory_recall" in local["trace"]
            texts = (
                [line.removeprefix(f"[{i}] ") for i, line in enumerate(lines)]
                if numbered
                else [line.removeprefix("- ") for line in lines[1:]]
            )
            require(render(texts, numbered) == local["background"], "Unexpected format")
            docs = [raw_text(item, name == "temporal") for item in case["episodes"]]
            require(len(docs) == len(set(docs)), "Nonunique synthetic text")
            row[name] = [docs.index(text) for text in texts]
        rows.append(row)
    save(path, {"dataset": chat.DATA, "rows": rows})


def selected(case, order):
    docs = case["episodes"]
    pool = [
        Episode(doc["text"], date.fromisoformat(doc["on"]).toordinal(), doc["on"])
        for doc in (docs[i] for i in order)
    ]
    return [order[i] for i in select(case["question"], pool)]


def covered(case, ids):
    context = "\n".join(case["episodes"][i]["text"] for i in ids)
    return chat.grade(case, "", context)["covered"]


def verify(archive, pilot, release):
    """Verify each prefix against the original prompt digest, then replay its selection."""
    require(
        set(archive) == {"dataset", "rows"} and archive["dataset"] == chat.DATA,
        "Wrong memory order data",
    )
    result = Counter()
    prior = {row["id"]: row for row in pilot["rows"]}
    current = {row["id"]: row for row in release["rows"]}
    for n, (row, case) in enumerate(zip(archive["rows"], examples(), strict=True)):
        require(set(row) == {"id", *ARMS} and row["id"] == case["id"], "Unexpected order fields")
        count = len(case["episodes"])
        require(3 <= count <= POOL, "Cannot reconstruct full candidate set")
        for arm in ARMS:
            indexes = row[arm]
            require(
                1 <= len(indexes) == len(set(indexes)) <= 3
                and all(type(i) is int and 0 <= i < count for i in indexes),
                "Invalid positions",
            )
            item = prior[row["id"]]["semantic"] if arm == "pilot" else current[row["id"]][arm]
            texts = [raw_text(case["episodes"][i], arm == "temporal") for i in indexes]
            require(
                sha(render(texts, "memory_recall" in item["trace"])) == item["context_sha256"],
                "Changed memory context",
            )
            require(covered(case, indexes) == item["covered"], "Wrong coverage")
            if arm in PREFIXES:
                require(len(indexes) == 3, "Missing semantic neighbors")
                order = indexes + [i for i in range(count) if i not in indexes]
                result[arm + "_before"] += int(covered(case, indexes))
                result[arm + "_after"] += int(covered(case, selected(case, order)))
        result["pilot_vs_semantic"] += int(row["pilot"] != row["semantic"])
        result["reader_vs_semantic"] += int(row["reader"] != row["semantic"])
        rng = random.Random(20261228 + n)
        trials = [
            covered(case, selected(case, rng.sample(range(count), count))) for _ in range(SHUFFLES)
        ]
        result["always_covered"] += int(all(trials))
        result["shuffled_hits"] += sum(trials)
        result["shuffles"] += len(trials)
    return dict(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export(args.pilot, args.release, args.output)
