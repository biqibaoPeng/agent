"""Evaluate the service's selection logic on frozen, shared MiniLM neighbor lists."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.memory.index_memory import INDEX, check_cache
from benchmarks.memory.memory_reference import (
    DATA,
    REVISIONS,
    check_data,
    corpora,
    official_mab,
    require,
    save,
    sha,
)
from echomind.memory.episode_ranking import LIMIT, POOL, Episode, select

ARMS = ("semantic", "temporal")


def ranking_code():
    path = Path(__file__).resolve().parents[2] / "echomind/memory/episode_ranking.py"
    return sha(path.read_text(encoding="utf8"))


def rankings(docs, question, neighbors):
    pool = neighbors["pool"]
    episodes = [Episode(docs[i][0], docs[i][2] + 1, docs[i][1]) for i in pool]
    selected = select(question, episodes)
    require(len(selected) == len(set(selected)) <= LIMIT, "Repeated or excessive selection")
    return {"semantic": neighbors["base"], "temporal": [pool[i] for i in selected]}


def covered_positions(docs, targets, indexes, metrics):
    return [
        i
        for i in sorted(set(indexes))
        if any(metrics.substring_exact_match_score(docs[i][0], answer) for answer in targets)
    ]


def examples(folder, *, reader_only=False):
    paths = check_data()
    manifest = json.loads((folder / "manifest.json").read_bytes())
    require(
        manifest["pool"] == POOL and [r[-1] for r in DATA.values()] == manifest["data"],
        "Changed index",
    )
    for i, (suite, docs, questions) in enumerate(corpora(paths)):
        if reader_only and suite == "lme":
            continue
        item = json.loads((folder / f"{i:03}.json").read_bytes())
        check_cache(item, docs, questions)
        for q, nbr in zip(questions, item["rows"], strict=True):
            if reader_only and not (
                q["type"].endswith("_6k") and int(q["key"].split("-")[-1]) % 10 == 0
            ):
                continue
            results = rankings(docs, q["question"], nbr)
            yield suite, docs, q, results, nbr
        if reader_only:
            # The first conflict batch contains the fixed single- and multi-hop 6k samples.
            break


def evaluate(folder):
    metrics = official_mab()
    rows = []
    digest = hashlib.sha256()
    for suite, docs, q, choices, neighbors in examples(folder):
        digest.update(json.dumps(neighbors, sort_keys=True).encode())
        valid = q.get("status", "scored") == "scored"
        targets = q["targets"] if valid else []
        if suite == "mab":
            # A correct substring somewhere in the evidence is only an answer-coverage signal.
            targets = covered_positions(
                docs, targets, (*choices["semantic"], *choices["temporal"]), metrics
            )
        rows.append(
            {
                "key": q["key"],
                "type": q["type"],
                "status": q.get("status", "scored"),
                "n": len(docs),
                "hits": targets,
                **choices,
                "pool_prefix": neighbors["pool"][:LIMIT],
            }
        )
    require(len(rows) == 1300, "Missing public questions")
    return {
        "ranking": ranking_code(),
        "references": list(REVISIONS.values()),
        "encoder": json.loads((folder / "manifest.json").read_bytes()),
        "neighbors_sha256": digest.hexdigest(),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output")
    result = evaluate(args.folder)
    save(args.output, result)
    print("Matched", len(result["rows"]), "queries")


if __name__ == "__main__":
    main()
