"""Offline selection and paired metrics on the same 1,300 frozen histories as temporal recall."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.memory.evaluate_memory import INDEX, covered_positions, examples, ranking_code
from benchmarks.memory.memory_reference import official_mab, require, save, sha
from benchmarks.retrieval.retrieval_profiles import exact_mcnemar
from echomind.memory.episode_links import MAX_MATCHES, linked_selection
from echomind.memory.episode_ranking import LIMIT, Episode

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "docs/evidence/memory/release/public.json"
ARCHIVE = ROOT / "docs/evidence/memory/links.json"
LENGTHS = ("6k", "32k", "64k", "262k")
ARMS = ("temporal", "pool_only", "linked")


def source():
    return sha((ROOT / "echomind/memory/episode_links.py").read_text(encoding="utf8"))


def reselect(text, episodes, positions, *, pool_only=False):
    """Deliberately takes neither answers nor question type. Account = one public history."""
    pool = [episodes[i] for i in positions]
    searchable = pool if pool_only else episodes
    lookups = []

    def lookup(value):
        # Same ordered, literal, bounded match as the Chroma adapter, without model calls.
        results = list(islice((e for e in searchable if value in e.text), MAX_MATCHES + 1))
        lookups.append(len(results))
        return results

    result = linked_selection(text, pool, lookup)
    return result, lookups


def evaluate(folder):
    metrics = official_mab()
    previous = json.loads(REFERENCE.read_bytes())
    rows = []
    digest = hashlib.sha256()
    current = None
    for (suite, docs, q, ranks, neighbors), ref in zip(
        examples(folder), previous["rows"], strict=True
    ):
        digest.update(json.dumps(neighbors, sort_keys=True).encode())
        require(
            q["key"] == ref["key"] and ranks["temporal"] == ref["temporal"],
            "Temporal selection changed",
        )
        if docs is not current:
            current = docs
            episodes = [Episode(text, order + 1, day) for text, day, order in docs]
            index = {id(e): i for i, e in enumerate(episodes)}
        choices = {}
        for arm in ("pool_only", "linked"):
            selected, lookups = reselect(
                q["question"], episodes, neighbors["pool"], pool_only=arm == "pool_only"
            )
            choices[arm] = [index[id(e)] for e in selected]
        if suite == "mab":
            hits = covered_positions(
                docs,
                q["targets"],
                [*ranks["semantic"], *ranks["temporal"], *choices["pool_only"], *choices["linked"]],
                metrics,
            )
        else:
            hits = ref["hits"]
        rows.append(
            dict(
                key=q["key"],
                question_sha256=sha(q["question"]),
                hits=hits,
                lookups=lookups,
                **choices,
            )
        )
    report = dict(links=source(), temporal=ranking_code(), neighbors=digest.hexdigest(), rows=rows)
    verify(report)
    return report


def joined(report):
    previous = json.loads(REFERENCE.read_bytes())
    require(report["neighbors"] == previous["neighbors_sha256"], "Different neighbors")
    require(
        report["temporal"] == previous["ranking"]
        and report["links"] in (source(), baseline.SOURCES["memory/episode_links.py"]),
        "Selection version",
    )
    require(len(report["rows"]) == len(previous["rows"]) == 1300, "Missing public row")
    result = []
    for i, (row, ref) in enumerate(zip(report["rows"], previous["rows"], strict=True)):
        require(
            set(row) == {"key", "question_sha256", "hits", "lookups", "pool_only", "linked"}
            and ref["key"] == row["key"]
            and len(row["question_sha256"]) == 64,
            "Different row",
        )
        n = ref["n"]
        require(
            len(row["lookups"]) <= LIMIT - 1
            and all(type(v) is int and 0 <= v <= MAX_MATCHES + 1 for v in row["lookups"]),
            "Lookup budget",
        )
        for arm in ("pool_only", "linked", "hits"):
            ids = row[arm]
            require(
                len(ids) == len(set(ids)) and all(type(j) is int and 0 <= j < n for j in ids),
                "Invalid positions",
            )
            if arm != "hits":
                require(1 <= len(ids) <= LIMIT, "Invalid evidence size")
        if i < 500:
            require(ref["hits"] == row["hits"], "Session targets changed")
        else:
            old = set(ref["semantic"] + ref["temporal"])
            require(
                set(row["hits"]) & old == set(ref["hits"])
                and set(row["hits"]) <= old.union(row["pool_only"], row["linked"]),
                "Answer coverage inconsistent",
            )
        require(row["lookups"] or row["linked"] == ref["temporal"], "Changed without lookup")
        result.append({**ref, **row})
    return result


def coverage(r, arm, k=3):
    return bool(set(r["hits"]) & set(r[arm][:k]))


def paired(rows, metric):
    wins = losses = 0
    counts = {arm: 0 for arm in ARMS}
    for r in rows:
        hit = {arm: metric(r, arm) for arm in ARMS}
        wins += hit["linked"] and not hit["temporal"]
        losses += hit["temporal"] and not hit["linked"]
        for key in counts:
            counts[key] += hit[key]
    return dict(**counts, wins=wins, losses=losses, p=exact_mcnemar(wins, losses))


def analyze(rows):
    return dict(
        n=len(rows),
        first=paired(rows, lambda r, a: coverage(r, a, 1)),
        any3=paired(rows, coverage),
        changed=sum(r["temporal"] != r["linked"] for r in rows),
        lookups=sum(len(r["lookups"]) for r in rows),
        capped=sum(any(n > MAX_MATCHES for n in r["lookups"]) for r in rows),
    )


def subset(rows, kind, length):
    return [r for r in rows if r["type"] == f"factconsolidation_{kind}_{length}"]


def distinct(rows):
    # Corpus order fixes which update history wins if a prompt occurs more than once.
    seen = {r["question_sha256"] for r in rows[:200]}
    eligible = []
    for r in rows[200:]:
        if r["question_sha256"] not in seen:
            eligible.append(r)
            seen.add(r["question_sha256"])
    return eligible


def samples(rows):
    mab = rows[500:]
    dev = [r for r in mab[:200] if int(r["key"].rsplit("-", 1)[-1]) % 10 == 0]
    eligible = distinct(mab)
    transfer = []
    for length in LENGTHS[1:]:
        for kind, count in (("mh", 20), ("sh", 5)):
            ordered = sorted(subset(eligible, kind, length), key=lambda r: r["question_sha256"])
            require(len(ordered) >= count, "Too few distinct prompts")
            transfer.extend(ordered[:count])
    require(len(dev) == 20 and len(transfer) == 75, "Reader sample size")
    return transfer + dev


def verify(report):
    rows = joined(report)
    lme = [r for r in rows[:500] if r["status"] == "scored"]
    mab = rows[500:]
    result = {"lme": analyze(lme) | {"all3": paired(lme, lambda r, a: set(r["hits"]) <= set(r[a]))}}
    for kind in ("mh", "sh"):
        for length in LENGTHS:
            group = subset(mab, kind, length)
            require(len(group) == 100, "Batch size")
            result[kind + "_" + length] = analyze(group)
        for label, section in (("transfer", mab[200:]), ("unique", distinct(mab)), ("all", mab)):
            result[kind + "_" + label] = analyze(
                [r for r in section if "_" + kind + "_" in r["type"]]
            )
    multi = result["mh_transfer"]["any3"]
    single = result["sh_transfer"]
    result["passed"] = (
        multi["linked"] - multi["temporal"] >= 45
        and multi["p"] < 0.05
        and all(single[k]["linked"] >= single[k]["temporal"] - 6 for k in ("any3", "first"))
        and all(
            result["lme"][k]["linked"] >= result["lme"][k]["temporal"] for k in ("any3", "all3")
        )
    )
    samples(rows)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--build", type=Path, help="New output for re-evaluation using the pinned public data"
    )
    cli.add_argument("--index", type=Path, default=INDEX)
    args = cli.parse_args()
    if args.build:
        data = evaluate(args.index)
        save(args.build, data)
    else:
        data = json.loads(ARCHIVE.read_bytes())
    print(json.dumps(verify(data), indent=2))
