"""Measure owner-scoped subject lookups on actual embedded Chroma, holding MiniLM fixed.

The original dense neighbors are read from the signed cache. This collection supports
metadata + literal .get only, so its two-dimensional placeholders never rank a result.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import chromadb

from benchmarks.archives import baseline
from benchmarks.memory.evaluate_memory import covered_positions, examples
from benchmarks.memory.memory_reference import official_mab, require, save, sha
from benchmarks.multihop import episode_links_benchmark as base
from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.memory.episode_links import MAX_MATCHES, linked_selection
from echomind.memory.episode_ranking import Episode
from echomind.memory.episode_subjects import SCHEMA, subject_filter, subject_key, subject_metadata

ARCHIVE = base.ARCHIVE.with_name("subject_links.json")


def original():
    return base.joined(json.loads(base.ARCHIVE.read_bytes()))


def index(collection, owner, episodes):
    for start in range(0, len(episodes), 1024):
        batch = episodes[start : start + 1024]
        collection.add(
            ids=[f"{owner}-{start+i}" for i in range(len(batch))],
            documents=[e.text for e in batch],
            metadatas=[
                {"user_id": owner, "position": start + i, **subject_metadata(owner, e.text)}
                for i, e in enumerate(batch)
            ],
            embeddings=[[1.0, 0.0]] * len(batch),
        )


class SubjectLookup:
    def __init__(self, collection, owner, episodes):
        self.collection, self.owner, self.episodes = collection, owner, episodes
        self.indexed = False
        self.where = None
        self.sizes, self.timings = [], []
        self.by_subject = defaultdict(list)

    def __call__(self, value):
        if not self.indexed:
            index(self.collection, self.owner, self.episodes)
            for i, e in enumerate(self.episodes):
                meta = subject_metadata(self.owner, e.text)
                self.by_subject[meta["link_subject"]].append(i)
            self.indexed = True
        begin = time.perf_counter_ns()
        where = self.where(value) if self.where else subject_filter(self.owner, value)
        found = self.collection.get(
            where=where,
            where_document={"$contains": value},
            limit=MAX_MATCHES + 1,
            include=["documents", "metadatas"],
        )
        self.timings.append((time.perf_counter_ns() - begin) // 1000)
        positions = []
        for text, m in zip(found["documents"], found["metadatas"], strict=True):
            require(
                m["user_id"] == self.owner and self.episodes[m["position"]].text == text,
                "Wrong owner or text",
            )
            if value in text:
                positions.append(m["position"])
        key = subject_key(self.owner, value)
        wanted = [i for i in self.by_subject[key] if value in self.episodes[i].text]
        self.sizes.append(len(found["ids"]))
        if len(found["ids"]) > MAX_MATCHES:
            return []
        require(sorted(positions) == wanted, "Subject lookup incomplete")
        return [self.episodes[i] for i in positions]


def evaluate(folder):
    metrics = official_mab()
    rows = []
    current = None
    with isolated_chroma() as db:
        collection = db.create_collection(name="linked_history")
        for ref, (suite, docs, q, ranks, neighbors) in zip(
            original(), examples(folder), strict=True
        ):
            require(
                ref["key"] == q["key"]
                and ref["question_sha256"] == sha(q["question"])
                and ref["temporal"] == ranks["temporal"],
                "Changed input",
            )
            if docs is not current:
                current = docs
                episodes = [Episode(text, order + 1, day) for text, day, order in docs]
                locations = {id(e): i for i, e in enumerate(episodes)}
                lookup = SubjectLookup(collection, f"history-{len(rows)}", episodes)
            initial = [episodes[i] for i in neighbors["pool"]]
            lookup.sizes, lookup.timings = [], []
            selected = linked_selection(q["question"], initial, lookup)
            choices = [locations[id(e)] for e in selected]
            hits = ref["hits"]
            if suite == "mab":
                hits = covered_positions(docs, q["targets"], choices, metrics)
            rows.append(
                dict(
                    key=q["key"],
                    indices=choices,
                    hits=hits,
                    lookups=lookup.sizes,
                    elapsed_us=lookup.timings,
                )
            )
            if len(rows) % 100 == 0:
                print(len(rows), "records", collection.count(), flush=True)
    data = dict(schema=SCHEMA, selector=base.source(), chromadb=chromadb.__version__, rows=rows)
    verify(data)
    return data


def joined(report):
    require(
        report["schema"] == SCHEMA
        and report["selector"] in (base.source(), baseline.SOURCES["memory/episode_links.py"]),
        "Unknown topic keys",
    )
    require(len(report["rows"]) == 1300, "Missing checks")
    rows = []
    for i, (record, ref) in enumerate(zip(report["rows"], original(), strict=True)):
        require(
            set(record) == {"key", "indices", "hits", "lookups", "elapsed_us"}
            and record["key"] == ref["key"],
            "Wrong record",
        )
        ids = record["indices"]
        require(
            1 <= len(ids) == len(set(ids)) <= base.LIMIT
            and all(type(j) is int and 0 <= j < ref["n"] for j in ids),
            "Invalid positions",
        )
        require(
            len(record["lookups"]) == len(record["elapsed_us"]) < base.LIMIT
            and all(type(n) is int and 0 <= n <= MAX_MATCHES + 1 for n in record["lookups"])
            and all(type(u) is int and u >= 0 for u in record["elapsed_us"]),
            "Invalid lookup budget",
        )
        require(record["lookups"] or ids == ref["temporal"], "Changed without lookup")
        hits = set(record["hits"])
        if i < 500:
            require(hits == set(ref["hits"]), "Changed targets")
        else:
            previous = set(ref["linked"] + ref["temporal"] + ref["semantic"] + ref["pool_only"])
            require(
                hits <= set(ids) and hits & previous == set(ids) & set(ref["hits"]),
                "Changed coverage",
            )
        # Reuse paired metrics with the earlier two selectors as the controls.
        rows.append(
            dict(
                ref,
                pool_only=ref["linked"],
                linked=ids,
                lookups=record["lookups"],
                hits=list(hits.union(ref["hits"])),
                literal_counts=ref["lookups"],
                micros=record["elapsed_us"],
            )
        )
    return rows


def score(rows):
    s = base.analyze(rows)
    timing = [v for r in rows for v in r["micros"]]
    return s | dict(
        literal_results=sum(sum(r["literal_counts"]) for r in rows),
        results=sum(sum(r["lookups"]) for r in rows),
        comparison=base.paired([dict(r, temporal=r["pool_only"]) for r in rows], base.coverage),
        median_ms=round(statistics.median(timing) / 1000, 3) if timing else None,
    )


def verify(report):
    rows = joined(report)
    result = {"lme": score([r for r in rows[:500] if r["status"] == "scored"])}
    mab = rows[500:]
    for kind in ("mh", "sh"):
        for length in base.LENGTHS:
            result[kind + "_" + length] = score(base.subset(mab, kind, length))
        for name, section in (
            ("transfer", mab[200:]),
            ("unique", base.distinct(mab)),
            ("all", mab),
        ):
            result[kind + "_" + name] = score([r for r in section if "_" + kind + "_" in r["type"]])
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", type=Path)
    cli.add_argument("--index", type=Path, default=base.INDEX)
    args = cli.parse_args()
    if args.build:
        report = evaluate(args.index)
        save(args.build, report)
    else:
        report = json.loads(ARCHIVE.read_bytes())
    print(json.dumps(verify(report), indent=2))
