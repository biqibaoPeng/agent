"""Score an opt-in relation index on frozen public EchoMind hybrid candidates."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from benchmarks.grounding import index_sirerag as base
from benchmarks.grounding import related_sources
from benchmarks.grounding import sirerag_reference as ref
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest
from benchmarks.shipping.verify_tau_evidence import exact_mcnemar
from echomind.config import ROOT

ARCHIVE = ROOT / "docs/evidence/relations"
ARMS = ("original", "distinct", "titles", "groups", "literal", "linked")
BASE_CODE = "c447630727b9b07729d01cd113192f26bede2272ed511dbfe3c01cc87a993709"
BASE_DRIVER = "0840f86549e9115e7a4d360ca5925266c6025fb03cedc6bb133f3c00ddd63a87"
REFERENCE = "01749d6bc4c2489267386db21ca4d800331b374550d4ab48267ccb34c312a2eb"


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def driver():
    return digest(
        [
            sha(Path(f).read_text(encoding="utf8"))
            for f in [ref.__file__, base.__file__, related_sources.__file__, __file__]
        ]
    )


def compact(report, documents, cases):
    require(
        report["k"] == base.LIMIT and report["corpus"] == ref.FILES["2wikimultihopqa_corpus.json"],
        "Wrong ranking input",
    )
    keys = sorted(documents)
    positions = {k: i for i, k in enumerate(keys)}
    require(report["chunks"] == len(keys) == 8679, "Wrong index size")
    raw = []
    for q, row in zip(cases, report["rows"], strict=True):
        require(q["key"] == row["key"], "Wrong question order")
        ordered = row["items"]
        require(
            ordered == sorted(ordered, key=lambda pair: (-pair[1], pair[0])),
            "Candidates out of order",
        )
        raw.append({"key": row["key"], "ids": [positions[key] for key, score in ordered]})
    return {
        **{k: v for k, v in report.items() if k != "rows"},
        "vocab": digest(keys),
        "uncompressed": digest(report),
        "rows": raw,
    }


def groups(facts):
    """Associate the authors' entity groups with raw source titles, never with QA labels."""
    owners = defaultdict(set)
    for page in facts:
        title = page["text"].split("\n", 1)[0]
        for item in page["facts"]:
            for entity in item["entities"]:
                owners[entity.lower(), item["fact"]].add(title)
    entities, packs = ref.official_groups(facts)
    require(digest(packs) == REFERENCE, "Unexpected entity groups")
    allowed = set(packs)
    for entity, items in sorted(entities.items()):
        if "\n".join(items) in allowed:
            yield (
                entity,
                [(t, fact) for fact in dict.fromkeys(items) for t in sorted(owners[entity, fact])],
            )


def distinct(items):
    seen = set()
    result = []
    for item in items:
        if item["title"] not in seen:
            seen.add(item["title"])
            result.append(item)
    return result[: base.LIMIT]


def sentence_spans(sentences, chunks):
    """All minimal contiguous sets of source chunks containing an annotated sentence."""

    def plain(s):
        return "".join(s.casefold().split())

    parts = [plain(text) for text in chunks]
    spans = []
    for sentence in sentences:
        wanted = plain(sentence)
        if not wanted:
            return []
        for start in range(len(parts)):
            joined = ""
            for stop in range(start, len(parts)):
                joined += parts[stop]
                if wanted in joined:
                    if stop == start or wanted not in joined[len(parts[start]) :]:
                        spans.append((start, stop))
                    break
    return sorted(set(spans))


def labels(row, indices, parts):
    """Called only by the scorer, after retrieval."""
    titles = sorted({t for t, i in row["supporting_facts"]})
    required = []
    for t, i in row["supporting_facts"]:
        texts = [s[i] for name, s in row["context"] if name == t and 0 <= i < len(s)]
        spans = sentence_spans(texts, parts[t])
        required.append([indices[t], [list(s) for s in spans]])
    return [indices[t] for t in titles], required


def outcomes(row, arm):
    hits = row[arm]
    seen = [t for t, c in hits]
    targets = set(row["targets"])
    blocks = {tuple(item) for item in hits}
    return dict(
        hit1=bool(seen and seen[0] in targets),
        all3=targets.issubset(seen[:3]),
        all5=targets.issubset(seen),
        recall5=len(targets.intersection(seen)) / len(targets),
        sentences=all(
            any(all((t, j) in blocks for j in range(lo, hi + 1)) for lo, hi in spans)
            for t, spans in row["evidence"]
        ),
    )


def metrics(rows):
    require(bool(rows), "Empty trial")
    summary = {}
    measured = {a: [outcomes(r, a) for r in rows] for a in ARMS}
    for a, values in measured.items():
        summary[a] = {
            field: sum(v[field] for v in values) for field in ("hit1", "all3", "all5", "sentences")
        }
        summary[a]["recall5"] = round(sum(v["recall5"] for v in values) / len(values), 6)
    tests = {}
    for arm in ARMS[:-1]:
        diffs = [
            int(candidate["all5"]) - int(b["all5"])
            for b, candidate in zip(measured[arm], measured["linked"], strict=True)
        ]
        wins, losses = diffs.count(1), diffs.count(-1)
        tests[arm] = dict(
            wins=wins,
            losses=losses,
            p=exact_mcnemar(wins, losses),
            pp=round(100 * (wins - losses) / len(rows), 4),
        )
    passed = (
        tests["original"]["pp"] >= 10
        and tests["original"]["p"] < 0.05
        and all(tests[arm]["pp"] >= 5 for arm in ("distinct", "titles"))
        and 100 * (summary["original"]["hit1"] - summary["linked"]["hit1"]) <= 2 * len(rows)
        and summary["linked"]["sentences"] >= summary["original"]["sentences"]
    )
    return dict(n=len(rows), scores=summary, paired=tests, passed=passed)


def load_pools(path, docs, facts, questions):
    obj = read(path)
    if "vocab" not in obj:
        obj = compact(obj, docs, questions)
    require(
        obj["vocab"] == digest(sorted(docs)) and obj["reference"] == ref.group_summary(facts),
        "Wrong vocabulary",
    )
    require(obj["k"] == 5 and obj["chunks"] == len(docs), "Invalid pool")
    for q, row in zip(questions, obj["rows"], strict=True):
        ids = row["ids"]
        require(
            q["key"] == row["key"]
            and 5 <= len(ids) == len(set(ids)) <= 30
            and all(type(i) is int and 0 <= i < len(docs) for i in ids),
            "Missing candidate",
        )
    return obj


def evaluate(split, path, *, diagnose=False):
    cases = ref.questions()
    articles, facts = ref.corpus()
    docs = base.chunks(articles)
    pool = load_pools(path, docs, facts, cases)
    keys = sorted(docs)
    raw = {d["_id"]: d for d in json.loads(ref.checked("2wikimultihopqa.json"))}
    gold = {r["question"]: r for r in raw.values()}
    idx = {doc["title"]: n for n, doc in enumerate(articles)}
    parts = defaultdict(list)
    for doc in docs.values():
        parts[doc["title"]].append(doc["content"])
    start = time.perf_counter()
    index = related_sources.RelatedSources(docs.values(), groups(facts))
    built = round((time.perf_counter() - start) * 1000)
    elapsed = []
    results = []
    for case, base_row in zip(cases, pool["rows"], strict=True):
        if case["split"] != split:
            continue
        q = case["question"]
        hits = [docs[keys[n]] for n in base_row["ids"]]
        arms = dict(
            original=hits[:5],
            distinct=distinct(hits),
            titles=index.select(q, hits, links="none"),
            groups=index.select(q, hits, links="groups"),
            literal=index.select(q, hits, links="literal"),
        )
        start = time.perf_counter()
        arms["linked"] = index.select(q, hits)
        elapsed.append(round((time.perf_counter() - start) * 1_000_000))
        row = {k: case[k] for k in ("key", "kind", "read")}
        for name, items in arms.items():
            require(
                0 < len(items) <= base.LIMIT and all(d == docs[d["id"]] for d in items),
                "Changed source",
            )
            row[name] = [[idx[d["title"]], d["chunk"]] for d in items]
        row["targets"], row["evidence"] = labels(gold[q], idx, parts)
        results.append(row)
        if diagnose and split == "dev" and not outcomes(row, "linked")["all5"]:
            missing = set(case["gold"]) - {d["title"] for d in arms["linked"]}
            print("miss", q[:100], sorted(missing), [d["title"] for d in arms["linked"]][:5])
    timing = {
        "build_ms": built,
        "p50_us": sorted(elapsed)[math.ceil(len(elapsed) * 0.50) - 1],
        "p95_us": sorted(elapsed)[math.ceil(len(elapsed) * 0.95) - 1],
    }
    return dict(
        revision=ref.REV,
        files=ref.FILES,
        driver=driver(),
        code=experiment_digest(),
        pool=digest(pool),
        split=split,
        timing=timing,
        chunks=[len(parts[t]) for t in idx],
        rows=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=ARCHIVE / "pools.json")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh file")
    report = evaluate(args.split, args.pool, diagnose=args.diagnose)
    save(args.output, report)
    rows = report["rows"]
    print(json.dumps(metrics(rows)))
    print(report["timing"])
    for kind in ref.COUNTS:
        print(kind, metrics([r for r in rows if r["kind"] == kind])["scores"])


if __name__ == "__main__":
    main()
