"""Reproduce all 1,300 indexed memory selections. No model requests or oracle paths."""

import argparse
import json
import statistics
from pathlib import Path

import chromadb

from benchmarks.archives import baseline
from benchmarks.grounding.evidence_benchmark import digest
from benchmarks.memory.evaluate_memory import INDEX, covered_positions, examples
from benchmarks.memory.memory_reference import ROOT, official_mab, require, save, sha
from benchmarks.multihop import benchmark_episode_subjects as subjects
from benchmarks.shipping.tau_shipping_benchmark import isolated_chroma
from echomind.memory.episode_links import MAX_MATCHES, linked_selection
from echomind.memory.episode_paths import MAX_PATH, path_selection
from echomind.memory.episode_ranking import LIMIT, Episode
from echomind.memory.episode_subjects import RequestFilter

ARCHIVE = subjects.ARCHIVE.with_name("path_retrieval.json")
RELEASE = ARCHIVE.with_name("path_release.json")
# The original Live inputs must stay verifiable after a selector change.
FIRST_RUN = "9365e94509a44694eb9692f80db6fa370a7e3d0524811b65a740e7a65f6c8d82"
ARMS = ("baseline", "fixed", "adaptive")
BUDGETS = {"baseline": (LIMIT, 2), "fixed": (LIMIT, 2), "adaptive": (MAX_PATH, MAX_PATH)}


def selector():
    files = (
        "echomind/memory/episode_paths.py",
        "echomind/memory/episode_links.py",
        "echomind/memory/episode_ranking.py",
        "echomind/memory/episode_subjects.py",
        "echomind/lexicon.py",
        "echomind/memory/personal_recall.py",
    )
    return digest({file: sha((ROOT / file).read_text(encoding="utf8")) for file in files})


def measured_release():
    """Read the frozen selections used for the historical matched follow-ups."""
    release = json.loads(RELEASE.read_bytes())
    require(release["selector"] == baseline.path_selector(), "Wrong measured selector")
    return release


def reference():
    return subjects.joined(json.loads(subjects.ARCHIVE.read_bytes()))


def retrieve(query, initial, lookup, positions):
    result = {}
    for name in ARMS:
        lookup.sizes, lookup.timings = [], []
        lookup.where = (
            RequestFilter(lookup.collection, lookup.owner, query, indexed=True)
            if name == "adaptive"
            else None
        )
        if name == "baseline":
            records = linked_selection(query, initial, lookup)
        else:
            records = path_selection(query, initial, lookup, limit=BUDGETS[name][0])
        result[name] = dict(
            indices=[positions[id(e)] for e in records], sizes=lookup.sizes, micros=lookup.timings
        )
        if lookup.where:
            result[name]["probes"] = int(lookup.where.checked)
    return result


def evaluate():
    metrics = official_mab()
    rows = []
    previous = None
    signature = selector()
    with isolated_chroma() as db:
        collection = db.create_collection(name="episode_paths")
        for ref, (suite, docs, q, ranks, neighbors) in zip(
            reference(), examples(INDEX), strict=True
        ):
            require(
                ref["key"] == q["key"]
                and ref["question_sha256"] == sha(q["question"])
                and ref["temporal"] == ranks["temporal"],
                "Different memory input",
            )
            if docs is not previous:
                previous = docs
                episodes = [Episode(text, order + 1, day) for text, day, order in docs]
                positions = {id(e): i for i, e in enumerate(episodes)}
                lookup = subjects.SubjectLookup(collection, f"history-{len(rows)}", episodes)
            initial = [episodes[i] for i in neighbors["pool"]]
            choices = retrieve(q["question"], initial, lookup, positions)
            require(choices["baseline"]["indices"] == ref["linked"], "Indexed baseline changed")
            # Only after all three selections may the scorer see the targets.
            candidates = [i for entry in choices.values() for i in entry["indices"]]
            hits = (
                covered_positions(docs, q["targets"], candidates, metrics)
                if suite == "mab"
                else sorted(ref["hits"])
            )
            rows.append(dict(key=q["key"], hits=hits, **choices))
            if len(rows) % 100 == 0:
                print(len(rows), "questions", collection.count(), "records", flush=True)
    report = dict(selector=signature, chromadb=chromadb.__version__, rows=rows)
    joined(report)
    return report


def checked_entry(entry, arm, count):
    required = {"indices", "sizes", "micros"}
    if arm == "adaptive" and "probes" in entry:
        required.add("probes")
        require(
            type(entry["probes"]) is int and 0 <= entry["probes"] <= min(1, len(entry["sizes"])),
            "Invalid schema probe count",
        )
    require(set(entry) == required, "Unexpected retrieval fields")
    ids, sizes, times = entry["indices"], entry["sizes"], entry["micros"]
    limit, reads = BUDGETS[arm]
    require(
        1 <= len(ids) == len(set(ids)) <= limit
        and all(type(i) is int and 0 <= i < count for i in ids),
        "Invalid evidence budget",
    )
    require(
        len(sizes) == len(times) <= reads
        and all(type(i) is int and 0 <= i <= MAX_MATCHES + 1 for i in sizes)
        and all(type(i) is int and i >= 0 for i in times),
        "Invalid lookup budget",
    )
    return ids


def joined(report):
    require(
        set(report) == {"selector", "chromadb", "rows"}
        and (
            report["selector"] in (selector(), baseline.path_selector())
            or digest(report) == FIRST_RUN
        )
        and report["chromadb"] == chromadb.__version__,
        "Selector or store changed",
    )
    require(len(report["rows"]) == 1300, "Incomplete retrieval")
    rows = []
    for i, (entry, ref) in enumerate(zip(report["rows"], reference(), strict=True)):
        require(set(entry) == {"key", "hits", *ARMS} and entry["key"] == ref["key"], "Wrong query")
        choices = {a: checked_entry(entry[a], a, ref["n"]) for a in ARMS}
        require(
            choices["baseline"] == ref["linked"] and entry["baseline"]["sizes"] == ref["lookups"],
            "Changed baseline",
        )
        known = set(ref["linked"] + ref["temporal"] + ref["semantic"] + ref["pool_only"])
        selected = set().union(*choices.values())
        hits = set(entry["hits"])
        require(entry["hits"] == sorted(hits) and all(type(j) is int for j in hits), "Invalid hits")
        if i < 500:
            require(hits == set(ref["hits"]), "Changed session labels")
        else:
            require(
                hits <= selected and hits & known == selected & set(ref["hits"]), "Invalid coverage"
            )
        rows.append(
            dict(ref, **choices, hits=entry["hits"], stats={arm: entry[arm] for arm in ARMS})
        )
    return rows


def summarize(rows):
    out = {"n": len(rows)}
    for arm in ARMS:
        hits = [set(row["hits"]) for row in rows]
        reads = [sum(r["stats"][arm]["micros"]) for r in rows]
        out[arm] = dict(
            first=sum(r[arm][0] in h for r, h in zip(rows, hits, strict=True)),
            any3=sum(bool(h.intersection(r[arm][:3])) for r, h in zip(rows, hits, strict=True)),
            covered=sum(bool(h.intersection(r[arm])) for r, h in zip(rows, hits, strict=True)),
            changed=sum(r[arm] != r["baseline"] for r in rows),
            records=sum(len(r[arm]) for r in rows),
            fourth=sum(len(r[arm]) == 4 for r in rows),
            reads=sum(len(r["stats"][arm]["sizes"]) for r in rows),
            probes=sum(r["stats"][arm].get("probes", 0) for r in rows),
            over_500ms=sum(t > 500_000 for t in reads),
            p95_lookup_us=sorted(reads)[(95 * len(rows) - 1) // 100],
            capped=sum(any(v > MAX_MATCHES for v in r["stats"][arm]["sizes"]) for r in rows),
            median_lookup_us=statistics.median(reads),
        )
    return out


def verify(report):
    rows = joined(report)
    mab = rows[500:]
    results = {
        "lme": summarize(rows[:500]),
        "lme_scored": summarize([r for r in rows[:500] if r["status"] == "scored"]),
    }
    for kind in ("mh", "sh"):
        for length in subjects.base.LENGTHS:
            results[kind + "_" + length] = summarize(subjects.base.subset(mab, kind, length))
        for label, group in (("transfer", mab[200:]), ("distinct", subjects.base.distinct(mab))):
            results[kind + "_" + label] = summarize(
                [r for r in group if "_" + kind + "_" in r["type"]]
            )
    controls = results["sh_transfer"]
    results["passed"] = (
        all(controls["adaptive"][k] >= controls["baseline"][k] - 6 for k in ("first", "covered"))
        and not results["lme"]["adaptive"]["changed"]
    )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, help="Recompute offline, using the pinned public index")
    cli.add_argument(
        "--release", action="store_true", help="Verify the subsequent service revision"
    )
    args = cli.parse_args()
    if args.output and args.output.exists():
        cli.error("Choose an unused output file")
    report = (
        evaluate()
        if args.output
        else json.loads((RELEASE if args.release else ARCHIVE).read_bytes())
    )
    result = verify(report)
    if args.output:
        save(args.output, report)
    print(json.dumps(result, indent=2))
    require(result["passed"], "Memory control regression")
