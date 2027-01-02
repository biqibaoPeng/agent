"""Alternate both Chroma filters with the same selector and same long-history owners."""

import argparse
import json
import statistics
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.memory.memory_reference import require, save
from benchmarks.multihop import benchmark_episode_paths as paths

ARCHIVE = paths.ARCHIVE.with_name("path_latency.json")
MODES = ("mixed", "scoped")


def profile(release):
    # Match the population of the full replay, including unrelated owners.
    rows = []
    previous = None
    with paths.isolated_chroma() as db:
        store = db.create_collection(name="path_latency")
        for i, (ref, (_, docs, q, _, neighbors)) in enumerate(
            zip(release["rows"], paths.examples(paths.INDEX), strict=True)
        ):
            require(q["key"] == ref["key"], "Wrong question")
            if docs is not previous:
                previous = docs
                episodes = [paths.Episode(t, order + 1, day) for t, day, order in docs]
                lookup = paths.subjects.SubjectLookup(store, f"history-{i}", episodes)
                positions = {id(e): j for j, e in enumerate(episodes)}
            if i < 1100 and not lookup.indexed and any(ref[a]["sizes"] for a in paths.ARMS):
                # Build only the preceding owners that were materialized in the
                # full experiment. No timings from index creation are included.
                paths.subjects.index(store, lookup.owner, episodes)
                lookup.indexed = True
            if not 1100 <= i < 1200:
                continue
            order = MODES if i % 2 == 0 else MODES[::-1]
            pool = [episodes[j] for j in neighbors["pool"]]
            row = dict(key=ref["key"], first=order[0])
            for name in order:
                lookup.sizes, lookup.timings = [], []
                lookup.where = (
                    paths.RequestFilter(store, lookup.owner, q["question"], indexed=True)
                    if name == "scoped"
                    else None
                )
                found = paths.path_selection(q["question"], pool, lookup)
                require(
                    [positions[id(e)] for e in found] == ref["adaptive"]["indices"]
                    and lookup.sizes == ref["adaptive"]["sizes"],
                    "Filter changed evidence",
                )
                row[name] = lookup.timings
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), "paired", store.count(), flush=True)
        count = store.count()
    return dict(
        selector=paths.selector(), chromadb=paths.chromadb.__version__, records=count, rows=rows
    )


def verify(data, release):
    require(
        set(data) == {"selector", "chromadb", "records", "rows"}
        and data["selector"] == release["selector"] in (paths.selector(), baseline.path_selector())
        and data["chromadb"] == release["chromadb"] == paths.chromadb.__version__
        and data["records"] == 26677
        and len(data["rows"]) == 100,
        "Timing run changed",
    )
    expected = paths.joined(release)[1100:1200]
    totals = {a: [] for a in MODES}
    for i, (r, case) in enumerate(zip(data["rows"], expected, strict=True)):
        require(
            set(r) == {"key", "first", *MODES}
            and r["key"] == case["key"]
            and r["first"] == MODES[i % 2],
            "Wrong timing pairing",
        )
        for arm in MODES:
            require(
                len(r[arm]) == len(case["stats"]["adaptive"]["sizes"])
                and all(type(t) is int and t >= 0 for t in r[arm]),
                "Missing lookup times",
            )
            totals[arm].append(sum(r[arm]))
    return {
        a: dict(
            n=len(values),
            median_us=statistics.median(values),
            p95_us=sorted(values)[94],
            over_500ms=sum(t > 500_000 for t in values),
        )
        for a, values in totals.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, help="Run the paired local timing experiment")
    args = cli.parse_args()
    if args.output and args.output.exists():
        cli.error("Choose an unused output file")
    release = json.loads(paths.RELEASE.read_bytes())
    data = profile(release) if args.output else json.loads(ARCHIVE.read_bytes())
    result = verify(data, release)
    if args.output:
        save(args.output, data)
    print(json.dumps(result, indent=2))
