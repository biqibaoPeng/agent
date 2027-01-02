"""Compare three real search paths on the same exclusive public 2Wiki index."""

import argparse
import itertools
import time
from pathlib import Path
from unittest.mock import patch

from benchmarks.grounding import sirerag_reference as ref
from benchmarks.grounding.evaluate_sirerag import ARCHIVE, digest, driver, groups, read
from benchmarks.grounding.index_sirerag import LIMIT, chunks
from benchmarks.grounding.public_snapshot import _Library, public_snapshot
from benchmarks.grounding.reader_sirerag import prompt
from benchmarks.grounding.verify_sirerag import RANKING, SNAPSHOTS
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.routing.audit_route_transfer import limit_embedding_threads
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest

METHODS = ("original", "checked", "snapshot")
ORDERS = tuple(itertools.permutations(METHODS))


def query(view, name, q):
    if name == "original":
        return view._library.search(q, LIMIT)
    if name == "checked":
        return view._index.search(view._library, q, LIMIT)
    return view.search(q, LIMIT)


def measure():
    code = experiment_digest()
    test = read(ARCHIVE / "test.json")
    answers = read(ARCHIVE / "reader.json")
    require(
        driver() == RANKING
        and digest(test) == SNAPSHOTS["test"]
        and digest(answers) == SNAPSHOTS["reader"],
        "Changed experiment",
    )
    articles, facts = ref.corpus()
    cases = [r for r in ref.questions() if r["read"]]
    docs = chunks(articles)
    positions = {a["title"]: i for i, a in enumerate(articles)}
    sources = {(positions[d["title"]], d["chunk"]): d for d in docs.values()}
    rows = []
    before = time.perf_counter()
    # Use the same two-thread MiniLM configuration as both previous index builds.
    with (
        patch.object(_Library, "_load_default_docs", limit_embedding_threads),
        public_snapshot(articles, groups(facts)) as view,
    ):
        built = round((time.perf_counter() - before) * 1000)
        print("indexed", len(view._index.chunks), built, flush=True)
        require(view._index.chunks == docs, "Wrong public corpus")
        for n, case in enumerate(cases):
            q = case["question"]
            order = ORDERS[n % len(ORDERS)]
            row = {"key": case["key"], "order": list(order)}
            for method in order:
                start = time.perf_counter()
                hits = query(view, method, q)
                us = round(1_000_000 * (time.perf_counter() - start))
                require(
                    len(hits) == LIMIT
                    and all(docs[h["id"]] == {k: h[k] for k in docs[h["id"]]} for h in hits),
                    "Wrong source",
                )
                ids = [[positions[h["title"]], h["chunk"]] for h in hits]
                row[method] = dict(us=us, positions=ids, input_sha256=sha(prompt(q, sources, ids)))
            rows.append(row)
            if (n + 1) % 10 == 0:
                print("measured", len(rows), flush=True)
    require(code == experiment_digest(), "Application changed")
    return dict(
        code=code,
        trial=digest(test),
        reader=digest(answers),
        driver=sha(Path(__file__).read_text(encoding="utf8")),
        build_ms=built,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a fresh timing path")
    result = measure()
    save(args.output, result)
    print("measured", len(result["rows"]), "triples")


if __name__ == "__main__":
    main()
