"""Time the actual public adapter against a fresh ephemeral Chroma + FTS5 index."""

import argparse
import time
from pathlib import Path

from benchmarks.grounding import sirerag_reference as ref
from benchmarks.grounding.evaluate_sirerag import ARCHIVE, digest, driver, groups, read
from benchmarks.grounding.index_sirerag import LIMIT, chunks
from benchmarks.grounding.reader_sirerag import ARMS
from benchmarks.grounding.related_sources import RelatedSources
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.routing.audit_route_transfer import limit_embedding_threads
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from echomind.retrieval.knowledge_base import KnowledgeBase


def measure(test):
    require(
        test["driver"] == driver() and test["code"] == experiment_digest(),
        "Use the frozen application code",
    )
    articles, facts = ref.corpus()
    questions = {r["key"]: r["question"] for r in ref.questions() if r["read"]}
    keys = [r["key"] for r in test["rows"] if r["read"]]
    require(keys == list(questions), "Wrong timing cohort")
    positions = {a["title"]: i for i, a in enumerate(articles)}
    docs = chunks(articles)

    class PublicLibrary(KnowledgeBase):
        def _load_default_docs(self):
            limit_embedding_threads(self)
            batch = sorted(articles, key=lambda d: sha(d["title"]))
            for pos in range(0, len(batch), 512):
                self.add_documents(
                    [dict(title=d["title"], content=d["text"]) for d in batch[pos : pos + 512]]
                )
                print("index", min(pos + 512, len(batch)), flush=True)

    start = time.perf_counter()
    related = RelatedSources(docs.values(), groups(facts))
    edges = time.perf_counter()
    rows = []
    with isolated_chroma() as db:
        kb = PublicLibrary(client=db)
        try:
            indexed = time.perf_counter()
            require(kb.doc_count == len(docs) and not kb.calibrated_corpus(), "Contaminated index")
            for n, key in enumerate(keys):
                q = questions[key]
                order = ARMS if n % 2 == 0 else ARMS[::-1]
                row = {"key": key, "first": order[0]}
                for arm in order:
                    begin = time.perf_counter()
                    hits = (
                        kb.search(q, LIMIT) if arm == "original" else related.search(kb, q, LIMIT)
                    )
                    us = round(1_000_000 * (time.perf_counter() - begin))
                    require(
                        len(hits) == LIMIT
                        and all(docs[h["id"]] == {k: h[k] for k in docs[h["id"]]} for h in hits),
                        "Unknown source",
                    )
                    row[arm] = {
                        "us": us,
                        "positions": [[positions[h["title"]], h["chunk"]] for h in hits],
                    }
                rows.append(row)
                if (n + 1) % 10 == 0:
                    print("timing", n + 1, flush=True)
        finally:
            kb.close()
    require(test["code"] == experiment_digest(), "Application changed")
    return dict(
        code=test["code"],
        trial=digest(test),
        driver=sha(Path(__file__).read_text(encoding="utf8")),
        relation_ms=round((edges - start) * 1000),
        index_ms=round((indexed - edges) * 1000),
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new report")
    report = measure(read(ARCHIVE / "test.json"))
    save(args.output, report)
    print("timed", len(report["rows"]), "pairs")


if __name__ == "__main__":
    main()
