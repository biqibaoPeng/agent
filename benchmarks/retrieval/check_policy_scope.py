"""Audit first hits and unsupported operations on a pristine six-article knowledge base."""

import argparse
import hashlib
import json
from pathlib import Path

import chromadb

from benchmarks.retrieval.hybrid_benchmark import INTERNAL, questions, score
from benchmarks.routing.audit_route_transfer import limit_embedding_threads
from echomind.evaluation.retrieval import load_dataset
from echomind.retrieval.knowledge_base import KnowledgeBase

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "fixtures/knowledge_scope_pairs.json"
ARCHIVE = ROOT / "docs/evidence/rag/v2/scope.json"


def suites():
    for key in INTERNAL:
        yield key, questions(key)
    yield (
        "pairs",
        [
            (str(i), q, [title] if title else [])
            for i, (q, title) in enumerate(load_dataset(DATA), 1)
        ],
    )


def digest(cases):
    return hashlib.sha256(json.dumps(cases, ensure_ascii=False).encode()).hexdigest()


def validate(data):
    for mode in ("ngram", "minilm"):
        for name, cases in suites():
            report = data[mode][name]
            rows = report["rows"]
            if (
                report["digest"] != digest(cases)
                or [[q, g] for q, _, g in cases] != [r[:2] for r in rows]
                or report["metrics"] != score(rows, "result", 3)
            ):
                raise ValueError("Invalid policy evaluation")
            if name == "pairs" and report["both"] != both(rows):
                raise ValueError("Incorrect paired scope count")


def both(rows):
    half = len(rows) // 2
    return sum(
        a[1] == a[2]["result"][:1] and not b[2]["result"]
        for a, b in zip(rows[:half], rows[half:], strict=True)
    )


def run(reranker=None, *, disable_calibration=False):
    client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    results = {}
    for mode in ("ngram", "minilm"):
        kb = KnowledgeBase(client=client, local=mode == "ngram", reranker=reranker)
        try:
            if kb.doc_count != 6 or not kb.calibrated_corpus():
                raise ValueError("The policy audit requires only the six original articles")
            if disable_calibration:
                # Ablate the shortcut only in this disposable, fingerprinted test store.
                kb._calibrated = False
            limit_embedding_threads(kb)
            entries = {}
            for name, cases in suites():
                rows = [
                    [
                        key,
                        gold,
                        {"result": list(dict.fromkeys(hit["title"] for hit in kb.search(q, 3)))},
                    ]
                    for key, q, gold in cases
                ]
                entries[name] = dict(
                    digest=digest(cases), metrics=score(rows, "result", 3), rows=rows
                )
                if name == "pairs":
                    entries[name]["both"] = both(rows)
                print(
                    mode, name, entries[name]["metrics"], entries[name].get("both", ""), flush=True
                )
            results[mode] = entries
        finally:
            kb.close()
    validate(results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reranker-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--disable-calibration", action="store_true")
    args = parser.parse_args()
    if args.disable_calibration and not args.reranker_dir:
        parser.error("Calibration ablation requires --reranker-dir")
    if args.reranker_dir and not args.output:
        parser.error("Use --output with a reranker")
    if args.output:
        if args.output.exists():
            parser.error("Use a new output file")
        reranker = None
        if args.reranker_dir:
            from echomind.retrieval.encoders.reranker import BgeReranker

            reranker = BgeReranker(args.reranker_dir, device=args.device)
        results = run(reranker, disable_calibration=args.disable_calibration)
        with args.output.open("x", encoding="utf8") as out:
            print(json.dumps(results, ensure_ascii=False), file=out)
    else:
        data = json.loads(ARCHIVE.read_bytes())
        for version in ("before", "after"):
            validate(data[version])
            for name, item in data[version]["minilm"].items():
                print(version, name, item["metrics"], item.get("both", ""))


if __name__ == "__main__":
    main()
