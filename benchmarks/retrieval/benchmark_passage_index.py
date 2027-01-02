"""Measure additional passage index capacity and exact BM25 parity on FiQA dev."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from benchmarks.archives import baseline
from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import save
from benchmarks.retrieval.hybrid_benchmark import digest
from benchmarks.retrieval.rag_latency import ARCHIVE, ROOT
from benchmarks.retrieval.retrieval_corpus import read_corpus, read_queries
from benchmarks.retrieval.retrieval_profiles import timing
from echomind.lexicon import content_terms, query_terms
from echomind.retrieval.keyword import KeywordIndex
from echomind.retrieval.knowledge_base import KnowledgeBase

REPORT = ARCHIVE / "postings.json"


def fingerprint():
    return {
        name: file_hash(ROOT / name)
        for name in (
            "echomind/lexicon.py",
            "echomind/retrieval/knowledge_base.py",
            "echomind/retrieval/keyword_postings.py",
            "benchmarks/retrieval/benchmark_passage_index.py",
        )
    }


def storage_bytes(index):
    # Only the accelerator. Arrays own their payloads. CPython headers and
    # allocated list capacity are included. Exclude allocator and process overhead.
    get = sys.getsizeof
    return (
        get(index)
        + get(vars(index))
        + get(index._lengths)
        + get(index._offset)
        + get(index._names)
        + sum(map(get, index._names))
        + get(index._postings)
        + sum(get(term) + get(items) for term, items in index._postings.items())
    )


def build(index):
    batch = []
    for doc in read_corpus("fiqa"):
        for i, body in enumerate(KnowledgeBase._chunk_text(doc["text"].strip())):
            batch.append((f"{doc['_id']}:{i}", doc["title"].strip(), body))
            if len(batch) >= 2048:
                index.add(batch)
                batch.clear()
    if batch:
        index.add(batch)
    t = time.perf_counter_ns()
    index.prepare_passages()
    build_us = (time.perf_counter_ns() - t) // 1000
    packed = index._postings
    require(packed is not None and index.size == 115371, "Unexpected passage index")
    return {
        "rows": index.size,
        "postings": packed._total,
        "terms": len(packed._postings),
        "additional_bytes": storage_bytes(packed),
        "build_us": build_us,
    }


def compare(index, questions, info):
    times = {"before": [], "after": []}
    proofs = {key: hashlib.sha256() for key in times}
    for i, (qid, q, _) in enumerate(questions):
        tokens = content_terms(query_terms(q.strip()))
        for key in list(times) if i % 2 == 0 else list(reversed(times)):
            t = time.perf_counter_ns()
            answer = index.search(tokens, 100, fast=key == "after")
            times[key].append((time.perf_counter_ns() - t) // 1000)
            proofs[key].update(json.dumps([qid, list(answer.items())], allow_nan=False).encode())
    return info | {
        "code": fingerprint(),
        "digest": digest(questions),
        "latency_us": times,
        "proofs": {key: h.hexdigest() for key, h in proofs.items()},
        "timing": timing(times, len(questions)),
    }


def verify(data, *, check_splits=False):
    current = fingerprint()
    # V5 predates the Chroma telemetry change and this historical verification.
    previous = baseline.group("v5/postings") | {
        "mcp/knowledge_base.py": "4eee2112d2d6b5e508fbd9d36025c6cfe07e3bdcdc4d9076e952e63c53c55e06",
        "scripts/benchmark_passage_index.py": "aed88438879b40238c949bef0b12b7dea7a4ad2741475345a546330052e12204",
    }
    require(data["code"] in (current, previous), "Changed measurement code")
    require(data["rows"] == 115371 and 0 < data["terms"] <= data["postings"], "Unexpected index")
    require(data["additional_bytes"] > 0 and data["build_us"] > 0, "Missing index cost")
    require(
        data["proofs"]["before"] == data["proofs"]["after"] and len(data["proofs"]["before"]) == 64,
        "Different ordered BM25 outputs",
    )
    require(data["timing"] == timing(data["latency_us"], 500), "Inconsistent latency")
    if check_splits:
        require(data["digest"] == digest(read_queries("fiqa", split="dev")), "Changed dev split")
    return {
        k: data[k] for k in ("rows", "postings", "terms", "build_us", "additional_bytes", "timing")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    if args.measure:
        require(not args.report.exists(), "Use a new path")
        idx = KeywordIndex()
        try:
            info = build(idx)
            print(info, flush=True)
            rows = read_queries("fiqa", split="dev")
            data = compare(idx, rows, info)
            verify(data, check_splits=True)
            save(args.report, data)
        finally:
            idx.close()
    print(verify(json.loads(args.report.read_bytes()), check_splits=args.check_splits))


if __name__ == "__main__":
    main()
