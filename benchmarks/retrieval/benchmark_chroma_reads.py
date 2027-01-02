"""Stress actual FiQA get/query calls using pre-encoded dev questions, with no LLM requests."""

import argparse
import gc
import hashlib
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import chromadb
from chromadb.telemetry.product import ProductTelemetryClient

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.ranking import answer_quality as study
from benchmarks.retrieval import passage_index as index
from echomind.observability.chroma_telemetry import DisabledTelemetry
from echomind.retrieval.encoders.e5 import INSTRUCTION, E5Encoder
from echomind.retrieval.passages.factory import open_passages
from echomind.retrieval.storage import _storage_path, connect_chroma


def check_read(kb, query):
    try:
        hits, _ = kb._recall(query, study.K)
    except KeyError as exc:
        # Surface any unrelated KeyError, including mistakes in our own lookup tables.
        frame = exc.__traceback__
        while frame.tb_next is not None:
            frame = frame.tb_next
        if (frame.tb_frame.f_globals["__name__"], frame.tb_frame.f_code.co_name) != (
            "chromadb.telemetry.product.posthog",
            "capture",
        ):
            raise
        return None
    require(bool(hits), "Empty dev response")
    return [hit["id"] for hit in hits]


def measure(kb, queries, repeats):
    expected = [check_read(kb, q) for q in queries]
    require(None not in expected, "Serial read failed")
    digest = hashlib.sha256(json.dumps(expected).encode()).hexdigest()
    failures, changed = 0, 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(repeats):
            outputs = pool.map(lambda q: check_read(kb, q), queries)
            for before, after in zip(expected, outputs, strict=True):
                if after is None:
                    failures += 1
                elif before != after:
                    changed += 1
    # Chroma 0.6.3 keeps weak references to worker SQLite connections. Release any
    # collected cycles before removing the isolated DB on Windows.
    gc.collect()
    return dict(queries=len(queries) * repeats, errors=failures, changed=changed, serial=digest)


def probe(stock, encoder, queries, repeats):
    with tempfile.TemporaryDirectory(dir=index.INDEX.parent, prefix="read-check-") as tmp:
        path = Path(tmp) / "copy"
        shutil.copytree(index.INDEX, path)
        client = (
            chromadb.PersistentClient(
                path=_storage_path(path),
                settings=chromadb.Settings(
                    anonymized_telemetry=False,
                    chroma_product_telemetry_impl="chromadb.telemetry.product.posthog.Posthog",
                ),
            )
            if stock
            else connect_chroma("", 0, path)
        )
        try:
            product = client._system.instance(ProductTelemetryClient)
            require(isinstance(product, DisabledTelemetry) == (not stock), "Wrong telemetry client")
            # Use the normal rewrite candidate depth. This stage never calls the reranker.
            with closing(
                open_passages(
                    client=client,
                    encoder=encoder,
                    quality=True,
                    fusion="passage",
                    reranker=object(),
                )
            ) as kb:
                require(kb.doc_count == index.COUNT, "Unexpected collection")
                return measure(kb, queries, repeats)
        finally:
            client._system.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Optional new JSON path")
    parser.add_argument("--models", type=Path, default=study.MODELS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    require(1 <= args.repeats <= 20, "Expected 1-20 passes")
    if args.report:
        require(not args.report.exists(), "Use a fresh path")
    manifest = json.loads((index.INDEX / "complete.json").read_bytes())
    require(
        manifest == index.identity() and manifest["sha256"] == study.legacy.WINDOW_SHA,
        "Rebuild the FiQA passage index",
    )
    queries = [q.strip() for _, q, _ in study.questions("fiqa_dev")]
    require(len(queries) == 500, "Expected FiQA dev")
    encoder = E5Encoder(args.models / "multilingual-e5-large-instruct", device=args.device)
    vectors = encoder([f"Instruct: {INSTRUCTION}\nQuery: {q}" for q in queries])
    encoder.query = dict(zip(queries, vectors, strict=True)).__getitem__
    first = probe(True, encoder, queries, args.repeats)
    print("stock", first, flush=True)
    second = probe(False, encoder, queries, args.repeats)
    print("configured", second)
    if args.report:
        files = (
            "echomind/retrieval/knowledge_base.py",
            "echomind/observability/chroma_telemetry.py",
            "benchmarks/retrieval/benchmark_chroma_reads.py",
        )
        result = dict(
            python=sys.version.split()[0],
            chromadb=chromadb.__version__,
            device=args.device,
            threads=4,
            repeats=args.repeats,
            cases=len(queries),
            chunks=index.COUNT,
            layout=manifest["sha256"],
            stock=first,
            configured=second,
            code={p: file_hash(study.ROOT / p) for p in files},
        )
        with args.report.open("x", encoding="utf8") as stream:
            print(json.dumps(result, sort_keys=True, indent=2), file=stream)
    require(
        first["serial"] == second["serial"] and not second["errors"] and not second["changed"],
        "Concurrent retrieval regression",
    )


if __name__ == "__main__":
    main()
