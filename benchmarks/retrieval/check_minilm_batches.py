"""Compare batched MiniLM writes on identical inputs. Uses only a cached official ONNX model."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from benchmarks.intent.intent_boundary_benchmark import ORDER, split
from benchmarks.memory.memory_reference import require, sha
from benchmarks.multihop.benchmark_linked_recall import cases
from benchmarks.retrieval.hybrid_benchmark import INTERNAL, questions
from benchmarks.routing.audit_route_transfer import configure_encoder
from echomind.retrieval.encoders.compact_minilm import CompactMiniLM

ARCHIVE = Path(__file__).resolve().parents[2] / "docs/evidence/rag/v2/minilm_batches.json"


def inputs():
    for name in (*INTERNAL, "ecom", "fiqa"):
        yield name, [row[1] for row in questions(name)]
    yield "intents", [q.message for name in ORDER for q in split(name)]
    yield "history", [item["text"] for case in cases() for item in case["episodes"]]
    yield (
        "boundaries",
        [
            "",
            "  ",
            "😀",
            "a\u0301",
            "换货",
            *["word " * n for n in (29, 30, 31, 93, 94, 95, 254, 255, 400)],
            "字" * 620,
        ],
    )


def measure(base, candidate, texts):
    result = dict(
        total=len(texts),
        identical=0,
        max_abs=0.0,
        blocks=[],
        input_sha256=sha(json.dumps(texts, ensure_ascii=False)),
    )
    for start in range(0, len(texts), 32):
        block = texts[start : start + 32]
        before_first = bool((start // 32) % 2 == 0)
        width = max(len(candidate.single.tokenizer.encode(t).ids) for t in block)
        record = dict(size=len(block), length=width, before_first=before_first)
        vectors = {}
        for arm in ("before", "after") if before_first else ("after", "before"):
            t0 = time.perf_counter_ns()
            encoder = base if arm == "before" else candidate
            # Both arms receive a batch, including an occasional last partial batch.
            v = np.asarray(encoder(block))
            record[arm] = (time.perf_counter_ns() - t0) // 1000
            require(v.shape == (len(block), 384) and np.isfinite(v).all(), "Unexpected embedding")
            vectors[arm] = v
        a, b = vectors["before"], vectors["after"]
        result["identical"] += int(np.sum(np.all(a == b, axis=1)))
        result["max_abs"] = max(result["max_abs"], float(np.max(np.abs(a - b))))
        result["blocks"].append(record)
    return result


def summary(report):
    totals = Counter()
    times = {"before": [], "after": []}
    for name, rec in report["splits"].items():
        require(rec["total"] == sum(b["size"] for b in rec["blocks"]), "Missing batch")
        require(rec["total"] == rec["identical"] and rec["max_abs"] == 0.0, "Embedding drift")
        for i, b in enumerate(rec["blocks"]):
            require(
                0 < b["size"] <= 32
                and 0 < b["length"] <= 256
                and b["before_first"] == (i % 2 == 0),
                "Invalid batch",
            )
            for arm in times:
                require(type(b[arm]) is int and b[arm] > 0, "Invalid duration")
                times[arm].append(b[arm])
        totals[name] += rec["total"]
    require(
        dict(totals)
        == dict(
            smoke=23,
            challenge=14,
            regression=340,
            boundary=48,
            ecom=1000,
            fiqa=648,
            intents=1086,
            history=907,
            boundaries=15,
        ),
        "Split count",
    )
    return dict(
        n=sum(totals.values()),
        batches=len(times["before"]),
        seconds={k: round(sum(v) / 1e6, 3) for k, v in times.items()},
        median_ms={k: statistics.median(v) / 1000 for k, v in times.items()},
    )


def run():
    base = ONNXMiniLM_L6_V2()
    path = base.DOWNLOAD_PATH / base.EXTRACTED_FOLDER_NAME / "model.onnx"
    require(path.is_file(), "Provide the cached MiniLM model")
    configure_encoder(SimpleNamespace(_embedding_function=base))
    candidate = CompactMiniLM()
    candidate.model = base.model
    for strings in (["ready", "你好"], ["word " * 36, "x"], ["word " * 128, "y"]):
        np.testing.assert_array_equal(base(strings), candidate(strings))
    with path.open("rb") as stream:
        model = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(model=model, splits={})
    for label, items in inputs():
        rec = measure(base, candidate, items)
        report["splits"][label] = rec
        print(label, rec["identical"], rec["total"], rec["max_abs"], flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", type=Path)
    args = cli.parse_args()
    if args.build:
        if args.build.exists():
            cli.error("Use a new path")
        data = run()
        with args.build.open("x", encoding="utf8", newline="\n") as h:
            print(json.dumps(data, indent=2, allow_nan=False), file=h)
    else:
        data = json.loads(ARCHIVE.read_bytes())
    print(summary(data))
