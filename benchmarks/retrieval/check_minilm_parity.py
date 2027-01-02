"""Compare fixed and dynamic padding using the same cached MiniLM weights, with no API."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from benchmarks.intent.intent_boundary_benchmark import ORDER, split
from benchmarks.retrieval.hybrid_benchmark import INTERNAL, questions
from benchmarks.routing.audit_route_transfer import configure_encoder
from echomind.retrieval.encoders.compact_minilm import CompactMiniLM


def measure(base, test, queries):
    times = [[], []]
    delta = []
    similarities = []
    identical = 0
    for i, q in enumerate(queries):
        out = {}
        for j in (i % 2, 1 - i % 2):
            started = time.perf_counter()
            out[j] = (base, test)[j]([q])[0]
            times[j].append((time.perf_counter() - started) * 1000)
        delta.append(float(np.max(np.abs(out[0] - out[1]))))
        similarities.append(float(np.dot(out[0], out[1])))
        identical += int(np.array_equal(out[0], out[1]))
    return dict(
        total=len(queries),
        identical=identical,
        max_abs=max(delta),
        min_cos=min(similarities),
        median_ms=[float(np.median(t)) for t in times],
        p95_ms=[float(np.percentile(t, 95)) for t in times],
    )


def run():
    base = ONNXMiniLM_L6_V2()
    if not (base.DOWNLOAD_PATH / base.EXTRACTED_FOLDER_NAME / "model.onnx").is_file():
        raise ValueError("A cached Chroma MiniLM model is required")
    configure_encoder(SimpleNamespace(_embedding_function=base))
    test = CompactMiniLM()
    test.model = base.model
    examples = {name: [row[1] for row in questions(name)] for name in (*INTERNAL, "ecom", "fiqa")}
    examples["intents"] = [q.message for name in ORDER for q in split(name)]
    examples["other"] = [
        "",
        "退款",
        "a\u0301",
        "😀",
        "   ",
        "测" + "试" * 640,
        "what if " + "term " * 300,
    ]
    for block in [["短", "This is not short at all"], ["你好"] * 32]:
        np.testing.assert_array_equal(base(block), test(block))
    report = {}
    for label, queries in examples.items():
        report[label] = measure(base, test, queries)
        print(label, report[label], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select an unused output file")
    result = run()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    if any(r["max_abs"] > 1e-5 or r["min_cos"] < 0.99999 for r in result.values()):
        raise SystemExit("Embedding drift exceeded tolerance")
