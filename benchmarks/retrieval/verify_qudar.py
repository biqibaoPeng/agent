"""Check EchoMind's fusion math against the pinned QuDAR authors' implementation.

Only this optional offline comparison reads the upstream checkout. Production
code has no dependency on its source tree or on a second chat model.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from echomind.lexicon import lexical_terms
from echomind.retrieval.fusion import combine, margin_weights, normalized
from echomind.retrieval.keyword import KeywordIndex
from echomind.retrieval.storage import LocalEmbedding

REVISION = "0702721e82799d0489850d3f94ac787da43436ad"
SOURCES = {
    "results": "5415ae088b3ad0f6bae1ba2d56f54747a3d2184366dd94eed20b68395a2cecff",
    "fusion": "05c715df0d608b27545b35c6b48017ea4152b78b3d1ad42185e1ebd40e42f31d",
}
SAMPLES = ("fiqa", "scidocs", "climate-fever", "hotpotqa")


def reference(root, name):
    path = root / "src" / "qudar" / f"{name}.py"
    source = path.read_text(encoding="utf-8").encode()
    if hashlib.sha256(source).hexdigest() != SOURCES[name]:
        raise ValueError(f"Unexpected {name}.py. Please check out QuDAR at {REVISION}.")
    spec = importlib.util.spec_from_file_location(f"qudar_reference_{name}", path)
    module = importlib.util.module_from_spec(spec)
    # Execute only the bytes just verified, independent of installed packages or bytecode caches.
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def sample_channels(folder, dataset):
    """Original/expanded text from the authors. Our FTS5 and n-gram scores."""
    base = folder / dataset
    docs = [json.loads(s) for s in (base / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    queries = (base / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    expansions = json.loads(
        (folder / f"expanded_queries_{dataset}_expansion.json").read_text(encoding="utf-8")
    )
    index = KeywordIndex()
    try:
        index.add((doc["_id"], doc["title"], doc["text"]) for doc in docs)
        embed = LocalEmbedding()
        matrix = np.asarray(embed([doc["text"] for doc in docs]))
        for line in queries:
            query = json.loads(line)
            channels = []
            for text in (query["text"], expansions[query["_id"]]):
                channels.append(index.search(lexical_terms(text), 10))
                scores = matrix @ embed([text])[0]
                order = np.argsort(-scores, kind="stable")[:10]
                channels.append({docs[i]["_id"]: float(scores[i]) for i in order})
            yield channels
    finally:
        index.close()


def fixtures(n=256):
    """Include empty lists, ties, singletons, negative scores and overlapping IDs."""
    yield [{}, {}, {}, {}]
    yield [{"a": 2.0}, {"a": -1.0, "b": -1.0}, {}, {"b": 0.0, "a": -3.0}]
    rng = np.random.default_rng(3501)
    for _ in range(n):
        channels = []
        for _ in range(4):
            size = rng.integers(0, 31)
            keys = rng.choice(50, size, replace=False)
            values = np.sort(rng.standard_normal(size))[::-1]
            channels.append({str(k): float(v) for k, v in zip(keys, values, strict=True)})
        yield channels


def check(root):
    results, fusion = (reference(root, name) for name in ("results", "fusion"))
    archived = [
        rows for name in SAMPLES for rows in sample_channels(root / "data" / "samples", name)
    ]
    examples = archived + list(fixtures())
    ids = [str(i) for i in range(len(examples))]
    inputs = [
        [(list(ch), np.array(list(ch.values()), dtype=float)) for ch in column]
        for column in zip(*examples, strict=True)
    ]
    original = results.build_retrieval_result(ids, *inputs)
    upstream, metadata = fusion.build_confidence_run(original, topk=10, tau=2.0)
    errors = []
    for qid, raw in zip(ids, examples, strict=True):
        channels = [normalized(ch) for ch in raw]
        weights = margin_weights(channels)
        actual = combine(channels, weights)
        if actual.keys() != upstream[qid].keys():
            raise ValueError(f"inconsistent document IDs for {qid}")
        for key, weight in zip(("w_OS", "w_OD", "w_ES", "w_ED"), weights, strict=True):
            errors.append(abs(metadata[qid][key] - weight))
        errors.extend(abs(upstream[qid][k] - v) for k, v in actual.items())
    if not np.isfinite(errors).all() or max(errors) > 1e-12:
        raise ValueError("reference mismatch")
    return {
        "revision": REVISION,
        "sample_queries": len(archived),
        "synthetic_cases": len(examples) - len(archived),
        "values_compared": len(errors),
        "max_absolute_error": max(errors),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/benchmarks/qudar-reference"))
    args = parser.parse_args()
    print(json.dumps(check(args.root), indent=2))
