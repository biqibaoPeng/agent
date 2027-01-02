"""Reproduce the English corpus prior selection on the 500 FiQA development topics."""

import argparse
import json
from functools import partial
from pathlib import Path

from benchmarks.retrieval.hybrid_benchmark import digest, document_ids, score, serialize
from benchmarks.retrieval.retrieval_corpus import read_queries
from benchmarks.retrieval.retrieval_profiles import open_index
from echomind.lexicon import content_terms, query_terms
from echomind.retrieval.fusion import confidence

PRIORS = (0.15, 0.25, 0.35, 0.5, 0.65, 0.75)
TERMS = ("all", "content")
DEVELOPMENT_SHA = "086157e6f1ff075ee54c94d7ef1ab79237191100ba1995319dbb1b2744c7800d"
ARCHIVE = Path(__file__).resolve().parents[2] / "docs/evidence/rag/v2/fiqa_development.json"


def development():
    cases = read_queries("fiqa", split="dev")
    test_ids = {key for key, _, _ in read_queries("fiqa")}
    if any(k in test_ids for k, _, _ in cases) or digest(cases) != DEVELOPMENT_SHA:
        raise ValueError("Changed or overlapping splits")
    return cases


def summarize(rows):
    return {
        f"{mode}_{weight}": score(rows, f"{mode}_{weight}", 10)
        for mode in TERMS
        for weight in PRIORS
    }


def measure():
    rows = []
    cases = development()
    with open_index("fiqa", "confidence") as kb:
        for key, query, gold in cases:
            text = query.strip()
            tokens = query_terms(text)
            pools = kb.candidate_sets(text, 10, [tokens, content_terms(tokens)])
            arms = {}
            for mode, pool in zip(TERMS, pools, strict=True):
                for weight in PRIORS:
                    rank = partial(confidence, lexical_prior=weight)
                    arms[f"{mode}_{weight}"] = document_ids(pool.rank(10, rank), True)
            rows.append([key, gold, arms])
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    return dict(digest=digest(cases), metrics=summarize(rows), rows=rows)


def verify(data, check_splits=False):
    rows = data["rows"]
    if (
        len(rows) != 500
        or len({r[0] for r in rows}) != 500
        or data["digest"] != DEVELOPMENT_SHA
        or data["metrics"] != summarize(rows)
        or any(not gold or set(outputs) != set(data["metrics"]) for _, gold, outputs in rows)
    ):
        raise ValueError("Unreconciled development rows")
    if check_splits and [(k, gold) for k, gold, _ in rows] != [
        (k, gold) for k, _, gold in development()
    ]:
        raise ValueError("Mismatched original cases")
    return data["metrics"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-splits", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        if args.output.exists():
            parser.error("Select a new output file")
        result = measure()
        verify(result, True)
        with args.output.open("x", encoding="utf8", newline="\n") as f:
            print(serialize(result), file=f)
    else:
        result = json.loads(ARCHIVE.read_bytes())
    print(verify(result, args.check_splits))
