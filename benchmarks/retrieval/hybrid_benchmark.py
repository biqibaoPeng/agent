"""Paired ranking evaluation on the project's two retrieval channels. No LLM calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import chromadb
import numpy as np

from benchmarks.retrieval.retrieval_corpus import index_path, read_queries
from echomind.evaluation.retrieval import CASES, CHALLENGES, DATASET_PATH, load_dataset
from echomind.lexicon import lexical_terms, query_terms
from echomind.retrieval.fusion import combine, confidence, margin_weights, normalized, rrf
from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.retrieval.storage import connect_chroma

INTERNAL = ("smoke", "challenge", "regression", "boundary")
DATASETS = (*INTERNAL, "ecom", "fiqa")
ARMS = ("baseline", "terms_only", "margin_only", "fixed", "proposed")
EXPECTED_ROWS = {
    "smoke": 23,
    "challenge": 14,
    "regression": 340,
    "boundary": 48,
    "ecom": 1000,
    "fiqa": 648,
}


def margin_only(lexical, dense):
    """Paper's score normalization and margins, applied to just two original lists."""
    channels = [normalized(lexical), normalized(dense)]
    return combine(channels, margin_weights(channels))


def fixed(lexical, dense):
    return confidence(lexical, dense, adaptive=False)


def questions(name):
    if name not in INTERNAL:
        return read_queries(name)
    cases = {"smoke": CASES, "challenge": CHALLENGES}.get(name)
    if name == "boundary":
        cases = load_dataset(DATASET_PATH.with_name("retrieval_boundary.json"))
    elif cases is None:
        cases = load_dataset()
    return [(str(i), q, [t] if t else []) for i, (q, t) in enumerate(cases, 1)]


def compare(kb, text, top_k):
    text = text.strip()
    raw, enhanced = lexical_terms(text), query_terms(text)
    pools = kb.candidate_sets(text, top_k, [raw] if raw == enhanced else [raw, enhanced])
    original, updated = pools[0], pools[-1]
    return {
        "baseline": original.rank(top_k, rrf),
        "terms_only": updated.rank(top_k, rrf),
        "margin_only": original.rank(top_k, margin_only),
        "fixed": updated.rank(top_k, fixed),
        "proposed": updated.rank(top_k, confidence),
    }


def document_ids(hits, public):
    # A second chunk from an already retrieved source cannot count as a new positive.
    ids = [h["id"].rsplit(":", 1)[0] if public else h["title"] for h in hits]
    return list(dict.fromkeys(ids))


def ndcg_at(ranks, relevant_count, k):
    ideal = sum(1 / math.log2(i + 2) for i in range(min(relevant_count, k)))
    return sum(1 / math.log2(i + 1) for i in ranks if i <= k) / ideal


def score(rows, name, k):
    if not rows:
        raise ValueError("no cases")
    hits = reciprocal = ndcg = recall = empty = answered = 0
    for _, expected, predictions in rows:
        order = predictions[name]
        if not isinstance(order, list) or len(order) != len(set(order)) or len(order) > k:
            raise ValueError("duplicate or excess results")
        if not expected:
            empty += not order
            continue
        answered += 1
        ranks = [i for i, item in enumerate(order, 1) if item in expected]
        hits += 1 in ranks
        reciprocal += 1 / ranks[0] if ranks else 0
        recall += len(ranks) / len(expected)
        ndcg += ndcg_at(ranks, len(expected), k)

    def average(value):
        return round(value / answered, 8) if answered else None

    return {
        "answerable": answered,
        "hit@1": average(hits),
        f"recall@{k}": average(recall),
        f"mrr@{k}": average(reciprocal),
        f"ndcg@{k}": average(ndcg),
        "out_of_scope": len(rows) - answered,
        "rejected": empty,
    }


def transitions(rows, left, right):
    """Count changed top-1 correctness on the same answerable queries."""
    wins = losses = 0
    for _, expected, predictions in rows:
        if not expected:
            continue
        before = any(doc in expected for doc in predictions[left][:1])
        after = any(doc in expected for doc in predictions[right][:1])
        wins += not before and after
        losses += before and not after
    return {"corrected": wins, "regressed": losses}


def paired_ndcg(rows, k, left, right):
    """Query-paired percentile interval. Do not use on template paraphrases."""
    differences = []
    for _, gold, outputs in rows:
        if not gold:
            continue
        before, after = (
            ndcg_at([i for i, key in enumerate(outputs[arm], 1) if key in gold], len(gold), k)
            for arm in (left, right)
        )
        differences.append(after - before)
    if not differences:
        raise ValueError("need answerable questions")
    rng = np.random.default_rng(20261226)
    values = np.asarray(differences)
    # Bound temporary memory even for larger benchmarks.
    means = np.concatenate(
        [rng.choice(values, size=(100, len(values))).mean(axis=1) for _ in range(100)]
    )
    lower, upper = np.quantile(means, [0.025, 0.975])
    return {
        "delta": round(float(values.mean()), 8),
        "ci95": [round(float(lower), 8), round(float(upper), 8)],
    }


def summarize(rows, k):
    result = {
        "metrics": {arm: score(rows, arm, k) for arm in ARMS},
        "top1_changes": {
            arm: transitions(rows, arm, "proposed") for arm in ARMS if arm != "proposed"
        },
    }
    if k == 10:
        result["ndcg_paired"] = {
            "proposed_minus_baseline": paired_ndcg(rows, k, "baseline", "proposed"),
            "proposed_minus_fixed": paired_ndcg(rows, k, "fixed", "proposed"),
            "fixed_minus_baseline": paired_ndcg(rows, k, "baseline", "fixed"),
        }
    return result


def digest(cases):
    return hashlib.sha256(json.dumps(cases, ensure_ascii=False).encode()).hexdigest()


def serialize(report):
    """Use readable summaries and one row per line, without saving query text."""
    header = {k: v for k, v in report.items() if k != "rows"}
    summary = json.dumps(header, ensure_ascii=False, indent=2)
    rows = [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in report["rows"]]
    return summary[:-2] + ',\n  "rows": [\n    ' + ",\n    ".join(rows) + "\n  ]\n}"


def measure(kb, name, info):
    public = name not in INTERNAL
    k = 10 if public else 3
    cases = questions(name)
    rows = []
    for qid, text, gold in cases:
        choices = compare(kb, text, k)
        predictions = {arm: document_ids(items, public) for arm, items in choices.items()}
        rows.append([qid, gold, predictions])
        if public and len(rows) % 100 == 0:
            print(name, len(rows), "/", len(cases), flush=True)
    return {
        "dataset": name,
        "index": info,
        "k": k,
        "queries_sha256": digest(cases),
        "count": len(rows),
        **summarize(rows, k),
        "rows": rows,
    }


def verify(report, *, check_splits=False):
    name, rows, k = report["dataset"], report["rows"], report["k"]
    if name not in DATASETS or k != (3 if name in INTERNAL else 10):
        raise ValueError("unexpected dataset or cutoff")
    if not (report["count"] == len(rows) == len({row[0] for row in rows}) == EXPECTED_ROWS[name]):
        raise ValueError("duplicate or missing queries")
    if any(set(scores) != set(ARMS) for _, _, scores in rows):
        raise ValueError("missing strategies")
    if any(not isinstance(gold, list) or len(gold) != len(set(gold)) for _, gold, _ in rows):
        raise ValueError("invalid gold labels")
    if name not in INTERNAL and any(not gold for _, gold, _ in rows):
        raise ValueError("unlabeled public query")
    if name in INTERNAL and report["index"]["dataset"] != "support":
        raise ValueError("wrong support index")
    if name not in INTERNAL and report["index"]["dataset"] != name:
        raise ValueError("wrong public index")
    if check_splits:
        cases = questions(name)
        if digest(cases) != report["queries_sha256"] or [(qid, gold) for qid, _, gold in cases] != [
            (qid, gold) for qid, gold, _ in rows
        ]:
            raise ValueError("dataset changed")
    for key, expected in summarize(rows, k).items():
        if report[key] != expected:
            raise ValueError(f"inconsistent {key}")


def run(names, local, directory):
    for name in names:
        if name in INTERNAL:
            client = chromadb.EphemeralClient(
                settings=chromadb.Settings(anonymized_telemetry=False)
            )
            info = {"local": local, "dataset": "support"}
        else:
            path = index_path(name, local)
            info = json.loads((path / "complete.json").read_text(encoding="utf-8"))
            if info["dataset"] != name or info["local"] != local:
                raise ValueError("inconsistent index settings")
            if not (path / "chroma.sqlite3").is_file() or not any(path.glob("*/header.bin")):
                raise ValueError("missing persisted benchmark index")
            client = connect_chroma("", 0, path)
            collection_name = "knowledge_base_ngram_v1" if local else "knowledge_base"
            if client.get_collection(collection_name).count() != info["chunks"]:
                raise ValueError("incomplete benchmark index")
        print(f"Opening {name} index", flush=True)
        kb = KnowledgeBase(client=client, local=local)
        try:
            if kb.doc_count != info.get("chunks", 6):
                raise ValueError("wrong index size")
            report = measure(kb, name, info)
            verify(report, check_splits=True)
            directory.mkdir(exist_ok=True, parents=True)
            target = directory / f"{name}_{'ngram' if local else 'minilm'}.json"
            target.write_text(serialize(report) + "\n", encoding="utf-8")
            print(name, report["metrics"]["baseline"], report["metrics"]["proposed"], flush=True)
            if "ndcg_paired" in report:
                print(report["ndcg_paired"], flush=True)
        finally:
            kb.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=INTERNAL)
    parser.add_argument("--neural", action="store_true")
    parser.add_argument("--directory", type=Path, default=Path("logs/rag_m4/results"))
    parser.add_argument("--verify", action="store_true", help="Only recompute saved metrics")
    parser.add_argument(
        "--check-splits", action="store_true", help="Check the original queries too"
    )
    args = parser.parse_args()
    if args.verify:
        for name in args.dataset:
            path = args.directory / f"{name}_{'minilm' if args.neural else 'ngram'}.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            if report["dataset"] != name or report["index"]["local"] == args.neural:
                raise ValueError("wrong report")
            verify(report, check_splits=args.check_splits)
            print(name, report["metrics"]["baseline"], report["metrics"]["proposed"])
    else:
        run(args.dataset, not args.neural, args.directory)


if __name__ == "__main__":
    main()
