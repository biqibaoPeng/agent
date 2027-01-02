"""Pair actual KnowledgeBase.search calls, holding the collection, splits and grading fixed."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from contextlib import ExitStack, contextmanager
from math import comb
from pathlib import Path

import numpy as np

from benchmarks.retrieval import hybrid_benchmark as base
from benchmarks.retrieval.retrieval_corpus import index_path
from benchmarks.routing.audit_route_transfer import limit_embedding_threads
from echomind.retrieval.encoders.bge import BgeEncoder
from echomind.retrieval.knowledge_base import RANKERS, KnowledgeBase


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / (2**n))


ARCHIVE = Path(__file__).resolve().parents[2] / "docs/evidence/rag/v2"
PROFILES = {"ecom": "balanced", "fiqa": "semantic"}
ARMS = ("before", "sparse", "dense", "intermediate", "after")


def profile_stats(rows):
    metrics = {a: base.score(rows, a, 10) for a in ARMS}
    changes = base.transitions(rows, "before", "after")
    changes["mcnemar_p"] = exact_mcnemar(changes["corrected"], changes["regressed"])
    return dict(
        metrics=metrics, changes=changes, ndcg_paired=base.paired_ndcg(rows, 10, "before", "after")
    )


def verify(data, check_splits=False):
    name = data["dataset"]
    if name not in PROFILES or data["fusion"] != PROFILES[name]:
        raise ValueError("Unknown comparison")
    ref = json.loads((ARCHIVE.parent / (name + "_minilm.json")).read_bytes())
    base.verify(ref, check_splits=check_splits)
    rows = data["rows"]
    if data["digest"] != ref["queries_sha256"] or len(rows) != ref["count"] or data["k"] != 10:
        raise ValueError("Changed public cases")
    if (
        name == "ecom"
        and not data["model_sha256"]
        or name == "fiqa"
        and data["model_sha256"] is not None
    ):
        raise ValueError("Unexpected model")
    repeated = 0
    for row, (key, gold, legacy) in zip(rows, ref["rows"], strict=True):
        if row[:2] != [key, gold] or set(row[2]) != set(ARMS):
            raise ValueError("Changed order, judgments or arms")
        if not all(isinstance(x, str) and x for docs in row[2].values() for x in docs):
            raise ValueError("Invalid document ID")
        repeated += row[2]["before"] == legacy["proposed"]
    if data["matching_old_ranks"] != repeated or data["summary"] != profile_stats(rows):
        raise ValueError("Scores do not match ranks")
    if data["timing"] != timing(data["latency_us"], len(rows)):
        raise ValueError("Timing summary differs")
    return data["summary"]


def timing(times, n):
    if set(times) != {"before", "after"} or any(
        len(v) != n or not all(type(t) is int and t >= 0 for t in v) for v in times.values()
    ):
        raise ValueError("Missing timing observations")
    return {
        name: {f"p{p}_ms": round(float(np.percentile(v, p)) / 1000, 3) for p in [50, 95]}
        for name, v in times.items()
    }


class ObservedKB(KnowledgeBase):
    def candidate_sets(self, *args, **kwargs):
        result = super().candidate_sets(*args, **kwargs)
        (self.pool,) = result
        return result


@contextmanager
def open_index(name, fusion, encoder=None):
    source = index_path(name, False, encoder)
    info = json.loads((source / "complete.json").read_bytes())
    if (
        info["dataset"] != name
        or info["local"]
        or info["chunks"] != {"ecom": 100902, "fiqa": 115371}[name]
        or (encoder and info["model_sha256"] != encoder.model_sha)
    ):
        raise ValueError("Wrong index")
    with tempfile.TemporaryDirectory(dir=source.parent, prefix="paired-") as temp:
        path = Path(temp) / "index"
        shutil.copytree(source, path)
        kb = ObservedKB(chroma_path=path, local=False, encoder=encoder, fusion=fusion)
        try:
            if kb.doc_count != info["chunks"] or kb.calibrated_corpus():
                raise ValueError("Incomplete index or wrong routing")
            if fusion == "confidence":
                # Include the previous 256-token MiniLM padding cost in the control.
                from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

                kb._collection = kb.client.get_collection(
                    name="knowledge_base", embedding_function=ONNXMiniLM_L6_V2()
                )
            limit_embedding_threads(kb)
            yield kb
        finally:
            kb.close()
            kb.client._system.stop()


def raw_top10(values):
    return list(dict.fromkeys(k.rsplit(":", 1)[0] for k in list(values)[:10]))


def measure(name, bge_dir):
    if (name == "ecom") != (bge_dir is not None):
        raise ValueError("Provide --bge-dir only for EcomRetrieval")
    encoder = BgeEncoder(bge_dir) if bge_dir else None
    rows = []
    timings = {"before": [], "after": []}
    questions = base.questions(name)
    ref = json.loads((ARCHIVE.parent / (name + "_minilm.json")).read_bytes())
    base.verify(ref, check_splits=True)
    start = time.perf_counter()
    with ExitStack() as stack:
        stores = {
            "before": stack.enter_context(open_index(name, "confidence")),
            "after": stack.enter_context(open_index(name, PROFILES[name], encoder)),
        }
        # Same inputs, no tool cache. Alternate order and time only the application calls.
        for kb in stores.values():
            kb.search("物流时间" if encoder else "savings bank", 10)
        for i, (key, query, gold) in enumerate(questions):
            outputs = {}
            for arm in ("before", "after") if i % 2 == 0 else ("after", "before"):
                kb = stores[arm]
                t = time.perf_counter_ns()
                hits = kb.search(query, 10)
                timings[arm].append((time.perf_counter_ns() - t) // 1000)
                outputs[arm] = base.document_ids(hits, True)
            pool = stores["after"].pool
            outputs["sparse"] = raw_top10(pool.lexical)
            outputs["dense"] = raw_top10(pool.dense)
            # Chinese: new encoder with old prior. English: new prior with old terms.
            intermediate = (
                pool.rank(10) if encoder else stores["before"].pool.rank(10, RANKERS["semantic"])
            )
            outputs["intermediate"] = base.document_ids(intermediate, True)
            rows.append([key, gold, outputs])
            if (i + 1) % 100 == 0:
                print(name, i + 1, round(time.perf_counter() - start, 1), flush=True)
    return dict(
        dataset=name,
        k=10,
        fusion=PROFILES[name],
        model_sha256=encoder.model_sha if encoder else None,
        digest=base.digest(questions),
        summary=profile_stats(rows),
        timing=timing(timings, len(rows)),
        latency_us=timings,
        matching_old_ranks=sum(
            row[2]["before"] == old[2]["proposed"]
            for row, old in zip(rows, ref["rows"], strict=True)
        ),
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PROFILES)
    parser.add_argument("--bge-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-splits", action="store_true")
    args = parser.parse_args()
    if args.output:
        if not args.dataset or args.output.exists():
            parser.error("Supply a dataset and an unused output file")
        data = measure(args.dataset, args.bge_dir)
        verify(data, True)
        with args.output.open("x", encoding="utf8", newline="\n") as out:
            print(base.serialize(data), file=out)
        print(data["summary"], data["timing"], data["matching_old_ranks"])
    else:
        for name in [args.dataset] if args.dataset else PROFILES:
            data = json.loads((ARCHIVE / f"{name}_profiles.json").read_bytes())
            print(name, verify(data, args.check_splits), data["timing"], data["matching_old_ranks"])


if __name__ == "__main__":
    main()
