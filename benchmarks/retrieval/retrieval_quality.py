"""Run both production retrieval profiles on the same corpus, with no generation."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from benchmarks.intent.intent_boundary_benchmark import file_hash, require
from benchmarks.intent.live_intent_benchmark import now, save
from benchmarks.retrieval import passage_index
from benchmarks.retrieval import rag_latency as prev
from benchmarks.retrieval import retrieval_development as dev
from benchmarks.retrieval.rag_latency import ARMS, MODELS, ROOT, K, base, catalog, v2, v4
from echomind.retrieval.catalog.products import ProductKnowledgeBase
from echomind.retrieval.encoders.e5 import E5Encoder
from echomind.retrieval.encoders.reranker import BgeReranker
from echomind.retrieval.passages.factory import open_passages
from echomind.retrieval.passages.layout import LAYOUT
from echomind.retrieval.storage import connect_chroma

ARCHIVE = prev.ARCHIVE.parent / "v6"
REFERENCES = {
    "ecom": "593b82a8392b5eaae9e3de11fe2399b22fa226b5910a633e51ad6dfef5da71a4",
    "fiqa": "2d533f3d22e1002119d5258fd328273151c17666008a2167201a316d7cdaab15",
}
ORDERS = (ARMS, ARMS[::-1])
DEV_SHA = "cc8dfe610c945aa24c62efe59bcb6ea7fded1846449ecbb4dc72cd48ded43928"
WINDOW_SHA = "b734c7655b53307fd00e15ffedf36adc1790f5e7e3861b3ed0ffac9d65603960"


def sources(name):
    files = ["benchmarks/retrieval/retrieval_quality.py"]
    files += (
        ["echomind/retrieval/catalog/recall.py", "echomind/retrieval/catalog/products.py"]
        if name == "ecom"
        else [
            "echomind/retrieval/passages/index.py",
            "echomind/retrieval/passages/layout.py",
            "echomind/retrieval/passages/factory.py",
            "benchmarks/retrieval/passage_index.py",
            "benchmarks/retrieval/retrieval_development.py",
        ]
    )
    return prev.sources() | {p: file_hash(ROOT / p) for p in files}


def reference(name, *, development=False):
    require(name in REFERENCES, "Unknown dataset")
    path = prev.ARCHIVE / f"{name}.json"
    require(file_hash(path) == REFERENCES[name], "V5 reference changed")
    data = json.loads(path.read_bytes())
    if development:
        require(name == "fiqa" and file_hash(dev.ARCHIVE) == DEV_SHA, "Wrong development corpus")
        split = json.loads(dev.ARCHIVE.read_bytes())
        data.update(rows=split["rows"], digest=split["digest"])
    return data


def metadata(ref, *, existing=False, development=False):
    name = ref["dataset"]
    require(name == "fiqa" or not (existing or development), "Passage option on product corpus")
    require(not (existing and development), "Use the development set for the new index")
    long_index = name == "fiqa" and not existing
    return {k: ref[k] for k in ("dataset", "digest", "k", "fusion", "encoder", "reranker")} | {
        "orders": [list(o) for o in ORDERS],
        "reference": DEV_SHA if development else REFERENCES[name],
        "split": "dev" if development else "test",
        "layout": "window" if long_index else "original",
        "passage_manifest": WINDOW_SHA if long_index else None,
    }


def validate(data, ref, *, partial=False):
    n = len(data["rows"])
    development = data["split"] == "dev"
    meta = metadata(
        ref,
        existing=data["dataset"] == "fiqa" and data["layout"] == "original",
        development=development,
    )
    require(all(data[k] == v for k, v in meta.items()), "Wrong corpus or model")
    require(
        n <= len(ref["rows"])
        and (partial or n == (500 if development else base.EXPECTED_ROWS[ref["dataset"]])),
        "Incomplete run",
    )
    require(data["device"] in {"cpu", "cuda"}, "Unknown device")
    if n:
        v2.timing(data["latency_us"], n)
    require(
        set(data["work"]) == set(ARMS) and all(len(v) == n for v in data["work"].values()),
        "Missing ranking counters",
    )
    for pos, (row, old) in enumerate(zip(data["rows"], ref["rows"][:n], strict=True)):
        require(
            len(row) == 3 and row[:2] == old[:2] and set(row[2]) == set(ARMS), "Changed judgments"
        )
        for arm, docs in row[2].items():
            windowed = arm == "after" and data["layout"] == "window"
            require(
                isinstance(docs, list)
                and len(docs) == len(set(docs)) <= K
                and all(isinstance(d, str) and d.isascii() and d.isdecimal() for d in docs),
                "Invalid top ten",
            )
            recalled, scored = data["work"][arm][pos]
            if windowed:
                require(
                    recalled <= 20 and (recalled < 2 or scored == recalled), "Invalid passage batch"
                )
            require(
                type(recalled) is int
                and type(scored) is int
                and 0 <= scored <= recalled <= (100 if data["dataset"] == "ecom" else 45)
                and bool(recalled) == bool(docs)
                and len(docs) <= recalled
                and (recalled < 2 and scored == 0 or recalled >= 2 and scored >= 1)
                and (
                    recalled < 2
                    or scored == recalled
                    or (data["dataset"] == "fiqa" and arm == "after")
                ),
                "Missing or invalid ranking work",
            )


def stats(rows):
    changes = base.transitions(rows, *ARMS)
    changes["mcnemar_p"] = v2.exact_mcnemar(changes["corrected"], changes["regressed"])
    return {
        "n": len(rows),
        "metrics": {a: base.score(rows, a, K) for a in ARMS},
        "changes": changes,
        "paired": v4.intervals(rows),
        "empty": {a: sum(not r[2][a] for r in rows) for a in ARMS},
        "recovered": sum(
            not p["before"] and bool(set(g).intersection(p["after"])) for _, g, p in rows
        ),
        "lost": sum(
            bool(set(g).intersection(p["before"])) and not set(g).intersection(p["after"])
            for _, g, p in rows
        ),
        "gained": sum(
            not set(g).intersection(p["before"]) and bool(set(g).intersection(p["after"]))
            for _, g, p in rows
        ),
    }


def timing(data):
    times = data["latency_us"]
    n = len(data["rows"])
    result = v2.timing(times, n)
    for arm in ARMS:
        counters = data["work"][arm]
        result[arm].update(
            mean_ms=round(sum(times[arm]) / (n * 1000), 3),
            mean_candidates=round(sum(r for r, _ in counters) / n, 3),
            mean_scored=round(sum(s for _, s in counters) / n, 3),
        )
    left, right = (np.array(times[a]) for a in ARMS)
    delta = right - left
    rng = np.random.default_rng(prev.SEED)
    means = np.concatenate([delta[rng.integers(n, size=(100, n))].mean(axis=1) for _ in range(100)])
    result["delta_mean_ms"] = round(float(delta.mean()) / 1000, 3)
    result["ci95_mean_ms"] = [round(float(v) / 1000, 3) for v in np.quantile(means, [0.025, 0.975])]
    result["faster"] = int((delta < 0).sum())
    return result


def summary(data, *, check_code=False, check_splits=False):
    name = data["dataset"]
    development = data["split"] == "dev"
    ref = reference(name, development=development)
    validate(data, ref)
    if check_splits:
        cases = dev.development() if development else base.questions(name)
        require(base.digest(cases) == ref["digest"], "Public split changed")
        if data["layout"] == "window":
            require(passage_index.identity()["sha256"] == WINDOW_SHA, "Changed layout")
    if check_code:
        require(data["code"] == sources(name), "Changed retrieval implementation")
    rows = data["rows"]
    result = {
        "full": stats(rows),
        "timing": timing(data),
        "same_top10": sum(r[2]["before"] == r[2]["after"] for r in rows),
    }
    if not development:
        result["same_as_archive"] = sum(
            row[2]["before"] == old[2]["after"] for row, old in zip(rows, ref["rows"], strict=True)
        )
        result["archived_scores"] = base.score(ref["rows"], "after", K)
    if name == "ecom":
        pilot = v4.pilot_ids(rows)
        result["held_out"] = stats([row for row in rows if row[0] not in pilot])
    return result


class ObservedSearch:
    """Observe the real public search method, including exceptions swallowed by its fallback."""

    def __init__(self, kb, model):
        self.kb = kb
        self.model = model
        self._recall = kb._recall
        self._rank = kb._rank
        kb._recall = self.recall
        kb._rank = self.rank
        kb.reranker = self

    def recall(self, query, k):
        hits, sources = self._recall(query, k)
        self.count = len(hits)
        return hits, sources

    def score(self, query, hits):
        require(self.scored == 0, "Multiple reranking passes")
        scores = self.model.score(query, hits)
        require(len(scores) == len(hits), "Incomplete scoring")
        self.scored = len(scores)
        return scores

    def rank(self, *args):
        hits = self._rank(*args)
        self.ranked = True
        return hits

    def run(self, query):
        self.count = self.scored = 0
        self.ranked = False
        start = time.perf_counter_ns()
        hits = self.kb.search(query, K)
        micros = (time.perf_counter_ns() - start) // 1000
        require(self.count < 2 or self.ranked and self.scored > 0, "Reranker fallback")
        return base.document_ids(hits, True), micros, [self.count, self.scored]


@contextmanager
def candidate(base_kb, meta, encoder, model):
    config = dict(fusion=meta["fusion"], encoder=encoder, reranker=model)
    if meta["layout"] == "original":
        if meta["dataset"] == "ecom":
            other = ProductKnowledgeBase(client=base_kb.client, **config)
        else:
            other = open_passages(quality=True, client=base_kb.client, **config)
        with closing(other):
            require(
                other.doc_count == base_kb.doc_count
                and other._collection.name == base_kb._collection.name,
                "Different index",
            )
            yield other
        return
    source = passage_index.INDEX
    identity = passage_index.identity()
    require(
        json.loads((source / "complete.json").read_bytes()) == identity
        and identity["sha256"] == WINDOW_SHA,
        "Wrong window index",
    )
    with tempfile.TemporaryDirectory(dir=source.parent, prefix="window-pair-") as temp:
        path = Path(temp) / "copy"
        shutil.copytree(source, path)
        client = connect_chroma("", 0, path)
        try:
            with closing(open_passages(quality=True, client=client, **config)) as other:
                require(
                    other.doc_count == passage_index.COUNT and other._collection.name == LAYOUT,
                    "Unexpected passage collection",
                )
                yield other
        finally:
            client._system.stop()


def measure(name, device, path, models, *, existing=False, development=False):
    import chromadb
    import torch

    require((ROOT / "docs").resolve() not in path.resolve().parents, "Use a scratch path")
    ref = reference(name, development=development)
    cases = dev.development() if development else base.questions(name)
    require(base.digest(cases) == ref["digest"], "Changed public split")
    meta = metadata(ref, existing=existing, development=development) | {
        "code": sources(name),
        "device": device,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "chroma": chromadb.__version__,
    }
    data = meta | {
        "started": now(),
        "rows": [],
        **{k: {a: [] for a in ARMS} for k in ("latency_us", "work")},
    }
    if path.exists():
        data = json.loads(path.read_bytes())
        require(all(data[k] == v for k, v in meta.items()), "Changed run")
        validate(data, ref, partial=True)
    rows = data["rows"]
    if len(rows) < len(cases):
        if name == "ecom":
            encoder = catalog.CatalogEncoder(models / catalog.ENCODER, device=device)
            model = catalog.CatalogReranker(models / catalog.RERANKER, device=device)
        else:
            encoder = E5Encoder(models / "multilingual-e5-large-instruct", device=device)
            model = BgeReranker(models / "bge-reranker-v2-m3", device=device)
        print("Opening paired index", name, flush=True)
        with (
            v2.open_index(name, meta["fusion"], encoder) as kb,
            candidate(kb, meta, encoder, model) as other,
        ):
            engines = {"before": ObservedSearch(kb, model), "after": ObservedSearch(other, model)}
            for order in ORDERS:
                for arm in order:
                    engines[arm].run("运动水壶" if name == "ecom" else "bank account fees")
            for i in range(len(rows), len(cases)):
                qid, query, gold = cases[i]
                pair = {}
                for arm in ORDERS[i % 2]:
                    ids, us, counters = engines[arm].run(query)
                    pair[arm] = ids
                    data["latency_us"][arm].append(us)
                    data["work"][arm].append(counters)
                rows.append([qid, gold, pair])
                if len(rows) % 20 == 0 or len(rows) == len(cases):
                    require(sources(name) == meta["code"], "Source changed during measurement")
                    data["updated"] = now()
                    save(path, data)
                    print(name, len(rows), v2.timing(data["latency_us"], len(rows)), flush=True)
    data["summary"] = summary(data, check_code=True)
    save(path, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", choices=REFERENCES)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument(
        "--existing",
        action="store_true",
        help="Also use the original FiQA index in the candidate arm",
    )
    layout.add_argument("--dev", action="store_true", help="Use the 500 FiQA development queries")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--check-splits", action="store_true")
    parser.add_argument("--check-code", action="store_true")
    args = parser.parse_args()
    if args.measure:
        if not args.report:
            parser.error("--measure needs --report")
        measure(
            args.measure,
            args.device,
            args.report,
            args.models,
            existing=args.existing,
            development=args.dev,
        )
    elif args.existing or args.dev:
        parser.error("Use --existing or --dev only with --measure fiqa")
    paths = (
        [args.report]
        if args.report
        else [ARCHIVE / f"{name}.json" for name in ("ecom", "fiqa", "fiqa_existing", "fiqa_dev")]
    )
    for path in paths:
        data = json.loads(path.read_bytes())
        result = summary(data, check_splits=args.check_splits, check_code=args.check_code)
        require(result == data["summary"], "Archived results disagree")
        print(data["dataset"], result)


if __name__ == "__main__":
    main()
