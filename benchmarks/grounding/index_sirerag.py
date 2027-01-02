"""Freeze pre-extension, label-free candidates from EchoMind's normal hybrid search."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import chromadb

from benchmarks.grounding import sirerag_reference as reference
from benchmarks.memory.memory_reference import require, save, sha
from benchmarks.routing.audit_route_transfer import limit_embedding_threads
from benchmarks.shipping.tau_shipping_benchmark import experiment_digest, isolated_chroma
from echomind.config import ROOT
from echomind.lexicon import query_terms
from echomind.retrieval.knowledge_base import KnowledgeBase

CACHE = ROOT / "data/benchmarks/relations"
LIMIT = 5


def chunks(docs):
    """Index identities and spans, including the existing 500-character chunk boundary."""
    rows = {}
    for d in docs:
        title = d["title"].strip()
        for n, body in enumerate(KnowledgeBase._chunk_text(d["text"].strip())):
            key = sha(json.dumps([title, n, body], ensure_ascii=False))
            rows[key] = {"id": key, "title": title, "content": body, "chunk": n}
    return rows


def build(articles, queries):
    import importlib.metadata

    class PublicLibrary(KnowledgeBase):
        def _load_default_docs(self):
            limit_embedding_threads(self)
            # Corpus order can encode the order of evaluation tasks.
            texts = sorted(articles, key=lambda r: sha(r["title"]))
            for i in range(0, len(texts), 512):
                self.add_documents(
                    [dict(title=d["title"], content=d["text"]) for d in texts[i : i + 512]]
                )
                print("articles", min(i + 512, len(texts)), flush=True)

    clock = time.monotonic()
    keys = chunks(articles)
    rows = []
    with isolated_chroma() as db:
        kb = PublicLibrary(client=db)
        try:
            require(kb.doc_count == len(keys) and not kb.calibrated_corpus(), "Unclean index")
            encoder = kb._collection._embedding_function
            root = encoder.DOWNLOAD_PATH / encoder.EXTRACTED_FOLDER_NAME
            hashes = {}
            for name in ("tokenizer.json", "model.onnx"):
                with (root / name).open("rb") as file:
                    hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
            indexed = time.monotonic()
            for i, question in enumerate(queries):
                query = question.strip()
                (pool,) = kb.candidate_sets(query, LIMIT, [query_terms(query)])
                # Same depth, lexical index and fusion as kb.search(query, 5).
                # Retain the tail for a distinct-title control and later ablations.
                ranked = pool.rank(len(pool.documents))
                require(
                    all(keys[v["id"]] == {k: v[k] for k in keys[v["id"]]} for v in ranked),
                    "Unknown chunk",
                )
                rows.append(
                    {"key": sha(question)[:20], "items": [[v["id"], v["score"]] for v in ranked]}
                )
                if (i + 1) % 100 == 0:
                    print("queries", i + 1, flush=True)
        finally:
            kb.close()
    return dict(
        code=experiment_digest(),
        driver=sha(Path(__file__).read_text(encoding="utf8")),
        corpus=reference.FILES["2wikimultihopqa_corpus.json"],
        encoder=hashes,
        onnxruntime=importlib.metadata.version("onnxruntime"),
        chroma=chromadb.__version__,
        chunks=len(keys),
        k=LIMIT,
        index_ms=round((indexed - clock) * 1000),
        query_ms=round((time.monotonic() - indexed) * 1000),
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, default=CACHE / "baseline.json")
    args = parser.parse_args()
    require(not args.output.exists(), "Use a new output path")
    for name in reference.FILES:
        reference.checked(name, fetch=args.fetch)
    articles, facts = reference.corpus()
    summary = reference.group_summary(facts)
    print("official", summary, flush=True)
    report = build(articles, [r["question"] for r in reference.questions()])
    report["reference"] = summary
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, report)
    print("done", report["chunks"], len(report["rows"]))


if __name__ == "__main__":
    main()
