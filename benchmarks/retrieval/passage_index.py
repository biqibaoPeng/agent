"""Build the new E5 layout in a separate, resumable FiQA index. No query or qrel inputs."""

import argparse
import hashlib
import json
import time
from itertools import islice
from pathlib import Path

from benchmarks.retrieval.retrieval_corpus import ROOT, SCRATCH, read_corpus
from echomind.retrieval.encoders.e5 import E5Encoder
from echomind.retrieval.passages.layout import LAYOUT, layout_encoder, split_passage
from echomind.retrieval.storage import connect_chroma

INDEX = SCRATCH / f"fiqa-{LAYOUT}-prose-v1"
COUNT = 65439


def rows():
    for doc in read_corpus("fiqa"):
        chunks = split_passage(doc["text"].strip())
        for i, body in enumerate(chunks):
            yield (
                f"{doc['_id']}:{i}",
                body,
                {"title": doc["title"].strip(), "chunk_index": i, "total_chunks": len(chunks)},
            )


def identity():
    # Hash the complete, ordered mapping instead of trusting only the chunk count.
    manifest = hashlib.sha256()
    n = 0
    for row in rows():
        manifest.update(json.dumps(row, ensure_ascii=False).encode() + b"\n")
        n += 1
    if n != COUNT:
        raise ValueError("Incorrect passage layout")
    return dict(
        dataset="fiqa",
        chunks=n,
        layout=LAYOUT,
        sha256=manifest.hexdigest(),
        model_sha256=E5Encoder.model_sha,
    )


def write_index(store, encoder, source):
    """On resume, validate existing keys and contents before skipping their embeddings."""
    existing = store.count()
    done = 0
    start = time.perf_counter()
    while batch := list(islice(source, 512)):
        known = {}
        if existing:
            seen = store.get(ids=[r[0] for r in batch], include=["documents", "metadatas"])
            known = {
                k: (v, m)
                for k, v, m in zip(seen["ids"], seen["documents"], seen["metadatas"], strict=True)
            }
        if any(key in known and known[key] != (value, meta) for key, value, meta in batch):
            raise ValueError("Inconsistent persisted corpus chunk")
        pending = [r for r in batch if r[0] not in known]
        if pending:
            ids, docs, meta = zip(*pending, strict=True)
            store.upsert(
                ids=list(ids),
                documents=list(docs),
                metadatas=list(meta),
                embeddings=encoder(list(docs)),
            )
        done += len(batch)
        if done == 512 or done % 4096 == 0:
            print("fiqa", done, round(time.perf_counter() - start, 2), flush=True)
    if not done or store.count() != done:
        raise ValueError("Incomplete or mixed collection")


def build(directory, device):
    expected = identity()
    encoder = layout_encoder(E5Encoder(directory, device=device))
    INDEX.mkdir(exist_ok=True, parents=True)
    client = connect_chroma("", 0, INDEX)
    try:
        write_index(encoder.collection(client), encoder, rows())
    finally:
        client._system.stop()
    if not any(INDEX.glob("*/header.bin")):
        raise RuntimeError("Missing HNSW files")
    (INDEX / "complete.json").write_text(json.dumps(expected), encoding="utf8")
    print(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--e5-dir", type=Path, default=ROOT / "data/models/multilingual-e5-large-instruct"
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    build(args.e5_dir, args.device)
