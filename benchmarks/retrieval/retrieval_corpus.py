"""Build isolated, resumable Chroma indexes from pinned public retrieval corpora.

No chat model, application database, provider settings or test labels are used for indexing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

from echomind.retrieval.knowledge_base import KnowledgeBase
from echomind.retrieval.storage import collection, connect_chroma

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "benchmarks"
SCRATCH = ROOT / "logs" / "rag_m4" / "indices"
ECOM = DATA / "research-v1"
FIQA = DATA / "fiqa.zip"
DIGESTS = {
    "corpus": "e4db38c8577794240eb1dcfca049d648b845fde6ae261d0c7200347f125e5fd6",
    "queries": "76714d9693b2dbe21f76fb861e7e690e92e7ae99eabd9c919ff15ec6f87b90fe",
    "labels": "de45bf6ecc224813abfb2125eeb178d69228116471fea11cc5590caf2462fcab",
    "fiqa.zip": "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
}


def checked(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[path.name]:
        raise ValueError(f"{path.name}: unexpected dataset version")
    return path


def read_corpus(dataset):
    if dataset == "ecom":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(checked(ECOM / "corpus")).iter_batches(batch_size=2048):
            yield from batch.to_pylist()
    elif dataset == "fiqa":
        with zipfile.ZipFile(checked(FIQA)) as z, z.open("fiqa/corpus.jsonl") as lines:
            for line in lines:
                yield json.loads(line)
    else:
        raise ValueError(dataset)


def read_queries(dataset, *, split="test"):
    if split != "test" and (dataset != "fiqa" or split != "dev"):
        raise ValueError("Unknown split")
    if dataset == "ecom":
        import pyarrow.parquet as pq

        queries = pq.read_table(checked(ECOM / "queries")).to_pylist()
        labels = pq.read_table(checked(ECOM / "labels")).to_pylist()
    elif dataset == "fiqa":
        with zipfile.ZipFile(checked(FIQA)) as z:
            queries = [json.loads(line) for line in z.open("fiqa/queries.jsonl")]
            labels = list(
                csv.DictReader(
                    io.StringIO(z.read(f"fiqa/qrels/{split}.tsv").decode()), delimiter="\t"
                )
            )
    else:
        raise ValueError(dataset)
    query_text = {str(row["_id"]): row["text"] for row in queries}
    relevant = defaultdict(set)
    for row in labels:
        if int(row["score"]) > 0:
            relevant[str(row["query-id"])].add(str(row["corpus-id"]))
    return [(k, query_text[k], sorted(ids)) for k, ids in relevant.items()]


def index_path(dataset, local, encoder=None):
    flavor = encoder.collection_name if encoder else ("ngram" if local else "minilm")
    return SCRATCH / f"{dataset}-{flavor}-chunks500-v2"


def cuda_encoder():
    """Optional build accelerator. Keep Chroma's tokenizer, model and pooling."""
    import onnxruntime as ort
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    encoder = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    encoder(["check cached model"])  # Prepare the same verified model as the CPU path.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    encoder.model = ort.InferenceSession(
        str(encoder.DOWNLOAD_PATH / encoder.EXTRACTED_FOLDER_NAME / "model.onnx"),
        sess_options=options,
        providers=[
            (
                "CUDAExecutionProvider",
                {"use_tf32": "0", "arena_extend_strategy": "kSameAsRequested"},
            ),
            "CPUExecutionProvider",
        ],
    )
    if "CUDAExecutionProvider" not in encoder.model.get_providers():
        raise RuntimeError("CUDA unavailable. Install onnxruntime-gpu or omit --cuda.")
    return encoder


def build(dataset, local, cuda=False, *, bge_dir=None, e5_dir=None, catalog_dir=None):
    custom = None
    if catalog_dir is not None:
        if local or dataset != "ecom" or bge_dir is not None or e5_dir is not None:
            raise ValueError("Use the catalog encoder with --neural on the product corpus")
        from echomind.retrieval.catalog.models import CatalogEncoder

        custom = CatalogEncoder(catalog_dir, device="cuda" if cuda else "cpu")
    if e5_dir is not None:
        if local or bge_dir is not None:
            raise ValueError("Use --neural with one encoder")
        from echomind.retrieval.encoders.e5 import E5Encoder

        custom = E5Encoder(e5_dir, device="cuda" if cuda else "cpu")
    if bge_dir is not None:
        if local or dataset != "ecom":
            raise ValueError("Use --neural --bge-dir with the Chinese corpus")
        from echomind.retrieval.encoders.bge import BgeEncoder

        custom = BgeEncoder(bge_dir, cuda=cuda)
    # Keep source IDs distinct even when two corpus entries contain the same text.
    # The public datasets have no titles. Corpus IDs must never become searchable titles.
    path = index_path(dataset, local, custom)
    path.mkdir(parents=True, exist_ok=True)
    if cuda and local:
        raise ValueError("--cuda requires --neural")
    encoder = custom or (cuda_encoder() if cuda else None)
    client = connect_chroma("", 0, path)
    chunks = custom.collection(client) if custom else collection(client, "knowledge_base", local)
    existing = chunks.count()
    start = time.perf_counter()
    batch = []
    documents = empty = count = 0

    def flush():
        nonlocal count
        if not batch:
            return
        ids = [key for key, _, _ in batch]
        seen = set(chunks.get(ids=ids, include=[])["ids"]) if existing else set()
        pending = [item for item in batch if item[0] not in seen]
        if pending:
            texts = [s for _, s, _ in pending]
            chunks.upsert(
                ids=[k for k, _, _ in pending],
                documents=texts,
                embeddings=encoder(texts) if encoder else None,
                metadatas=[meta for _, _, meta in pending],
            )
        count += len(batch)
        if count <= 512 or count % 4096 == 0:
            print(dataset, count, "chunks", round(time.perf_counter() - start, 2), "s", flush=True)
        batch.clear()

    for doc in read_corpus(dataset):
        documents += 1
        parts = KnowledgeBase._chunk_text(doc["text"].strip())
        empty += not parts
        for idx, text in enumerate(parts):
            key = f"{doc['_id']}:{idx}"
            meta = {"title": doc["title"].strip(), "chunk_index": idx, "total_chunks": len(parts)}
            batch.append((key, text, meta))
            if len(batch) >= (512 if custom else 256):
                flush()
    flush()
    if not count or count != chunks.count():
        raise RuntimeError("inconsistent benchmark index")
    if count >= 1000 and not any(path.glob("*/header.bin")):
        raise RuntimeError("Missing persisted HNSW files. Try an ASCII storage path.")
    info = dict(dataset=dataset, local=local, documents=documents, chunks=count, empty=empty)
    if custom:
        info["model_sha256"] = custom.model_sha
    (path / "complete.json").write_text(json.dumps(info), encoding="utf-8")
    print(info, round(time.perf_counter() - start, 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["ecom", "fiqa"])
    parser.add_argument("--neural", action="store_true", help="Use Chroma's MiniLM embedding")
    parser.add_argument("--cuda", action="store_true", help="Optional CUDA indexing")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--bge-dir", type=Path, help="Exported BGE model for EcomRetrieval")
    group.add_argument("--e5-dir", type=Path, help="Pinned E5-instruct model")
    group.add_argument("--catalog-dir", type=Path, help="Pinned Chinese product encoder")
    args = parser.parse_args()
    build(
        args.dataset,
        not args.neural,
        args.cuda,
        bge_dir=args.bge_dir,
        e5_dir=args.e5_dir,
        catalog_dir=args.catalog_dir,
    )
