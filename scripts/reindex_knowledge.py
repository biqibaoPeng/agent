"""Copy a paused knowledge collection to a new encoder index, preserving evidence IDs."""

import argparse
from pathlib import Path

from echomind.retrieval.encoders.bge import BgeEncoder, ensure_copied, is_knowledge
from echomind.retrieval.storage import connect_chroma


def migrate(source, target):
    if (
        not is_knowledge(source.name)
        or target.name == "knowledge_base"
        or not is_knowledge(target.name)
        or source.name == target.name
    ):
        raise ValueError("Use distinct knowledge collections")
    count = source.count()
    if count == 0:
        raise ValueError("Empty migration source")
    copied = 0
    for offset in range(0, count, 128):
        batch = source.get(offset=offset, limit=128, include=["documents", "metadatas"])
        records = dict(
            zip(batch["ids"], zip(batch["documents"], batch["metadatas"], strict=True), strict=True)
        )
        present = target.get(ids=list(records), include=["documents", "metadatas"])
        for key, text, meta in zip(
            present["ids"], present["documents"], present["metadatas"], strict=True
        ):
            if records.pop(key) != (text, meta):
                raise ValueError("Conflicting knowledge content. Nothing was overwritten.")
        if records:
            texts, metadata = zip(*records.values(), strict=True)
            target.add(ids=list(records), documents=list(texts), metadatas=list(metadata))
            copied += len(records)
    if count != source.count():
        raise RuntimeError("Pause ingestion and retry")
    ensure_copied(source, target)
    return {"total": count, "added": copied, "reused": count - copied}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--chroma-dir", type=Path)
    location.add_argument("--host")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--source", default="knowledge_base")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--bge-dir", type=Path)
    model.add_argument("--e5-dir", type=Path)
    model.add_argument("--catalog-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not is_knowledge(args.source):
        parser.error("Expected a knowledge collection, never a memory collection")
    if not args.host and (
        not args.chroma_dir or not (args.chroma_dir / "chroma.sqlite3").is_file()
    ):
        parser.error("Use the existing Chroma data directory")
    if args.catalog_dir:
        from echomind.retrieval.catalog.models import CatalogEncoder

        encoder = CatalogEncoder(args.catalog_dir, device=args.device)
    elif args.e5_dir:
        from echomind.retrieval.encoders.e5 import E5Encoder

        encoder = E5Encoder(args.e5_dir, device=args.device)
    else:
        encoder = BgeEncoder(args.bge_dir, cuda=args.device == "cuda")
    client = connect_chroma(args.host, args.port, args.chroma_dir)
    try:
        source = client.get_collection(name=args.source, embedding_function=None)
        target = encoder.collection(client)
        print(target.name, migrate(source, target))
    finally:
        client._system.stop()


if __name__ == "__main__":
    main()
