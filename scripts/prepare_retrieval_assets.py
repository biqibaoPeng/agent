"""Check pinned public files locally. Only --fetch downloads missing assets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx

from benchmarks.intent.intent_consensus import ARCHIVE, BANK, BITEXT_SHA
from benchmarks.retrieval.retrieval_corpus import DIGESTS
from echomind.retrieval.catalog import models as knowledge_catalog
from echomind.retrieval.encoders import e5 as knowledge_e5
from echomind.retrieval.encoders.reranker import FILES, REVISION
from scripts.export_knowledge_encoder import EXPECTED, SOURCE

ROOT = Path(__file__).resolve().parents[1] / "data"
PUBLIC = "https://huggingface.co/datasets/"
ECOM = PUBLIC + "mteb/EcomRetrieval/resolve/94a400f33e9951f2fa474c1527e29f6a99f7cfe4/"
BITEXT = (
    PUBLIC + "bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/"
    "430d1a89bd93bd1fa23c16f29dd53e73f0087443/"
    "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
FIQA = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
FINEEC = (
    "https://raw.githubusercontent.com/Liangchenrui/FineEC-10/"
    "352079069bb49ca27f97cde99ef6a1f27de1320b/data/"
)
FINEEC_SHA = {
    "train.jsonl": "099ea73099ad097c129e6b222ffff2655ddb64d47be5e58de3f37ba90304aec8",
    "test.jsonl": "bc4e8c4eae11b5794f6d72ed0d53155bb14874d49caceaa2a5b9ebe376181cec",
}


def model_files(name, revision, hashes, *, owner="BAAI"):
    for filename, sha in hashes.items():
        yield (
            f"models/{name}/{filename}",
            f"https://huggingface.co/{owner}/{name}/resolve/{revision}/{filename}",
            sha,
        )


ASSETS = {
    "fineec": [
        (f"benchmarks/FineEC-10/data/{name}", FINEEC + name, sha)
        for name, sha in FINEEC_SHA.items()
    ],
    "catalog": [
        (
            f"models/{name}/{filename}",
            f"https://modelscope.cn/api/v1/models/damo/{name}/repo"
            f"?Revision={knowledge_catalog.REVISIONS[name]}&FilePath={filename}",
            sha,
        )
        for name, files in knowledge_catalog.FILES.items()
        for filename, sha in files.items()
    ],
    "bitext": [("benchmarks/bitext-v11.csv", BITEXT, BITEXT_SHA)],
    "fiqa": [("benchmarks/fiqa.zip", FIQA, DIGESTS["fiqa.zip"])],
    "ecom": [
        (
            f"benchmarks/research-v1/{key}",
            ECOM + f"{folder}/dev-00000-of-00001.parquet",
            DIGESTS[key],
        )
        for key, folder in (("corpus", "corpus"), ("queries", "queries"), ("labels", "data"))
    ],
    "encoder": list(model_files("bge-small-zh-v1.5", SOURCE, EXPECTED)),
    "e5": list(
        model_files(
            "multilingual-e5-large-instruct",
            knowledge_e5.REVISION,
            knowledge_e5.FILES,
            owner="intfloat",
        )
    ),
    "reranker": list(model_files("bge-reranker-v2-m3", REVISION, FILES)),
}


def publish(path, blocks, expected):
    """Create the file in its destination directory so it inherits the mount's permissions."""
    path.parent.mkdir(exist_ok=True, parents=True)
    staging = path.with_name(f".{path.name}.{uuid4().hex}.part")
    digest = hashlib.sha256()
    # Open exclusively before registering cleanup. Do not remove a concurrent file.
    stream = staging.open("xb")
    try:
        with stream:
            for block in blocks:
                if stream.tell() + len(block) > 3 * 1024**3:
                    raise ValueError("Unexpected download size")
                digest.update(block)
                stream.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Wrong checksum for {path.name}")
        # Atomic and non-replacing, even if another fetch finishes first.
        os.link(staging, path)
    finally:
        staging.unlink()


def prepare(path, url, expected, *, fetch):
    if path.exists():
        # A Windows Git checkout may contain CRLF in the two public JSONL files.
        # Normalize those line endings only. Model and corpus bytes remain pinned.
        if FINEEC_SHA.get(path.name) == expected and path.stat().st_size < 100_000:
            if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected:
                return
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(
                    f"Unexpected file at {path}. Existing files are never overwritten."
                )
        return
    if not fetch:
        raise FileNotFoundError(f"{path} missing. Use --fetch to download.")
    with httpx.stream("GET", url, follow_redirects=True, timeout=90) as res:
        res.raise_for_status()
        publish(path, res.iter_bytes(1024 * 1024), expected)


def export_models(groups, target, *, with_intent=False):
    """Only copy selected verified weights into a new directory for a read-only bind mount."""
    selected = {}
    for group in groups:
        for file, _, sha in ASSETS[group]:
            if not file.startswith("models/"):
                raise ValueError("Only model groups can be exported")
            selected[ROOT / file] = sha
    if with_intent:
        selected[BANK] = json.loads(ARCHIVE.read_bytes())["bank"]
    target.mkdir(parents=True, exist_ok=False)
    for source, expected in selected.items():
        destination = target / source.relative_to(ROOT / "models")
        with source.open("rb") as src:
            publish(destination, iter(lambda: src.read(1024 * 1024), b""), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="+", choices=ASSETS)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--bundle", type=Path, help="Copy verified model groups into a new mount directory"
    )
    parser.add_argument(
        "--with-intent", action="store_true", help="Include the pinned public support bank"
    )
    args = parser.parse_args()
    if args.with_intent and not args.bundle:
        parser.error("--with-intent requires --bundle")
    for group in args.assets:
        for file, url, sha in ASSETS[group]:
            prepare(ROOT / file, url, sha, fetch=args.fetch)
            print("verified", file, sha, flush=True)
    if args.bundle:
        export_models(args.assets, args.bundle, with_intent=args.with_intent)
