"""Check pinned public files locally. Only --fetch downloads missing assets."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import httpx

from evaluation.intent_consensus import BITEXT_SHA
from mcp.knowledge_reranker import FILES, REVISION
from scripts.export_knowledge_encoder import EXPECTED, SOURCE
from scripts.retrieval_corpus import DIGESTS

ROOT = Path(__file__).resolve().parents[1] / "data"
PUBLIC = "https://huggingface.co/datasets/"
ECOM = PUBLIC + "mteb/EcomRetrieval/resolve/94a400f33e9951f2fa474c1527e29f6a99f7cfe4/"
BITEXT = (
    PUBLIC + "bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/"
    "430d1a89bd93bd1fa23c16f29dd53e73f0087443/"
    "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
FIQA = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"


def model_files(name, revision, hashes):
    for filename, sha in hashes.items():
        yield (
            f"models/{name}/{filename}",
            f"https://huggingface.co/BAAI/{name}/resolve/{revision}/{filename}",
            sha,
        )


ASSETS = {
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
    "reranker": list(model_files("bge-reranker-v2-m3", REVISION, FILES)),
}


def prepare(path, url, expected, *, fetch):
    if path.exists():
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(
                    f"Unexpected file at {path}. Existing files are never overwritten."
                )
        return
    if not fetch:
        raise FileNotFoundError(f"{path} missing. Use --fetch to download.")
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / "download"
        digest = hashlib.sha256()
        with httpx.stream("GET", url, follow_redirects=True, timeout=90) as res:
            res.raise_for_status()
            with staging.open("xb") as out:
                for block in res.iter_bytes(1024 * 1024):
                    if out.tell() + len(block) > 3 * 1024**3:
                        raise ValueError("Unexpected download size")
                    digest.update(block)
                    out.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Wrong checksum for {path.name}")
        # Atomically publish verified bytes. Never replace a concurrent writer.
        os.link(staging, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="+", choices=ASSETS)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for group in args.assets:
        for file, url, sha in ASSETS[group]:
            prepare(ROOT / file, url, sha, fetch=args.fetch)
            print("verified", file, sha, flush=True)
