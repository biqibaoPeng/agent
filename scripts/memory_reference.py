"""Pinned official LongMemEval / MemoryAgentBench adapters. No generative model calls."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/benchmarks"
CACHE = BASE / "memory"
LME = BASE / "longmemeval-reference"
MAB = BASE / "memoryagentbench-reference"
REVISIONS = {
    LME: "9e0b455f4ef0e2ab8f2e582289761153549043fc",
    MAB: "477003a471ba343a0ca54058c5dff2545656aae0",
}
SOURCES = {
    LME
    / "src/retrieval/eval_utils.py": "c98b8d1096877a15aa755c9de44fe33c195298466a2eb6f3c0f9f6bde8c72349",
    LME
    / "src/retrieval/run_retrieval.py": "efd7fc5969a904717741fadca3c7dc73611ddbb2aaf3ef33117ebb6943b3e346",
    LME
    / "src/retrieval/index_expansion_utils.py": "d0a4a0907f7a9a2e8f9140dbc50b3f0a5f268d466787a0b40cb0a9bc2a06efe7",
    MAB
    / "utils/eval_other_utils.py": "d77976be409298970614d477a9d8003850caddb0510e56a7e821a037d98493a2",
}
DATA = {
    "longmemeval_s_cleaned.json": (
        "xiaowu0162/longmemeval-cleaned",
        "98d7416c24c778c2fee6e6f3006e7a073259d48f",
        277383467,
        "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    ),
    "data/Conflict_Resolution-00000-of-00001.parquet": (
        "ai-hyz/MemoryAgentBench",
        "7ea066982b140a19337e17e60d45d4076e042faf",
        1491588,
        "24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45",
    ),
}


def require(condition, error):
    if not condition:
        raise ValueError(error)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_data(fetch=False):
    import urllib.request
    from tempfile import NamedTemporaryFile

    paths = []
    for name, (repo, rev, size, expected) in DATA.items():
        target = CACHE / Path(name).name
        if fetch and not target.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
            with urllib.request.urlopen(url, timeout=90) as response:
                require(response.geturl().startswith("https://"), "Insecure redirect")
                with NamedTemporaryFile(dir=CACHE, delete=False) as out:
                    tmp = Path(out.name)
                    while block := response.read(1024 * 1024):
                        out.write(block)
                        require(out.tell() <= size, "Oversized data file")
            with tmp.open("rb") as f:
                require(
                    hashlib.file_digest(f, "sha256").hexdigest() == expected, "Download mismatch"
                )
            tmp.rename(target)
        require(target.stat().st_size == size, "Wrong file size")
        with target.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected, "Wrong public data")
        paths.append(target)
    return paths


def checked_repo(repo):
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True)
    require(rev.strip() == REVISIONS[repo], "Unexpected author revision")
    for path, expected in SOURCES.items():
        if path.is_relative_to(repo):
            require(sha(path.read_text(encoding="utf8")) == expected, f"Changed file {path.name}")


def official_mab():
    checked_repo(MAB)
    spec = importlib.util.spec_from_file_location(
        "mab_reference", MAB / "utils/eval_other_utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official_lme():
    """Use the authors' BM25 branch. It does not initialize an encoder or call a model."""
    import numpy as np

    checked_repo(LME)
    # No arbitrary files from the checkout may override imports in this process.
    for pkg in ("src", "src/retrieval"):
        require(not (LME / pkg / "__init__.py").exists(), "Unexpected package initializer")
    sys.path.append(str(LME))
    try:
        from src.retrieval import eval_utils, run_retrieval
    finally:
        sys.path.pop()
    for module in (eval_utils, run_retrieval):
        require(Path(module.__file__).resolve() in SOURCES, "Unexpected module origin")
    if not hasattr(np, "asfarray"):
        # NumPy 2 removed asfarray. Keep the shim private to the author's metric module.
        eval_utils.np = SimpleNamespace(
            asfarray=lambda x: np.asarray(x, dtype=float),
            log2=np.log2,
            arange=np.arange,
            sum=np.sum,
        )
    return run_retrieval


def reason(entry):
    if "_abs" in entry["question_id"]:
        return "abstention"
    if not any(
        t.get("has_answer") for s in entry["haystack_sessions"] for t in s if t["role"] == "user"
    ):
        return "no_user_target"
    return "scored"


def bm25(paths, out):
    """Call the original session/turn indexing, retriever, and retrieval metrics."""
    ref = official_lme()
    master = ref.DenseRetrievalMaster(SimpleNamespace(retriever="flat-bm25"), gpu_id=0)
    records = json.loads(paths[0].read_bytes())
    require(len(records) == 500, "Wrong split")
    rows = []
    for entry in records:
        row = {
            "key": sha(entry["question_id"])[:20],
            "type": entry["question_type"],
            "status": reason(entry),
        }
        for unit in ("session", "turn"):
            texts, ids = [], []
            for session, sid, when in zip(
                entry["haystack_sessions"],
                entry["haystack_session_ids"],
                entry["haystack_dates"],
                strict=True,
            ):
                doc, keys, _ = ref.process_item_flat_index(session, unit, sid, when)
                texts.extend(doc)
                ids.extend(keys)
            ranks = master.run_flat_retrieval(entry["question"], "flat-bm25", texts)
            targets = sorted({key for key in ids if "answer" in key})
            if row["status"] == "scored":
                require(targets, "No positive")
                for name, metric in [(unit, ref.evaluate_retrieval)] + (
                    [("turn_to_session", ref.evaluate_retrieval_turn2session)]
                    if unit == "turn"
                    else []
                ):
                    row[name] = [
                        [int(any_), int(all_), round(float(ndcg), 9)]
                        for k in (1, 3, 5)
                        for any_, all_, ndcg in [metric(ranks, targets, ids, k=k)]
                    ]
        rows.append(row)
        if len(rows) % 100 == 0:
            print("BM25", len(rows), flush=True)
    report = {
        "revision": REVISIONS[LME],
        "data_sha256": DATA[paths[0].name][-1],
        "ks": [1, 3, 5],
        "rows": rows,
    }
    save(out, report)


def save(path, report):
    path.parent.mkdir(exist_ok=True, parents=True)
    header = {k: v for k, v in report.items() if k != "rows"}
    entries = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in report["rows"]]
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(header, ensure_ascii=False, indent=2)[:-2])
        stream.write(',\n  "rows": [\n    ' + ",\n    ".join(entries) + "\n  ]\n}\n")


def session_time(stamp):
    """Use the source clock, not array position. Sessions can be shuffled within a day."""
    day, _, clock = stamp.split()
    moment = datetime.strptime(f"{day} {clock}", "%Y/%m/%d %H:%M")
    return moment.date().isoformat(), moment.toordinal() * 1440 + moment.hour * 60 + moment.minute


def corpora(paths):
    """Keep question labels separate from the ordered texts supplied to the index."""
    import pyarrow.parquet as pq

    for e in json.loads(paths[0].read_bytes()):
        docs, correct = [], []
        for j, (session, stamp) in enumerate(
            zip(e["haystack_sessions"], e["haystack_dates"], strict=True)
        ):
            turns = [t for t in session if t["role"] == "user"]
            day, minute = session_time(stamp)
            docs.append((" ".join(t["content"] for t in turns)[:800], day, minute))
            if any(t.get("has_answer") for t in turns):
                correct.append(j)
        query = {
            "key": sha(e["question_id"])[:20],
            "type": e["question_type"],
            "status": reason(e),
            "question": e["question"],
            "targets": correct,
        }
        yield "lme", docs, [query]

    splits = pq.read_table(paths[1]).to_pylist()
    require(len(splits) == 8, "Wrong conflict splits")
    for mh, sh in zip(splits[:4], splits[4:], strict=True):
        require(mh["context"] == sh["context"], "Different histories")
        docs = []
        for j, fact in enumerate(mh["context"].splitlines()[1:]):
            found = re.fullmatch(r"(\d+)\. (.+)", fact)
            require(found and int(found[1]) == j, "Unexpected ordering of public updates")
            docs.append((found[2], "", j))
        questions = []
        for split in (mh, sh):
            kind = split["metadata"]["source"]
            require(len(split["questions"]) == 100, "Wrong batch size")
            for i, (q, a) in enumerate(zip(split["questions"], split["answers"], strict=True)):
                questions.append(
                    {"key": f"{kind}-{i:03}", "type": kind, "question": q, "targets": a}
                )
        yield "mab", docs, questions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--bm25", type=Path)
    args = p.parse_args()
    paths = check_data(args.fetch)
    for repo in REVISIONS:
        checked_repo(repo)
    if args.bm25:
        bm25(paths, args.bm25)
    else:
        print("Pinned repositories and data files verified")


if __name__ == "__main__":
    main()
