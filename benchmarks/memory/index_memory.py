"""Build shared, label-free Chroma neighbors for both public memory experiments."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from benchmarks.memory.memory_reference import CACHE, DATA, check_data, corpora, require, sha

POOL = 24
INDEX = CACHE / "neighbors"


def signature(docs, questions):
    # Labels, task IDs and answer-bearing session identifiers never reach the index.
    # Neighbors depend on document positions. Observation time is consumed only
    # by the selector after the immutable source files have been verified.
    positions = [(text, day, i) for i, (text, day, _) in enumerate(docs)]
    payload = [POOL, positions, [q["question"] for q in questions]]
    return sha(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def embed(encoder, db, texts):
    import numpy as np

    missing = {}
    vectors = {}
    for text in dict.fromkeys(texts):
        key = sha(text)
        old = db.execute("SELECT vec FROM embedding WHERE key=?", (key,)).fetchone()
        if old is None:
            missing[key] = text
        else:
            vectors[key] = np.frombuffer(old[0], dtype="<f4")
    todo = sorted(missing, key=lambda key: len(missing[key]))
    for start in range(0, len(todo), 64):
        batch = todo[start : start + 64]
        values = encoder([missing[key] for key in batch])
        with db:
            for key, value in zip(batch, values, strict=True):
                value = np.asarray(value, dtype="<f4")
                db.execute("INSERT INTO embedding VALUES (?,?)", (key, value.tobytes()))
                vectors[key] = value
    return [vectors[sha(t)] for t in texts]


def measure(client, encoder, db, docs, queries):
    corpus = [text for text, _, _ in docs]
    questions = [q["question"] for q in queries]
    vectors = embed(encoder, db, corpus + questions)
    n = len(corpus)
    # Empty user turns in the public benchmark are legitimate non-answer sessions.
    ids = [sha(str(i)) for i in range(n)]
    inverse = {item: i for i, item in enumerate(ids)}
    collection = client.create_collection("episode_comparison")
    try:
        for left in range(0, n, 500):
            right = min(left + 500, n)
            collection.add(
                ids=ids[left:right],
                documents=corpus[left:right],
                embeddings=vectors[left:right],
                metadatas=[{"user_id": "reader"} for _ in range(right - left)],
            )
        rows = [{} for _ in queries]
        for k, field in ((3, "base"), (POOL, "pool")):
            found = collection.query(
                query_embeddings=vectors[n:],
                n_results=min(k, n),
                where={"user_id": "reader"},
                include=["distances"],
            )
            for item, names, distances in zip(rows, found["ids"], found["distances"], strict=True):
                item[field] = [inverse[s] for s in names]
                if k == POOL:
                    item["distances"] = distances
        return rows
    finally:
        client.delete_collection(collection.name)


def check_cache(raw, docs, queries):
    require(raw["signature"] == signature(docs, queries), "Index inputs changed")
    require(len(raw["rows"]) == len(queries), "Missing neighbors")
    for row in raw["rows"]:
        for key, k in (("base", 3), ("pool", POOL)):
            ids = row[key]
            require(len(ids) == len(set(ids)) == min(len(docs), k), "Incomplete neighbors")
            require(all(0 <= i < len(docs) for i in ids), "Out of range")
        require(len(row["distances"]) == len(row["pool"]), "Missing distances")


def build(folder):
    import chromadb
    import onnxruntime as ort
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    paths = check_data()
    folder.mkdir(parents=True, exist_ok=True)
    encoder = ONNXMiniLM_L6_V2()
    encoder._download_model_if_not_exists()
    model = encoder.DOWNLOAD_PATH / encoder.EXTRACTED_FOLDER_NAME
    manifest = {
        "pool": POOL,
        "data": [info[-1] for info in DATA.values()],
        "chroma": chromadb.__version__,
    }
    for name in ("tokenizer.json", "model.onnx"):
        with (model / name).open("rb") as f:
            manifest[name] = hashlib.file_digest(f, "sha256").hexdigest()
    path = folder / "manifest.json"
    if path.exists():
        require(json.loads(path.read_bytes()) == manifest, "Changed encoder or source")
    else:
        path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    encoder.model = ort.InferenceSession(
        str(model / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
    db = sqlite3.connect(folder / "vectors.sqlite3")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS embedding (key TEXT PRIMARY KEY,vec BLOB NOT NULL)")
        for i, (name, docs, queries) in enumerate(corpora(paths)):
            file = folder / f"{i:03}.json"
            if file.exists():
                check_cache(json.loads(file.read_bytes()), docs, queries)
                continue
            rows = measure(client, encoder, db, docs, queries)
            raw = {"signature": signature(docs, queries), "rows": rows}
            check_cache(raw, docs, queries)
            temp = file.with_suffix(".partial")
            temp.write_text(json.dumps(raw, separators=(",", ":")), encoding="utf8")
            temp.replace(file)
            if i % 20 == 0 or name == "mab":
                print(name, i + 1, len(docs), len(rows), flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=INDEX)
    build(p.parse_args().folder)
