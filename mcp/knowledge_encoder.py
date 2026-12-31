"""Optional ONNX knowledge encoder, isolated from chat and personal memory."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
DIMENSION = 512
TOKENIZER_SHA = "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"


def is_knowledge(name: str) -> bool:
    return name == "knowledge_base" or name.startswith(
        ("knowledge_bge_", "knowledge_e5_", "knowledge_catalog_")
    )


def ensure_copied(source, target):
    """A service must never silently replace imported articles with only the defaults."""
    for offset in range(0, source.count(), 1024):
        keys = source.get(limit=1024, offset=offset, include=[])["ids"]
        if keys and set(keys) != set(target.get(ids=keys, include=[])["ids"]):
            raise ValueError(
                f"Missing knowledge. Run scripts.reindex_knowledge --source {source.name} before switching indexes."
            )


def check_sources(client, target):
    # Migration is explicit and resumable. A changed ONNX graph uses a new collection.
    for item in client.list_collections():
        name = str(item)
        if name != target.name and is_knowledge(name):
            ensure_copied(client.get_collection(name=name, embedding_function=None), target)


class BgeEncoder:
    """Use the exact same normalized sentence embedding graph at index and query time."""

    def __init__(self, directory: Path, *, cuda: bool = False):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model = directory / "model.onnx"
        tokenizer = directory / "tokenizer.json"
        if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA:
            raise ValueError("Unexpected BGE tokenizer")
        # Re-exported graphs may have different hashes, even with the original weights.
        # A different graph gets a different collection and must be indexed separately.
        with model.open("rb") as stream:
            self.model_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        if cuda:
            providers.insert(
                0,
                (
                    "CUDAExecutionProvider",
                    {"use_tf32": "0", "arena_extend_strategy": "kSameAsRequested"},
                ),
            )
        self.model = ort.InferenceSession(str(model), sess_options=options, providers=providers)
        if cuda and "CUDAExecutionProvider" not in self.model.get_providers():
            raise RuntimeError("CUDA unavailable, use the default CPU provider")
        if {i.name for i in self.model.get_inputs()} != {"input_ids", "attention_mask"}:
            raise ValueError("Expected a two-input BGE encoder")
        self.collection_name = f"knowledge_bge_zh_v1_{self.model_sha[:20]}"

    def collection(self, client):
        return client.get_or_create_collection(
            name=self.collection_name, embedding_function=self, metadata={"hnsw:space": "cosine"}
        )

    def __call__(self, input):
        # Chroma 0.6 expects the public argument to be named 'input'.
        vectors = []
        for start in range(0, len(input), 32):
            data = self.tokenizer.encode_batch(input[start : start + 32])
            features = {
                "input_ids": np.asarray([item.ids for item in data], dtype=np.int64),
                "attention_mask": np.asarray(
                    [item.attention_mask for item in data], dtype=np.int64
                ),
            }
            (values,) = self.model.run(["embeddings"], features)
            if (
                values.shape != (len(data), DIMENSION)
                or not np.isfinite(values).all()
                or not np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-4)
            ):
                raise ValueError("Expected normalized BGE sentence vectors")
            vectors.extend(values)
        return vectors

    def query(self, text):
        return self([INSTRUCTION + text.strip()])[0]
