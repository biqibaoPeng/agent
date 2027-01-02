"""Optional Chinese product retrieval with the published Multi-CPR CoROM checkpoints."""

from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

import numpy as np

from echomind.retrieval.encoders.e5 import batches
from echomind.retrieval.encoders.reranker import gpu_scores

VOCAB = "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c"
ENCODER = "nlp_corom_sentence-embedding_chinese-base-ecom"
RERANKER = "nlp_corom_passage-ranking_chinese-base-ecom"
REVISIONS = {
    ENCODER: "9bd4357959e118a343aa478f24cb0e9249b51dd2",
    RERANKER: "8996222734dcee7a4f7e41454712910bb08f9b46",
}
FILES = {
    ENCODER: {
        "config.json": "f377fd3f29fc17ce92a06525d9e682d552035c8b46f17ac8f20decd1cbd84140",
        "vocab.txt": VOCAB,
        "pytorch_model.bin": "a55c3bd1b1c3f0789bc10ea5b595e6862b3abc6bf7f4d1f1a1bb4eac3b8040f0",
    },
    RERANKER: {
        "config.json": "14a463c9305b975555b712d7abb5afa1aa202d05ee0e3eeb95cac7687f733993",
        "vocab.txt": VOCAB,
        "pytorch_model.bin": "d3052afb3bb397f138131b6a29679f78de6060f8d0c15ba48cd5144ced2311a4",
    },
}


def load_model(directory: Path, role: str, device: str):
    """No ModelScope SDK or remote code. Accept exactly one official state dictionary."""
    for filename, expected in FILES[role].items():
        with (directory / filename).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"Expected {role} {filename} at revision {REVISIONS[role]}")
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast

    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Select an available catalog device: cpu or cuda")
    config = BertConfig.from_json_file(str(directory / "config.json"))
    tokenizer = BertTokenizerFast(vocab_file=str(directory / "vocab.txt")).backend_tokenizer
    tokenizer.enable_truncation(max_length=512)
    state = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    state.pop("bert.embeddings.position_ids")
    if role == ENCODER:
        model = BertModel(config, add_pooling_layer=False)
        state = {key.removeprefix("bert."): value for key, value in state.items()}
    else:
        config.num_labels = 1
        model = BertForSequenceClassification(config)
    model.load_state_dict(state, strict=True)
    dtype = torch.float16 if device == "cuda" else torch.float32
    return tokenizer, model.eval().to(device=device, dtype=dtype)


class _CatalogModel:
    role: str
    fast_search = True

    def __init__(self, directory: Path, *, device="cpu"):
        self.tokenizer, self.model = load_model(directory, self.role, device)
        self.device = device
        self._lock = threading.Lock()

    def _run(self, pairs, *, deadline=None):
        import torch

        if (
            self.role == RERANKER
            and self.device == "cuda"
            and self.fast_search
            and deadline is not None
        ):
            tokens = self.tokenizer.encode_batch_fast(pairs)
            groups = batches([len(item.ids) for item in tokens], self.device)
            values = gpu_scores(self.model, tokens, groups, deadline, catalog=True)
            if not np.isfinite(values).all():
                raise ValueError("Invalid CoROM output")
            return np.asarray(values, dtype=np.float32)
        tokens = self.tokenizer.encode_batch(pairs)
        lengths = [len(t.ids) for t in tokens]
        shape = (len(tokens), 768) if self.role == ENCODER else (len(tokens),)
        output = np.empty(shape, dtype=np.float32)
        with torch.inference_mode():
            for indices in batches(lengths, self.device):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Catalog ranking deadline expired")
                width = lengths[indices[-1]]

                def tensor(field):
                    rows = [getattr(tokens[i], field) + [0] * (width - lengths[i]) for i in indices]
                    return torch.tensor(rows, device=self.device)

                result = self.model(
                    input_ids=tensor("ids"),
                    token_type_ids=tensor("type_ids"),
                    attention_mask=tensor("attention_mask"),
                )
                if self.role == ENCODER:
                    values = torch.nn.functional.normalize(
                        result.last_hidden_state[:, 0].float(), dim=1
                    )
                else:
                    values = result.logits.flatten().float()
                output[indices] = values.cpu().numpy()
        if not np.isfinite(output).all():
            raise ValueError("Invalid CoROM output")
        return output


class CatalogEncoder(_CatalogModel):
    role = ENCODER
    model_sha = FILES[role]["pytorch_model.bin"]
    collection_name = f"knowledge_catalog_v1_{model_sha[:20]}"

    def collection(self, client):
        return client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self,
            metadata={"hnsw:space": "cosine", "hnsw:search_ef": 128, "hnsw:M": 32},
        )

    def __call__(self, input):
        with self._lock:
            output = self._run(input)
        if not np.allclose(np.linalg.norm(output, axis=1), 1, atol=1e-4):
            raise ValueError("Invalid catalog embedding")
        return list(output)

    def query(self, text):
        return self([text.strip()])[0]


class CatalogReranker(_CatalogModel):
    role = RERANKER

    def score(self, query, hits):
        if not self._lock.acquire(timeout=0.5):
            raise TimeoutError("Catalog reranker busy")
        try:
            pairs = [(query, (h["title"] + "\n" + h["content"]).strip()) for h in hits]
            return self._run(pairs, deadline=time.monotonic() + 3.5).tolist()
        finally:
            self._lock.release()
