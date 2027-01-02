"""Optional E5-instruct encoder. A distinct collection keeps old vectors usable."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np

REVISION = "274baa43b0e13e37fafa6428dbc7938e62e5c439"
FILES = {
    "config.json": "d185df634c872f06fc6dcb3bad4375d3c447234baea8a6e548103f653b595a35",
    "tokenizer.json": "f59925fcb90c92b894cb93e51bb9b4a6105c5c249fe54ce1c704420ac39b81af",
    "model.safetensors": "dd6b6e4f52db0a7aff83a13d10e6c5342ef9f6ab799bad3221f4b35ef390fa85",
}
INSTRUCTION = "Given a search query, retrieve relevant passages that answer the query"
DIMENSION = 1024


def batches(lengths, device):
    """Cap both the padded token count and the number of documents per inference."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    limit, budget = (96, 4096) if device == "cuda" else (16, 2048)
    current = []
    for index in order:
        width = lengths[index]
        if not 1 <= width <= 512:
            raise ValueError("Invalid E5 sequence length")
        if len(current) == limit or (len(current) + 1) * width > budget:
            yield current
            current = []
        current.append(index)
    if current:
        yield current


class E5Encoder:
    model_sha = FILES["model.safetensors"]
    collection_name = f"knowledge_e5_v1_{model_sha[:20]}"

    def __init__(self, directory: Path, *, device="cpu"):
        for name, expected in FILES.items():
            with (directory / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Expected E5 {name} at revision {REVISION}")

        import torch
        from tokenizers import Tokenizer
        from transformers import XLMRobertaModel

        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Select an available E5 device: cpu or cuda")
        self.device = device
        self._lock = threading.Lock()
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=512)
        self.model = (
            XLMRobertaModel.from_pretrained(
                directory,
                local_files_only=True,
                use_safetensors=True,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            )
            .eval()
            .to(device)
        )

    def collection(self, client):
        return client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self,
            metadata={"hnsw:space": "cosine", "hnsw:search_ef": 128, "hnsw:M": 32},
        )

    def __call__(self, input):
        # Chroma calls this method for documents only. Instructions belong to queries.
        import torch

        embeddings = np.empty((len(input), DIMENSION), dtype=np.float32)
        tokens = self.tokenizer.encode_batch(input)
        lengths = [len(row.ids) for row in tokens]
        with torch.inference_mode():
            for indices in batches(lengths, self.device):
                width = lengths[indices[-1]]
                ids = [tokens[i].ids + [1] * (width - lengths[i]) for i in indices]
                with self._lock:
                    values = torch.tensor(ids, device=self.device)
                    mask = (
                        torch.arange(width, device=self.device)[None, :]
                        < torch.tensor([lengths[i] for i in indices], device=self.device)[:, None]
                    )
                    hidden = self.model(input_ids=values, attention_mask=mask).last_hidden_state
                    pooled = hidden.masked_fill(~mask[..., None], 0).sum(1, dtype=torch.float32)
                    pooled /= mask.sum(1, keepdim=True)
                    embeddings[indices] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
        if not np.isfinite(embeddings).all() or not np.allclose(
            np.linalg.norm(embeddings, axis=1), 1, atol=1e-4
        ):
            raise ValueError("Invalid E5 embedding")
        return list(embeddings)

    def query(self, text):
        return self([f"Instruct: {INSTRUCTION}\nQuery: {text.strip()}"])[0]
