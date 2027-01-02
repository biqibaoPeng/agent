"""Exercise tokenizer selection without a download or a substitute for the model test."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from echomind.retrieval.encoders.compact_minilm import CompactMiniLM


def test_mixed_batches_never_reorder_or_truncate_to_a_bucket(monkeypatch):
    class Tokenizer:
        def __init__(self):
            self.width = 256

        def encode(self, text):
            return SimpleNamespace(ids=range(int(text.split("/")[0])))

        def no_padding(self):
            self.width = None

        def enable_padding(self, *, pad_id, pad_token, length):
            assert (pad_id, pad_token) == (0, "[PAD]")
            self.width = length

    model = object()

    def forward(self, documents, batch_size):
        assert self.model is model
        assert all(int(s.split("/")[0]) <= self.tokenizer.width for s in documents)
        return np.array([[int(s.split("/")[1]), self.tokenizer.width] for s in documents])

    monkeypatch.setattr(
        ONNXMiniLM_L6_V2,
        "tokenizer",
        property(lambda inst: inst.__dict__.setdefault("mock_tok", Tokenizer())),
    )
    monkeypatch.setattr(ONNXMiniLM_L6_V2, "_forward", forward)
    enc = CompactMiniLM()
    enc.model = model
    counts = [32, 2, 33, 4, 96, 10, 97, 256, 15]
    inputs = [f"{n}/{i}" for i, n in enumerate(counts)]
    output = enc._forward(inputs, batch_size=2)
    assert list(output[:, 0]) == list(range(len(counts)))
    assert list(output[:, 1]) == [32, 32, 96, 96, 96, 96, 256, 256, 32]
    assert [e.tokenizer.width for e in (enc, enc.single, enc.short, enc.medium)] == [
        256,
        None,
        32,
        96,
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = [inputs[i : i + 2] for i in range(0, 8, 2)] * 16
        got = list(pool.map(enc._forward, batches))
    assert [int(v[0, 1]) for v in got] == [32, 96, 96, 256] * 16
    assert enc.tokenizer.width == 256 and enc.single.tokenizer.width is None
