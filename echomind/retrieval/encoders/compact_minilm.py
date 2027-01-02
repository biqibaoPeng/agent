"""Use one MiniLM session with immutable padding settings for short queries and bulk writes."""

from functools import cached_property, lru_cache

import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


class CompactMiniLM(ONNXMiniLM_L6_V2):
    """Select a tokenizer per batch without mutating the one used by another request."""

    @cached_property
    def single(self):
        encoder = ONNXMiniLM_L6_V2()
        encoder.tokenizer.no_padding()
        encoder.model = self.model
        return encoder

    def _padded(self, width):
        encoder = ONNXMiniLM_L6_V2()
        encoder.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=width)
        encoder.model = self.model
        return encoder

    @cached_property
    def short(self):
        return self._padded(32)

    @cached_property
    def medium(self):
        return self._padded(96)

    def _forward(self, documents, batch_size=32):
        # Keep Chroma's tokenizer, truncation at 256, attention mask, pooling and
        # normalization. Bucket on token count, never character or byte count.
        if len(documents) < 2:
            return super()._forward(documents, batch_size)
        parts = []
        for start in range(0, len(documents), batch_size):
            block = documents[start : start + batch_size]
            width = max(len(self.single.tokenizer.encode(text).ids) for text in block)
            if width <= 32:
                vectors = self.short._forward(block, batch_size)
            elif width <= 96:
                vectors = self.medium._forward(block, batch_size)
            else:
                vectors = super()._forward(block, batch_size)
            parts.append(vectors)
        return np.concatenate(parts)

    def __call__(self, input):
        if (
            len(input) == 1
            and (self.DOWNLOAD_PATH / self.EXTRACTED_FOLDER_NAME / "model.onnx").is_file()
        ):
            return self.single(input)
        return super().__call__(input)


@lru_cache(maxsize=1)
def compact_minilm():
    # Like Chroma's default encoder, share model weights across collections in the worker.
    return CompactMiniLM()
