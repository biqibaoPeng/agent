"""Use MiniLM's dynamic sequence length for one input without changing batched indexing."""

from functools import cached_property, lru_cache

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2


class CompactMiniLM(ONNXMiniLM_L6_V2):
    """Share one ONNX session with a second tokenizer that only handles single inputs."""

    @cached_property
    def single(self):
        encoder = ONNXMiniLM_L6_V2()
        encoder.tokenizer.no_padding()
        encoder.model = self.model
        return encoder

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
