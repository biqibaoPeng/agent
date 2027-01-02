"""Local, offline messages client for paired intent tests. No model dependencies in the API."""

import asyncio
from pathlib import Path
from types import SimpleNamespace


class LocalModel:
    """Batch simultaneous requests from one treatment and account for unpadded tokens."""

    def __init__(self, directory: Path):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(42)
        self.tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, padding_side="left"
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                directory,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype="auto" if device == "cuda" else torch.float32,
            )
            .eval()
            .to(device)
        )
        self.info = {
            "model": directory.name,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "dtype": str(self.model.dtype),
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "decoding": "greedy",
        }
        self.pending = []
        self.messages = self
        self.calls = self.inputs = self.outputs = 0
        self.error = None

    async def create(self, *, messages, max_tokens, **kwargs):
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        if not self.pending:
            loop.call_soon(self._flush)
        self.pending.append((messages, max_tokens, future))
        return await future

    def _flush(self):
        batch, self.pending = self.pending, []
        try:
            limits = {limit for _, limit, _ in batch}
            if len(limits) != 1:
                raise ValueError("a batch must have a common generation budget")
            texts = self.generate([msgs for msgs, _, _ in batch], limits.pop())
            for text, (_, _, future) in zip(texts, batch, strict=True):
                if not future.done():
                    future.set_result(SimpleNamespace(content=[{"type": "text", "text": text}]))
        except Exception as exc:
            # Recognizer normally fails over to rules. A broken benchmark device must abort.
            self.error = exc
            for _, _, future in batch:
                if not future.done():
                    future.set_exception(exc)

    def generate(self, messages, limit):
        import torch

        t = self.tokenizer
        prompts = [
            t.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages
        ]
        inputs = t(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
        self.inputs += int(inputs.attention_mask.sum())
        with torch.inference_mode():
            sequences = self.model.generate(
                **inputs.to(self.model.device),
                max_new_tokens=limit,
                do_sample=False,
                pad_token_id=t.pad_token_id,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        generated = sequences[:, inputs.input_ids.shape[1] :].cpu()
        self.calls += len(messages)
        self.outputs += int((generated != t.pad_token_id).sum())
        return t.batch_decode(generated, skip_special_tokens=True)
