"""Optional, bounded second-stage scoring for public knowledge. Never scores private memory."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from pathlib import Path

from echomind.lexicon import knowledge_requirements, supports_operation

REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
FILES = {
    "config.json": "13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a",
    "tokenizer.json": "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15",
    "model.safetensors": "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
}


def verify_files(directory: Path):
    for name, expected in FILES.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Expected BGE reranker {name} at revision {REVISION}")


def batches(lengths: list[int], device: str):
    """Amortize GPU launches for short pairs, keep narrow batches for long passages."""
    if not all(1 <= width <= 384 for width in lengths):
        raise ValueError("Invalid reranker input length")
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    # At most 4096 padded tokens. With longer inputs, padding a heterogeneous
    # list to its longest passage costs more than the reduced launch count.
    limit = 32 if device == "cuda" and max(lengths, default=0) <= 128 else 8
    for start in range(0, len(order), limit):
        yield order[start : start + limit]


def gpu_scores(model, encoded, plan, deadline, *, catalog=False):
    """Preserve the exact batch shapes. Transfer a pair of results at a time."""
    import torch

    order = []
    pending = []
    scores = [0.0] * len(encoded)

    def flush():
        if pending:
            values = torch.cat(pending).float().tolist()
            for i, score in zip(order, values, strict=True):
                scores[i] = score
            pending.clear()
            order.clear()

    with torch.inference_mode():
        for indices in plan:
            if time.monotonic() >= deadline:
                flush()
                raise TimeoutError("Knowledge reranker out of time")
            widths = [len(encoded[i].ids) for i in indices]
            width = widths[-1]
            fields = ("ids", "attention_mask", "type_ids") if catalog else ("ids",)
            rows = [
                [
                    getattr(encoded[i], field) + [0 if catalog else 1] * (width - size)
                    for i, size in zip(indices, widths, strict=True)
                ]
                for field in fields
            ]
            # Build all fields in a single host allocation. The model sees the
            # same IDs, segment IDs and padding as the sequential implementation.
            block = torch.tensor(rows, dtype=torch.long).to("cuda", non_blocking=True)
            mask = block[1] if catalog else block[0].ne(1)
            if widths[0] != width:
                # A batch with known padding needs a mask. Its singleton query
                # dimension broadcasts across all positions without a device
                # reduction to check for all-ones or a dense L x L allocation.
                mask = mask[:, None, :]
            options = {"token_type_ids": block[2]} if catalog else {}
            output = model(input_ids=block[0], attention_mask=mask, **options)
            pending.append(output.logits.flatten())
            order.extend(indices)
            if len(pending) == 2:
                flush()
        flush()
    return scores


class BgeReranker:
    """Use a verified local XLM-R checkpoint and a single inference slot per worker."""

    fast_search = True

    def __init__(self, directory: Path, *, device: str = "cpu"):
        verify_files(directory)
        import torch
        from tokenizers import Tokenizer
        from transformers import XLMRobertaForSequenceClassification

        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Select an available reranking device: cpu or cuda")
        self.device = device
        self._lock = threading.Lock()
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=384)
        self.tokenizer.no_padding()
        self.model = (
            XLMRobertaForSequenceClassification.from_pretrained(
                directory,
                local_files_only=True,
                use_safetensors=True,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            )
            .eval()
            .to(device)
        )

    def score(self, query: str, hits: list[dict]) -> list[float]:
        import torch

        # Bound both queueing and batch count. An expired tool call must not leave
        # unbounded work waiting to start on the accelerator.
        if not self._lock.acquire(timeout=0.5):
            raise TimeoutError("Knowledge reranker busy")
        try:
            until = time.monotonic() + 3.5
            pairs = [(query, (row["title"] + "\n" + row["content"]).strip()) for row in hits]
            if self.device == "cuda" and self.fast_search:
                encoded = self.tokenizer.encode_batch_fast(pairs)
                groups = batches([len(item.ids) for item in encoded], self.device)
                return gpu_scores(self.model, encoded, groups, until)
            encoded = self.tokenizer.encode_batch(pairs)
            lengths = [len(item.ids) for item in encoded]
            scores = [0.0] * len(hits)
            with torch.inference_mode():
                for indices in batches(lengths, self.device):
                    if time.monotonic() >= until:
                        raise TimeoutError("Knowledge reranker out of time")
                    width = lengths[indices[-1]]
                    inputs = []
                    for index in indices:
                        ids = encoded[index].ids
                        inputs.append(ids + [1] * (width - len(ids)))
                    ids = torch.tensor(inputs, device=self.device)
                    values = self.model(input_ids=ids, attention_mask=ids.ne(1)).logits
                    for i, value in zip(indices, values.flatten().float().tolist(), strict=True):
                        scores[i] = value
            return scores
        finally:
            self._lock.release()


def source_bonus(hits, values, sources):
    """Bound corroboration at three distinct passages per article.

    Centering log-sum-exp on the strongest passage keeps a lone hit unchanged.
    A repeated chunk cannot vote twice. A weak passage contributes exponentially less.
    """
    grouped: dict[str, dict[str, float]] = {}
    for hit, value in zip(hits, values, strict=True):
        parent = sources.get(hit["id"])
        if parent:
            evidence = grouped.setdefault(parent, {})
            body = " ".join(hit["content"].split())
            evidence[body] = max(value, evidence.get(body, value))
    bonus = {}
    for parent, evidence in grouped.items():
        best = sorted(evidence.values(), reverse=True)[:3]
        if len(best) > 1:
            bonus[parent] = 3.0 * math.log(sum(math.exp((v - best[0]) / 2.0) for v in best))
    return bonus


def cross_rank(
    hits: list[dict],
    logits: list[float],
    *,
    prior: float = 1.5,
    sources: dict[str, str] | None = None,
) -> list[dict]:
    """Use the retrieval score as a bounded prior. Scores are for ranking, not probabilities."""
    values = []
    for hit, logit in zip(hits, logits, strict=True):
        if not math.isfinite(logit) or not math.isfinite(hit["score"]):
            raise ValueError("Nonfinite relevance")
        values.append(logit + prior * (min(1.0, max(0.0, hit["score"])) - 0.5))
    bonuses = source_bonus(hits, values, sources) if sources else {}
    scored = []
    for hit, value in zip(hits, values, strict=True):
        if bonuses:
            value += bonuses.get(sources.get(hit["id"]), 0.0)
        score = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, value))))
        scored.append({**hit, "score": score})
    # Stable ties inherit the deterministic first-stage order.
    return sorted(scored, key=lambda hit: -hit["score"])


def select_sources(query: str, hits: list[dict], sources: dict[str, str], k: int) -> list[dict]:
    """Defer repeated sources unless a new passage addresses an unmet policy requirement."""
    needed = knowledge_requirements(query)
    selected, deferred = [], []
    seen = set()
    for hit in hits:
        source = sources.get(hit["id"], hit["id"])
        text = hit["title"] + " " + hit["content"]
        remaining = [op for op in needed if not supports_operation([op], text)]
        if source in seen and remaining == needed:
            deferred.append(hit)
            continue
        selected.append(hit)
        seen.add(source)
        needed = remaining
        if len(selected) == k:
            return selected
    return selected + deferred[: k - len(selected)]
