"""Optional local consensus over reviewed English examples. Never authorizes an action."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from echomind.intent.boundaries import handoff_inquiry
from echomind.intent.contrast import ContrastIndex, Match, contrast_text

# The bank is fitted outside the service. Its examples are never added to the LLM prompt.
FORMAT = "chroma-all-MiniLM-L6-v2-384-v1"
DIM = 384
K = 8
TEMPERATURE = 0.08
SOURCE = {"other", "request", "query", "technical"}
TARGET = {"billing", "complaint", "account", "request", "query", "technical"}
# Confusion pairs have different evidence requirements. The lower values apply
# only after the safeguards below have accepted the message.
PAIR_SHARE = {
    ("query", "billing"): 0.65,
    ("query", "complaint"): 0.65,
}
# A service contact or a hypothetical, negative or conditional action needs its
# own interpretation. The classifier already handles these before and after voting.
_PROTECTED = re.compile(
    r"\b(?:if|unless|not|don['’]?t|no|never|without|agent|supervisor|representative|"
    r"manager|human|customer (?:care|service|support)|live chat|call cent(?:er|re)|ticket)\b",
    re.I,
)
_COMMAND = re.compile(
    r"\b(?:cancel|notify|modify|return|refund|call|connect|order for me|unsubscribe|register|"
    r"pay|withdraw|(?:change|update|edit) (?:the |my )?(?:shipping |delivery )?address|"
    r"(?:place|create|make|submit|book|stop) (?:\w+ ){0,3}(?:order|reservation|booking))\b",
    re.I,
)
_ACTION = re.compile(
    r"\b(?:activate|buy|purchase|order|deliver|resume|start|change|customi[zs]\w*|call|"
    r"make|callback|custom|update|restock|notify|contact|add|send|adjust|modify)\b",
    re.I,
)
_QUESTION = re.compile(r"\b(?:why|is|are|when|do|does|will|where|would|how|what|which)\b", re.I)


def normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def eligible(message: str, label: str) -> bool:
    """The bundled training sources cover Latin-script customer support only."""
    return (
        label in SOURCE
        and len(message) <= 512
        and bool(re.search("[a-zA-Z]", message))
        and not any(ch.isalpha() and not ch.isascii() for ch in message)
        and not _PROTECTED.search(message)
        and not handoff_inquiry(message)
        and not (label == "request" and _COMMAND.search(message))
    )


@dataclass(frozen=True)
class Vote:
    label: str
    share: float
    similarity: float
    match: Match | None = None

    def resolve(self, message: str, original: str) -> str:
        if not eligible(message, original):
            return original
        decision = self._consensus(message, original)
        if self.match is not None:
            return self.match.resolve(" ".join(message.casefold().split()), decision)
        return decision

    def _consensus(self, message: str, original: str) -> str:
        """Require stronger consensus to contradict an existing business category."""
        threshold = PAIR_SHARE.get((original, self.label), 0.65 if original == "other" else 0.85)
        if (
            self.label == original
            or self.label not in TARGET
            or self.similarity < 0.55
            or self.share < threshold
            or (original == "technical" and self.label != "account")
        ):
            return original
        if self.label == "request" and not (
            _COMMAND.search(message) or (_ACTION.search(message) and not _QUESTION.search(message))
        ):
            return original
        return self.label


class IntentSupport:
    """Immutable unit vectors and class names. The encoder is also used by Chroma."""

    def __init__(self, vectors: np.ndarray, labels: np.ndarray, encoder):
        if (
            labels.ndim != 1
            or not K <= len(labels) <= 50_000
            or labels.dtype.kind != "U"
            or not set(labels.tolist()) <= TARGET | {"escalation", "other", "feedback", "greeting"}
            or vectors.shape != (len(labels), DIM)
            or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
        ):
            raise ValueError("Invalid MiniLM intent support bank")
        self.vectors = vectors
        self.labels = labels
        self.vectors.flags.writeable = self.labels.flags.writeable = False
        self.encoder = encoder
        self.contrasts: ContrastIndex | None = None

    @classmethod
    def load(cls, path: Path, *, contrast: bool = False) -> IntentSupport:
        from echomind.retrieval.encoders.compact_minilm import compact_minilm

        with np.load(path, allow_pickle=False) as raw:
            if raw["format"].item() != FORMAT:
                raise ValueError("Incompatible intent support encoder")
            bank = cls(raw["vectors"], raw["labels"], compact_minilm())
        # A missing model must fail startup, not trigger a download on a chat request.
        folder = bank.encoder.DOWNLOAD_PATH / bank.encoder.EXTRACTED_FOLDER_NAME
        required = (
            "config.json",
            "model.onnx",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "vocab.txt",
        )
        if not all((folder / name).is_file() for name in required):
            raise ValueError("Prepare the Chroma MiniLM model before loading intent support")
        bank.vote("Check order status")
        if contrast:
            bank.contrasts = ContrastIndex(bank.encoder, normalize, DIM)
        return bank

    def vote(self, message: str) -> Vote:
        text = normalize(message)
        masked = normalize(contrast_text(message.casefold())) if self.contrasts else text
        batch = [text] if masked == text else [text, masked]
        vectors = np.asarray(self.encoder(batch), dtype=np.float32)
        if vectors.shape != (len(batch), DIM) or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-4
        ):
            raise ValueError("Invalid intent query embedding")
        vector = vectors[0]
        # Stable ties and no BLAS thread pool for tiny batches.
        similarity = np.einsum("ij,j->i", self.vectors, vector)
        top = np.argsort(-similarity, kind="stable")[:K]
        best = float(similarity[top[0]])
        weights = np.exp((similarity[top] - best) / TEMPERATURE)
        totals: dict[str, float] = {}
        for key, weight in zip(top, weights, strict=True):
            name = str(self.labels[key])
            totals[name] = totals.get(name, 0.0) + float(weight)
        winner = max(totals, key=totals.__getitem__)
        match = self.contrasts.match(vectors[-1]) if self.contrasts else None
        return Vote(winner, totals[winner] / sum(totals.values()), best, match)
