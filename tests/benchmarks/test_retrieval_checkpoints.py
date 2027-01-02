"""Test the actual model adapters on tiny, randomly initialized local checkpoints.

Only the temporary files in the fixture have test digests. Never download a model.
These tests check serialization, padding, batch order and timeouts, not quality.
"""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from echomind.retrieval.catalog import models as catalog
from echomind.retrieval.encoders import e5 as e5
from echomind.retrieval.encoders import reranker as bge


@pytest.fixture
def nn(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield torch, transformers


def pin(monkeypatch, folder, files):
    for name in files:
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        monkeypatch.setitem(files, name, digest)


@pytest.mark.parametrize("encoder", [True, False])
def test_catalog_strict_loading_and_batched_predictions(tmp_path, monkeypatch, nn, encoder):
    torch, hf = nn
    config = hf.BertConfig(
        vocab_size=10,
        hidden_size=768 if encoder else 16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=32,
        num_labels=1,
    )
    (tmp_path / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n茶\n壶\n杯\n大\n小\n", encoding="utf-8"
    )
    config.to_json_file(tmp_path / "config.json")
    if encoder:
        cls = catalog.CatalogEncoder
        model = hf.BertModel(config, add_pooling_layer=False)
        state = {f"bert.{k}": v for k, v in model.state_dict().items()}
    else:
        cls = catalog.CatalogReranker
        state = hf.BertForSequenceClassification(config).state_dict()
    state["bert.embeddings.position_ids"] = torch.arange(32).unsqueeze(0)
    weights = tmp_path / "pytorch_model.bin"
    torch.save(state, weights)
    pin(monkeypatch, tmp_path, catalog.FILES[cls.role])
    with pytest.raises(ValueError, match="device"):
        cls(tmp_path, device="invalid")
    instance = cls(tmp_path)
    assert not instance.model.training
    if encoder:
        texts = ["大茶壶", "杯"]
        together = instance(texts)
        assert np.asarray(together).shape == (2, 768)
        np.testing.assert_allclose(together, [instance.query(t) for t in texts], atol=1e-6)
    else:
        hits = [{"title": "大茶壶", "content": "茶"}, {"title": "杯", "content": ""}]
        together = instance.score("茶杯", hits)
        solo = [instance.score("茶杯", [h])[0] for h in hits]
        np.testing.assert_allclose(together, solo, atol=1e-6)
    # A truncated file must be rejected before deserialization.
    weights.write_bytes(b"partial")
    with pytest.raises(ValueError, match="pytorch_model.bin"):
        cls(tmp_path)


@pytest.mark.parametrize("encoder", [True, False])
def test_xlm_local_batch_parity_and_timeout_recovery(tmp_path, monkeypatch, nn, encoder):
    from tokenizers import Tokenizer, models, pre_tokenizers

    _, hf = nn
    config = hf.XLMRobertaConfig(
        vocab_size=8,
        hidden_size=1024 if encoder else 16,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=16,
        max_position_embeddings=96,
        num_labels=1,
    )
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "when", "hours", "opening", "today"]
    tokenizer = Tokenizer(models.WordLevel(dict(zip(tokens, range(8), strict=True)), "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    if encoder:
        hf.XLMRobertaModel(config).save_pretrained(tmp_path, safe_serialization=True)
        cls, files = e5.E5Encoder, e5.FILES
    else:
        hf.XLMRobertaForSequenceClassification(config).save_pretrained(
            tmp_path, safe_serialization=True
        )
        cls, files = bge.BgeReranker, bge.FILES
    pin(monkeypatch, tmp_path, files)
    with pytest.raises(ValueError, match="device"):
        cls(tmp_path, device="invalid")
    instance = cls(tmp_path)
    assert not instance.model.training
    texts = ["opening hours today", "when"]
    if encoder:
        together = instance(texts)
        assert np.asarray(together).shape == (2, 1024)
        np.testing.assert_allclose(together, [instance([t])[0] for t in texts], atol=1e-6)
    else:
        hits = [{"title": "", "content": t} for t in texts]
        with instance._lock, pytest.raises(TimeoutError, match="busy"):
            instance.score("hours", hits)
        with monkeypatch.context() as patch:
            clock = iter([0, 4])
            patch.setattr(bge, "time", SimpleNamespace(monotonic=lambda: next(clock)))
            with pytest.raises(TimeoutError, match="out of time"):
                instance.score("hours", hits)
        assert not instance._lock.locked()
        together = instance.score("hours", hits)
        solo = [instance.score("hours", [h])[0] for h in hits]
        np.testing.assert_allclose(together, solo, atol=1e-6)
