"""Reproduce RAGRouter on the authors' WebQ split. No local generative models.

Run explicitly in the optional research environment, never on application import.
The only pretrained weights are MiniLM and MPNet encoders. The response labels
come from the released CSVs. See docs/REFERENCES.md for the pinned downloads.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace

from echomind.retrieval.routing import cheapest_within

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/benchmarks/ragrouter-reference"
ENCODERS = SOURCE.parent / "ragrouter-encoders"
REVISION = "808fef7568443e41394ea8197112b1a9c24e5ca1"
SOURCE_SHA = "782ba5370f9c1942006f0e770b4dfcb7cc82aad352971e63880be6e92563f5eb"
DATA_SHA = "c677a3691d7f908b7762897bdd216a0ea9915c5783eb89443400b03e28dcb64e"
MPNET = "all-mpnet-base-v2"
MINILM = "ms-marco-MiniLM-L12-v2"
REPOSITORIES = {
    MPNET: ("sentence-transformers", "e8c3b32edf5434bc2275fc9bab85f82640a19130"),
    MINILM: ("cross-encoder", "7b0235231ca2674cb8ca8f022859a6eba2b1c968"),
}
WEIGHTS = {
    MPNET: (
        "78c0197b6159d92658e319bc1d72e4c73a9a03dd03815e70e555c5ef05615658",
        "db91e50b60787d5f73bf360208cab7480c055624574e139225a1223f4f972573",
    ),
    MINILM: (
        "1ed84b90cdf3518f76ec9bb93a16f97887eea7c4e7ee5dfb03cc297e394fbbc3",
        "ebda4116e1556ef24d04b5d524d729c8dab6cf0c3f63245a85120b1a64d80ce8",
    ),
}
# Paper Table 1 in data/model_map.json ID order. ID 10 is not in table position 10.
# These are reference latency estimates, never measurements of the user's provider.
LATENCY = (
    24.54,
    20.47,
    24.79,
    31.80,
    81.82,
    142.67,
    80.83,
    26.13,
    177.37,
    199.61,
    24.39,
    175.42,
    156.26,
    1610.00,
    1970.00,
)
ORDER = sorted(range(15), key=LATENCY.__getitem__)
MARGINS = (0.0, 0.01, 0.025, 0.05, 0.1)
META = (
    "config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
ARCHIVE = ROOT / "docs/evidence/routing/webq.json"
TEST_LABELS_SHA = "95491f47a9732d42725e22acf5c29cb516bf65a3618cbd585e6bc5679a0648a4"
TRAIN_CORRECT = (396, 314, 340, 280, 446, 406, 334, 377, 441, 474, 328, 511, 487, 467, 484)


def digest(base, files):
    h = hashlib.sha256()
    for file in sorted(files, key=lambda f: f.as_posix()):
        h.update(file.relative_to(base).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def check_source(base=SOURCE, models=ENCODERS):
    if digest(base, (base / "src").glob("*.py")) != SOURCE_SHA:
        raise ValueError("Unexpected RAGRouter source")
    if digest(base, (f for f in (base / "data").rglob("*") if f.is_file())) != DATA_SHA:
        raise ValueError("Unexpected RAGRouter dataset")
    for name, (weights, config) in WEIGHTS.items():
        path = models / name
        with (path / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != weights:
                raise ValueError("Unexpected encoder weights")
        if digest(path, [path / m for m in META]) != config:
            raise ValueError("Unexpected tokenizer or configuration")


def download_encoders():
    from huggingface_hub import snapshot_download

    for name, (owner, revision) in REPOSITORIES.items():
        snapshot_download(
            f"{owner}/{name}",
            revision=revision,
            local_dir=ENCODERS / name,
            allow_patterns=[*META, "model.safetensors"],
            token=False,
        )


def upstream():
    """Load just the four audited sources into this dedicated research process."""
    check_source()
    for name in ("utils", "dataset", "model", "main"):
        spec = importlib.util.spec_from_file_location(name, SOURCE / "src" / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


class Trim:
    """Discard only trailing ALL-padding columns, with the original 512-token limit."""

    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            for encoding in batch[:3]:
                stop = int(encoding["attention_mask"].nonzero()[:, 1].max()) + 1
                for k, v in encoding.items():
                    encoding[k] = v[:, :stop].contiguous()
            yield batch


def selected(scores, margin):
    return ORDER[cheapest_within([scores[i] for i in ORDER], margin)]


def metrics(records):
    n = len(records)
    result = {}
    for name in records[0]["choices"]:
        choices = [r["choices"][name] for r in records]
        result[name] = {
            "correct": sum(c[1] for c in choices),
            "total": n,
            "table_ms": round(sum(LATENCY[c[0]] for c in choices) / n, 3),
        }
    result["oracle_correct"] = sum(r["oracle"] for r in records)
    result["batch_choice_changes"] = sum(
        r["choices"]["router"][0] != r["choices"]["single"][0] for r in records
    )
    return result


def attach_results(report, result_dir):
    """Store only numeric outputs from the authors' CSV. No question text or weights."""
    with (result_dir / "res-webq-10.csv").open(encoding="utf-8-sig", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    if len(pairs) != 240 * 15:
        raise ValueError("Incomplete epoch")
    for i, row in enumerate(report["rows"]):
        items = pairs[15 * i : 15 * (i + 1)]
        row["scores"] = [float(p["pred"]) for p in items]
        row["labels"] = "".join(str(int(float(p["label"]))) for p in items)
    return report


def validate(report):
    if (report["revision"], report["source"], report["data"]) != (REVISION, SOURCE_SHA, DATA_SHA):
        raise ValueError("Reference drift")
    rows = report["rows"]
    if [r["query"] for r in rows] != list(range(1000, 1240)):
        raise ValueError("Wrong WebQ split")
    if len(report["epoch_correct"]) != 10 or report["seed"] != 42 or report["train_size"] != 1000:
        raise ValueError("Incompatible training run")
    if report["fixed_id"] != max(range(15), key=TRAIN_CORRECT.__getitem__):
        raise ValueError("Fixed model was not chosen on train")
    if report["batch_size"] != 64 or report["dataset"] != "webq_local":
        raise ValueError("Unexpected evaluation")
    labels = "".join(row["labels"] for row in rows)
    if hashlib.sha256(labels.encode()).hexdigest() != TEST_LABELS_SHA:
        raise ValueError("Incorrect public labels")
    expected = {"fixed", "router", "single", "query_only"} | {f"margin_{m}" for m in MARGINS}
    for row in rows:
        scores = row["scores"]
        if len(scores) != 15 or any(not 0 <= p <= 1 for p in scores):
            raise ValueError("Invalid router scores")
        if len(row["labels"]) != 15 or row["oracle"] != ("1" in row["labels"]):
            raise ValueError("Invalid upper bound")
        if set(row["choices"]) != expected or type(row["oracle"]) is not bool:
            raise ValueError("Incomplete choices")
        seen = {}
        for idx, ok in row["choices"].values():
            if (
                type(idx) is not int
                or not 0 <= idx < 15
                or type(ok) is not bool
                or ok != (row["labels"][idx] == "1")
                or (ok and not row["oracle"])
            ):
                raise ValueError("Invalid choice")
            if seen.setdefault(idx, ok) != ok:
                raise ValueError("Same model, conflicting label")
        if row["choices"]["fixed"][0] != report["fixed_id"]:
            raise ValueError("Changing fixed model")
        if row["choices"]["router"][0] != max(range(15), key=scores.__getitem__):
            raise ValueError("Wrong top model")
        for margin in MARGINS:
            if row["choices"][f"margin_{margin}"][0] != selected(scores, margin):
                raise ValueError("Wrong efficient route")
        costs = [LATENCY[row["choices"][f"margin_{m}"][0]] for m in MARGINS]
        if costs != sorted(costs, reverse=True):
            raise ValueError("Invalid cost curve")
    summary = metrics(rows)
    if summary != report["metrics"] or report["epoch_correct"][-1] != summary["router"]["correct"]:
        raise ValueError("Reproduction metrics mismatch")
    return summary


def chunked_encoder(forward, torch, size):
    """Checkpoint independent rows, then reassemble before the authors' attention."""
    from torch.utils.checkpoint import checkpoint

    def encode(inputs):
        outputs = []
        for start in range(0, len(inputs["input_ids"]), size):
            chunk = {k: v[start : start + size] for k, v in inputs.items()}
            if torch.is_grad_enabled():
                output = checkpoint(forward, chunk, use_reentrant=False)
            else:
                output = forward(chunk)
            outputs.append(output.float())
        return torch.cat(outputs, dim=0)

    return encode


def train(folder, *, mixed=False):
    os.environ.update(
        {
            "HF_HUB_OFFLINE": "1",
            "USE_HUB_KERNELS": "NO",
            "DISABLE_KERNEL_MAPPING": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TRANSFORMERS_VERBOSITY": "error",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    ref = upstream()
    torch = ref.torch
    import transformers
    from torch.utils.data import DataLoader

    torch.set_num_threads(4)
    ref.setup_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.73)
    print("Device", device, "loading two frozen-base encoders", flush=True)
    kwargs = dict(local_files_only=True, trust_remote_code=False)
    cross = ref.AutoModelForSequenceClassification.from_pretrained(
        ENCODERS / MINILM, use_safetensors=True, **kwargs
    )
    cross_tok = ref.AutoTokenizer.from_pretrained(ENCODERS / MINILM, **kwargs)
    base = ref.AutoModel.from_pretrained(ENCODERS / MPNET, use_safetensors=True, **kwargs)
    tok = ref.AutoTokenizer.from_pretrained(ENCODERS / MPNET, **kwargs)
    with chdir(SOURCE):
        training, test = ref.get_dataloader(
            tokenizer=tok,
            tokenizer_all=cross_tok,
            batch_size=64,
            data_type="webq",
            task_type="local",
        )
    for data in (training.dataset, test.dataset):
        if any(r["query_id"] != u["query_id"] for r, u in zip(data.data, data.datao, strict=True)):
            raise ValueError("Mismatched paired labels")
    fixed = max(range(15), key=lambda i: sum(r[str(i)] for r in training.dataset.data))
    model = ref.RAGRouter(
        num_models=15,
        model_embedding_dim=768,
        text_encoder=cross,
        query_encoder=base,
        doc_encoder=base,
    ).to(device)
    ref.args = SimpleNamespace(
        num_epochs=10,
        learning_rate=5e-5,
        lambda1=2.0,
        tau=0.2,
        gamma=0.95,
        num_models=15,
        id="webq",
    )
    # Upstream saves ten full pickled encoders. Retain the evaluation CSVs instead.
    ref.torch = SimpleNamespace(**vars(torch))
    ref.torch.save = lambda *args, **kwargs: None
    ref.tqdm = lambda loader: loader
    result_dir = folder / "results/webq"
    result_dir.mkdir(parents=True, exist_ok=False)
    for encoder in (model.query_encoder, model.doc_encoder, model.text_encoder):
        if mixed:
            encoder.forward = torch.autocast(device_type=device.type, dtype=torch.bfloat16)(
                encoder.forward
            )
        encoder.forward = chunked_encoder(encoder.forward, torch, 8)
    print("Training", len(training.dataset), len(test.dataset), "fixed ID", fixed, flush=True)
    with chdir(folder):
        ref.train(model, Trim(training), Trim(test), device)
    epochs = []
    for epoch in range(1, 11):
        data = ref.read_csv(result_dir / f"res-webq-{epoch}.csv")
        epochs.append(
            round(ref.eval_router(data, all=len(test.dataset), num_models=15) * len(test.dataset))
        )

    def predict(loader):
        xs, qs = [], []
        model.eval()
        with torch.no_grad():
            for text, q, doc, _, _ in Trim(loader):
                x1, x0 = model(text.to(device), q.to(device), doc.to(device))
                xs.extend(torch.sigmoid(x1).cpu().tolist())
                qs.extend(torch.sigmoid(x0).cpu().tolist())
        return xs, qs

    default, query = predict(test)
    singles, _ = predict(DataLoader(test.dataset, batch_size=1, shuffle=False, num_workers=0))
    records = []
    for row, x, q, one in zip(test.dataset.data, default, query, singles, strict=True):
        # Every arm is graded on the same RAG label, including the query-only selector.
        def pick(scores):
            return max(range(15), key=scores.__getitem__)

        ids = {"fixed": fixed, "router": pick(x), "single": pick(one), "query_only": pick(q)}
        ids.update({f"margin_{m}": selected(x, m) for m in MARGINS})
        records.append(
            {
                "query": int(row["query_id"]),
                "oracle": any(row[str(i)] for i in range(15)),
                "choices": {name: [idx, bool(row[str(idx)])] for name, idx in ids.items()},
            }
        )
    report = {
        "revision": REVISION,
        "source": SOURCE_SHA,
        "data": DATA_SHA,
        "dataset": "webq_local",
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "peak_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "mixed_encoders": mixed,
        "encoder_chunk": 8,
        "batch_size": 64,
        "seed": 42,
        "train_size": len(training.dataset),
        "fixed_id": fixed,
        "epoch_correct": epochs,
        "metrics": metrics(records),
        "rows": records,
    }
    attach_results(report, result_dir)
    validate(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", type=Path, help="New scratch folder for a ten-epoch run")
    group.add_argument("--check", action="store_true", help="Validate local research files")
    group.add_argument(
        "--fetch-encoders", action="store_true", help="Download the two pinned public encoders"
    )
    parser.add_argument("--mixed", action="store_true", help="Optional bfloat16 encoder compute")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if args.check or args.fetch_encoders:
        if args.fetch_encoders:
            download_encoders()
        check_source()
        print("Verified source, historical labels and encoders")
        return
    if args.train:
        if args.archive.exists():
            parser.error("Choose an unused output path")
        report = train(args.train.resolve(), mixed=args.mixed)
        args.archive.parent.mkdir(exist_ok=True, parents=True)
        with args.archive.open("x", encoding="utf8") as out:
            json.dump(report, out, separators=(",", ":"))
            out.write("\n")
    else:
        report = json.loads(args.archive.read_bytes())
    print(json.dumps(validate(report), indent=2))


if __name__ == "__main__":
    main()
