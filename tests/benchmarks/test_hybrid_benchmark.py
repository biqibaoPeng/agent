import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

from benchmarks.retrieval import compare_rag_chat as chat
from benchmarks.retrieval import hybrid_benchmark as bench
from benchmarks.retrieval import retrieval_corpus as corpus
from benchmarks.retrieval import verify_qudar


def test_metrics_multilabel_deduplication_and_empty_outcomes():
    doc_ids = bench.document_ids([{"id": "x:y:0"}, {"id": "x:y:1"}, {"id": "z:0"}], True)
    assert doc_ids == ["x:y", "z"]
    rows = [
        ["a", ["x:y", "s"], {"rank": doc_ids}],
        ["b", ["z"], {"rank": ["x", "z"]}],
        ["c", ["w"], {"rank": []}],
        ["d", [], {"rank": []}],
        ["e", [], {"rank": ["bad"]}],
    ]
    m = bench.score(rows, "rank", 3)
    assert m["answerable"] == 3 and m["out_of_scope"] == 2 and m["rejected"] == 1
    assert m["hit@1"] == pytest.approx(1 / 3)
    assert m["recall@3"] == m["mrr@3"] == 0.5
    assert m["ndcg@3"] == pytest.approx((1 / (1 + 1 / 1.5849625) + 1 / 1.5849625) / 3)
    assert bench.score(rows[-2:], "rank", 3)["hit@1"] is None
    with pytest.raises(ValueError, match="no cases"):
        bench.score([], "rank", 2)
    with pytest.raises(ValueError, match="duplicate"):
        bench.score([["a", ["x"], {"rank": ["x", "x"]}]], "rank", 2)
    with pytest.raises(ValueError, match="excess"):
        bench.score(rows, "rank", 1)


def test_paired_changes_exclude_unanswerable_and_use_shared_draws():
    rows = [
        ["1", ["x"], {"a": ["z"], "b": ["x"]}],
        ["2", ["z"], {"a": ["z"], "b": []}],
        ["3", ["y"], {"a": [], "b": ["y"]}],
        ["4", [], {"a": [], "b": ["z"]}],
    ]
    assert bench.transitions(rows, "a", "b") == {"corrected": 2, "regressed": 1}
    assert bench.paired_ndcg(rows, 10, "a", "a") == {"delta": 0.0, "ci95": [0.0, 0.0]}
    paired = bench.paired_ndcg(rows, 10, "a", "b")
    assert paired["delta"] == pytest.approx(1 / 3) and paired["ci95"] == [-1.0, 1.0]
    with pytest.raises(ValueError, match="answerable"):
        bench.paired_ndcg(rows[-1:], 10, "a", "b")


def test_smoke_cli_checks_reject_damaged_or_incomplete_reports(tmp_path, monkeypatch):
    argv = ["hybrid_benchmark", "--dataset", "smoke", "--directory", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    monkeypatch.setattr(sys, "argv", argv + ["--verify", "--check-splits"])
    bench.main()
    path = tmp_path / "smoke_ngram.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="dataset changed"):
        bench.verify(dict(report, queries_sha256="xxx"), check_splits=True)
    with pytest.raises(ValueError, match="inconsistent metrics"):
        bench.verify(dict(report, metrics={}))
    with pytest.raises(ValueError, match="duplicate or missing"):
        bench.verify(dict(report, count=22, rows=report["rows"][:-1]))
    with pytest.raises(ValueError, match="cutoff"):
        bench.verify(dict(report, k=10))
    report["rows"][0][2].pop("proposed")
    with pytest.raises(ValueError, match="missing strategies"):
        bench.verify(report)


@pytest.mark.parametrize("name", bench.INTERNAL)
def test_full_internal_splits(name):
    cases = bench.questions(name)
    assert len(cases) == bench.EXPECTED_ROWS[name]
    assert len(set(qid for qid, _, _ in cases)) == len(cases)
    assert any(not gold for _, _, gold in cases)


def test_fiqa_test_only_join_and_resumable_index(tmp_path, monkeypatch):
    path = tmp_path / "fiqa.zip"
    monkeypatch.setattr(corpus, "FIQA", path)
    monkeypatch.setattr(corpus, "SCRATCH", tmp_path / "indices")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "fiqa/corpus.jsonl",
            "\n".join(
                json.dumps({"_id": key, "title": "", "text": text})
                for key, text in [("A", "x" * 700), ("B", "x" * 700), ("E", " ")]
            ),
        )
        z.writestr("fiqa/queries.jsonl", '{"_id":"test","text":"a"}\n{"_id":"train","text":"b"}')
        z.writestr(
            "fiqa/qrels/test.tsv",
            "query-id\tcorpus-id\tscore\ntest\tA\t1\ntest\tB\t1\ntest\tE\t0\n",
        )
    with pytest.raises(ValueError, match="unexpected dataset version"):
        corpus.read_queries("fiqa")
    monkeypatch.setitem(corpus.DIGESTS, path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    assert corpus.read_queries("fiqa") == [("test", "a", ["A", "B"])]
    for _ in range(2):
        corpus.build("fiqa", local=True)
        info = json.loads((corpus.index_path("fiqa", True) / "complete.json").read_text())
        assert (info["documents"], info["chunks"], info["empty"]) == (3, 4, 1)
    with pytest.raises(ValueError, match="neural"):
        corpus.build("fiqa", True, cuda=True)
    # A completion marker alone must never let the benchmark create and seed
    # an empty replacement collection.
    (tmp_path / "complete.json").write_text(json.dumps(info), encoding="utf-8")
    monkeypatch.setattr(bench, "index_path", lambda *args: tmp_path)
    with pytest.raises(ValueError, match="missing persisted"):
        bench.run(["fiqa"], True, tmp_path)


def test_reject_unverified_reference_source_before_loading(tmp_path):
    source = tmp_path / "src" / "qudar" / "fusion.py"
    source.parent.mkdir(parents=True)
    source.write_text("raise AssertionError('unverified reference ran')", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected"):
        verify_qudar.reference(tmp_path, "fusion")
    assert len(list(verify_qudar.fixtures(n=4))) == 6


def test_archived_ranks_recompute():
    folder = Path(__file__).resolve().parents[2] / "docs" / "evidence" / "rag"
    if not folder.exists():
        pytest.skip("The development image omits archived evidence")
    assert {file.stem for file in folder.glob("*.json")} >= {
        f"{dataset}_{encoder}" for dataset in bench.INTERNAL for encoder in ("ngram", "minilm")
    }
    for file in folder.glob("*.json"):
        report = json.loads(file.read_text(encoding="utf-8"))
        bench.verify(report, check_splits=report["dataset"] in bench.INTERNAL)
    for name in ("rag_chat.json", "rag_chat_before_guidance.json"):
        reports = json.loads((folder.parent / name).read_text(encoding="utf-8"))
        chat.verify(reports)
        assert json.loads(chat.format_reports(reports)) == reports


def test_chat_counts_explicit_citations_separately_from_rank():
    prediction = {"sources": ["a", "b"], "citations": ["b"], "retrieved": True, "intent": "query"}
    rows = [["1", ["a"], {arm: prediction.copy() for arm in chat.ARMS}]]
    result = chat.summarize(rows)
    assert result["rrf"]["hit@1"] == 1
    assert result["rrf"]["cited_expected"] == 0
    rows[0][2]["rrf"]["citations"] = ["unavailable"]
    with pytest.raises(ValueError, match="unavailable"):
        chat.summarize(rows)
