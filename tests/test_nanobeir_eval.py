"""Ranking checks independent of optional Parquet readers and public datasets."""
import math
from collections.abc import Iterator

import pytest

from benchmarks.metrics import ndcg_at_k, precision_at_k, recall_at_k


def test_missing_relevant_documents_still_contribute_to_ideal_dcg():
    expected = ["a", "b", "a"]
    assert ndcg_at_k(["a", "x"], expected, 2) == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert ndcg_at_k(["x", "a"], expected, 2) == pytest.approx(1 / (1 + math.log2(3)))
    assert ndcg_at_k(["a", "b"], expected, 2) == 1.0
    assert ndcg_at_k(["x"], [], 1) == 0.0


def test_duplicate_hits_consume_positions_without_repeated_credit():
    repeated = ["a", "a", "b"]
    assert precision_at_k(repeated, ["a"], 2) == .5
    assert recall_at_k(repeated, ["a", "b"], 2) == .5
    assert ndcg_at_k(repeated, ["a", "b"], 3) == pytest.approx(1.5 / (1 + 1 / math.log2(3)))


def test_graded_gain_uses_best_available_label_at_cutoff():
    grades = {"a": 1, "b": 3, "c": 0}
    assert ndcg_at_k(["a", "b"], ["a", "b"], 1, grades.get) == pytest.approx(1 / 3)
    assert ndcg_at_k(["c", "a"], ["a", "b"], 2, grades.get) < .25
    for invalid in [-1, float("inf"), float("nan")]:
        with pytest.raises(ValueError, match="gain"):
            ndcg_at_k(["a"], ["a"], 1, lambda _, value=invalid: value)


def _documents() -> Iterator[tuple[str, str]]:
    for document_id in ("case/A", "Case-A", "case-a"):
        yield document_id, "Identical excerpt covering the amber kite."


def test_nanobeir_keeps_blank_abstracts_in_the_denominator(monkeypatch):
    from benchmarks.nanobeir_eval import corpus, evaluate

    monkeypatch.setenv("MEMPLEX_EMBEDDING_MODEL", "hashed")
    docs = [("a", "amber kite"), ("b", "")]
    pairs = [("q", "a"), ("q", "b")]
    with pytest.raises(ValueError):
        corpus(docs, [("q", "   ")], pairs)
    report = evaluate(corpus(docs, [("q", "amber")], pairs), bm25=True)
    assert report["empty_docs"] == report["empty_relevant_docs"] == 1
    assert report["docs"] == 2 and report["bm25"]["recall"] == .5
    assert report["warm_p95_ms"] is None


def test_nanobeir_preserves_external_ids_and_rejects_incomplete_labels():
    from benchmarks.nanobeir_eval import corpus

    pairs = [("q1", "case/A"), ("q1", "Case-A")]
    questions = [("q1", "amber kite")]
    data = corpus(_documents(), questions, pairs)
    assert len(data.docs) == 3 and len(data.labels["q1"]) == 2
    for labels in ([], [("unknown", "Case-A")], [("q1", "missing")]):
        with pytest.raises(ValueError):
            corpus(_documents(), questions, labels)
    with pytest.raises(ValueError):
        corpus([*_documents(), ("Case-A", "another")], questions, pairs)
    with pytest.raises(ValueError):
        corpus(_documents(), questions * 2, pairs)


def test_nanobeir_through_real_service_counts_all_queries_and_checks_runtime(monkeypatch, tmp_path):
    from benchmarks.nanobeir_eval import corpus, evaluate

    monkeypatch.setenv("MEMPLEX_EMBEDDING_MODEL", "hashed")
    monkeypatch.setenv("MEMPLEX_STORAGE_PATH", str(tmp_path / "not-the-benchmark"))
    data = corpus(_documents(), [("q1", "amber kite"), ("q2", "amber")],
                  [("q1", "Case-A"), ("q1", "case-a"), ("q2", "case/A")])
    report = evaluate(data, require_backend="hashed_lexical", bm25=True)
    assert report["docs"] == 3 and report["n"] == 2
    assert report["backend"] == "hashed_lexical"
    assert report["service"]["recall"] == report["bm25"]["recall"] == 1.0
    assert len(report["queries"]) == 2
    assert [r["qid"] for r in report["queries"]] == ["q1", "q2"]
    assert not (tmp_path / "not-the-benchmark").exists()
    with pytest.raises(ValueError, match="backend"):
        evaluate(data, require_backend="local_onnx")
