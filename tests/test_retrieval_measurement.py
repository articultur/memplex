"""Regression checks for product-path retrieval metrics."""

from types import SimpleNamespace

from benchmarks import paraphrase_eval
from scripts.product_retrieval_baseline import _covered_by_results


def test_unrelated_session_cannot_be_a_hit_even_with_identical_prefix():
    body = "All sessions have the same very long boilerplate introductory text. " * 3
    rows = [SimpleNamespace(func_id="noise", summary=body)]
    assert _covered_by_results(rows, {"noise": "other"}, {"gold": body.lower()}) == set()
    rows.extend([SimpleNamespace(func_id="target", summary="short")] * 2)
    assert _covered_by_results(rows, {"noise": "other", "target": "gold"}, {"gold": body}) == {"gold"}


def test_paraphrase_cli_records_actual_backend_after_default_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPLEX_EMBEDDING_MODEL", "default")
    monkeypatch.setenv("MEMPLEX_AUTO_DENSE_DISABLE", "1")
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DISABLE", "1")
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_DIR", raising=False)
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_MODEL", raising=False)
    monkeypatch.setattr(paraphrase_eval, "QUERIES", paraphrase_eval.QUERIES[:1])
    report = paraphrase_eval.main(["--distractors", "0", "--output", str(tmp_path / "run.json")])
    assert "hashed_lexical" in report["retriever"]
    assert report["embedding_backend"] == "hashed_lexical"
