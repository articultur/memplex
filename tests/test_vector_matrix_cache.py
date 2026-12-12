"""Lite must reuse numerical work without retaining obsolete rankings."""
import pytest

from memplex.storage.lite.vector_index import VectorSearchIndex, _batch_cosine


class _Basis:
    def embed_query(self, text):
        return [1.0, 0.0] if text == "left" else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def test_lexical_vector_backend_is_detected_on_replacement():
    from types import SimpleNamespace

    index = VectorSearchIndex()
    assert not index.hashed_lexical
    index.set_embedder(SimpleNamespace(backend_kind="hashed_lexical"))
    assert index.hashed_lexical
    index.set_embedder(SimpleNamespace(backend_kind="local_onnx"))
    assert not index.hashed_lexical


def test_overlapping_hash_features_do_not_count_as_independent_dense_evidence():
    from memplex.models import SearchResult
    from memplex.storage.lite.store import LiteMemoryStore

    def fuse(*, hashed, include_words=True):
        exact = SearchResult("doc", "", "", 0.7, "saffron inventory at Dublin")
        incidental = SearchResult("other", "", "", 0.35, "inventory of paperback books")
        hash_hit = SearchResult("other", "", "", 0.58, "inventory of paperback books")
        return LiteMemoryStore._fuse_search_legs(
            [[exact, incidental] if include_words else [], [hash_hit]], 2, hashed_lexical=hashed
        )

    assert [r.func_id for r in fuse(hashed=False)] == ["other", "doc"]
    assert [r.func_id for r in fuse(hashed=True)] == ["doc", "other"]
    only = fuse(hashed=True, include_words=False)
    assert [(r.func_id, r.relevance_score) for r in only] == [("other", 1.0)]


def test_repeated_procedure_titles_keep_step_signal_only_in_uniform_trajectory_pools():
    from memplex.models import SearchResult
    from memplex.storage.lite.store import LiteMemoryStore

    def first(domain):
        header = SearchResult("a", "Export logs", domain, .7, "Open dashboard")
        detail = SearchResult("b", "Export logs", "error-gotcha", .35, "Check export error")
        support = SearchResult("b", "Export logs", "error-gotcha", .58, "Check export error")
        rows = LiteMemoryStore._fuse_search_legs([[header, detail], [support]], 2, hashed_lexical=True)
        return rows[0].func_id

    assert first("procedure") == "b"
    assert first("general") == "a"


def test_repeated_search_reuses_matrix_and_honors_edits_subsets_and_model_changes(monkeypatch):
    np = pytest.importorskip("numpy")
    calls = []
    real_sqrt = np.sqrt

    def count_norms(values):
        if getattr(values, "ndim", 0) == 1:
            calls.append(len(values))
        return real_sqrt(values)

    monkeypatch.setattr(np, "sqrt", count_norms)
    index = VectorSearchIndex()
    index.set_embedder(_Basis())
    docs = [("a", "left"), ("c", "right"), ("b", "right")]
    assert index.search(docs, "left", 1) == [("a", 1.0)]
    assert index.search(docs, "right", 2) == [("b", 1.0), ("c", 1.0)]
    assert calls == [3]
    docs[0] = ("a", "right")
    assert all(s == 0 for _, s in index.search(docs, "left", 3))
    assert index.search(docs[1:], "right", 4) == [("b", 1.0), ("c", 1.0)]
    index.set_embedder(_Basis())
    assert index.search(docs[1:], "right", 1) == [("b", 1.0)]
    assert calls == [3, 3, 2, 2]


def test_mutating_a_returned_vector_cannot_change_future_cosines(tmp_path):
    from memplex.models import Function
    from memplex.storage.lite.store import LiteMemoryStore

    store = LiteMemoryStore(path=tmp_path / "m.json")
    store.set_embedder(_Basis())
    store.add(Function(id="a", name="left", domain="word"), None)
    hit = store.vector_search("right", top_k=1)[0]
    hit.vector_cache[:] = [1.0, 0.0]
    assert store._vector_index.cached_vector("a", "left word") == [0.0, 1.0]
    assert store.vector_search("right", top_k=1)[0].vector_cache == [0.0, 1.0]


def test_mixed_dimensions_and_zero_rows_do_not_disturb_matrix_alignment():
    vectors = {"skip": [1.0], "z": [0.0, 0.0], "opposite": [-1.0, 0.0], "a": [3.0, 4.0]}
    assert _batch_cosine([1.0, 0.0], vectors) == [("z", 0.0), ("opposite", 0.0), ("a", 0.6)]


def test_sparse_content_change_under_same_id_refreshes_weights():
    class Sparse:
        def embed_sparse_batch(self, texts):
            return [{text: 1.0} for text in texts]

    index = VectorSearchIndex()
    index.set_embedder(Sparse())
    assert index.sparse_search([("a", "red")], "red", 1) == [("a", 1.0)]
    assert index.sparse_search([("a", "green")], "red", 1) == []
    assert index.sparse_search([("a", "green")], "green", 1) == [("a", 1.0)]


def test_dense_leg_does_not_backfill_unusable_queries():
    class Unsupported:
        is_dense = True

        def embed_query(self, _text):
            return [0.0, 0.0]

        def embed_documents(self, _texts):
            pytest.fail("All-zero query must not spend a document embedding batch")

    index = VectorSearchIndex()
    index.set_embedder(Unsupported())
    assert not index.search([("a", "report")], "question", top_k=1)


def test_large_candidate_sets_are_batched_exact_and_isolated_across_scopes(monkeypatch):
    import memplex.storage.lite.vector_index as vi

    pytest.importorskip("numpy")
    monkeypatch.setattr(vi, "_MAX_MATRIX_BYTES", 64)
    calls = []

    class Encoder(_Basis):
        def embed_documents(self, texts):
            calls.append(tuple(texts))
            return super().embed_documents(texts)

    index = vi.VectorSearchIndex()
    index.set_embedder(Encoder())
    docs = [(f"d{i:04}", "left" if i % 2 else "right") for i in range(2400)]
    assert index.search(docs, "left", 2) == [("d0001", 1.0), ("d0003", 1.0)]
    assert max(map(len, calls)) <= 1024
    assert sum(map(len, calls)) == len(docs)
    calls.clear()
    assert index.search(docs[10:][::-1], "right", 2) == [("d0010", 1.0), ("d0012", 1.0)]
    assert index.search([docs[2]], "left", 1) == [("d0002", 0.0)]
    assert not calls
    docs[1] = ("d0001", "right")
    assert index.search(docs, "right", 3) == [("d0000", 1.0), ("d0001", 1.0), ("d0002", 1.0)]
    assert calls == [("right",)]
    assert index.cached_vector("d0001", "left") is None
    assert index.cached_vector("d0001", "right") == [0.0, 1.0]
    exposed = index.cached_vector("d0002", "right")
    exposed[0] = 7.0
    assert index.cached_vector("d0002", "right") == [0.0, 1.0]
    index.set_embedder(Encoder())
    assert index.cached_vector("d0002", "right") is None


def test_packed_scoring_parity_with_unequal_dimensions_zero_vectors_and_edits(monkeypatch):
    import memplex.storage.lite.vector_index as vi

    np = pytest.importorskip("numpy")
    monkeypatch.setattr(vi, "_MAX_MATRIX_BYTES", 8)
    rng = np.random.default_rng(54)
    source = rng.standard_normal((2053, 7)).tolist() + [[0.0] * 7, [2.0]]
    query = rng.standard_normal(7).tolist()
    docs = [(str(i), str(i)) for i in range(len(source))]

    class Encoder:
        def embed_query(self, _):
            return query

        def embed_documents(self, texts):
            return [source[int(t)] for t in texts]

    index = vi.VectorSearchIndex()
    index.set_embedder(Encoder())
    for amounts in (1, 5, 3000):
        expected = sorted([(k, vi._cosine(query, source[int(t)])) for k, t in docs if len(source[int(t)]) == 7],
                          key=lambda x: (-x[1], x[0]))[:amounts]
        found = index.search(docs, "q", top_k=amounts)
        assert [key for key, _ in found] == [key for key, _ in expected]
        assert [value for _, value in found] == pytest.approx([value for _, value in expected])
        docs[0] = ("0", "15")


@pytest.mark.parametrize("mode", ["bad-count", "error", "nan", "inf"])
def test_bad_dense_batch_cannot_bind_rows_to_unrelated_documents_and_is_retried(mode):
    class Flaky(_Basis):
        calls = 0

        def embed_documents(self, texts):
            self.calls += 1
            if self.calls == 1:
                if mode == "bad-count":
                    return [[0.0, 1.0]]  # Only the second document was encoded.
                if mode == "error":
                    raise RuntimeError("temporary inference failure")
                return [[1.0, 0.0], [0.0, float(mode)]]
            return [[1.0, 0.0], [0.0, 1.0]]

    index = VectorSearchIndex()
    index.set_embedder(Flaky())
    docs = [("a", "left"), ("b", "right")]
    assert index.search(docs, "right", 2) == []
    assert index.cached_vector("a", "left") is None
    assert index.search(docs, "right", 1) == [("b", 1.0)]


@pytest.mark.parametrize("issue", ["error", "doc-nan", "query-inf", "query-count"])
def test_sparse_encode_failures_do_not_drop_other_search_legs(issue):
    class Flaky:
        def embed_sparse_batch(self, texts):
            if issue == "error":
                raise RuntimeError("offline")
            if texts == ["query"]:
                if issue == "query-count":
                    return [{"x": 1.0}, {"y": 1.0}]
                return [{"x": float("inf") if issue == "query-inf" else 1.0}]
            return [{"x": float("nan") if issue == "doc-nan" else 1.0}, {"x": 1.0}]

    index = VectorSearchIndex()
    index.set_embedder(Flaky())
    assert index.sparse_search([("a", "left"), ("b", "right")], "query", 2) == []
