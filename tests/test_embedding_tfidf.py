"""Direct tests for the TF-IDF embedder and EmbeddingService offline routing.

Complements tests/test_embedding.py (which covers backend selection). Here
we exercise _SimpleTFIDFEmbedder's encode/normalization contract directly
and the offline-model -> TF-IDF routing of EmbeddingService.
"""

import math
import os

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")

import pytest

from memplex.retrieval.embedding import (
    EmbeddingService,
    EmbeddingStrategy,
    _HashedLexicalEmbedder,
    _SimpleTFIDFEmbedder,
)

# ── _SimpleTFIDFEmbedder ─────────────────────────────────────────────


def test_tfidf_encode_returns_normalized_vector():
    e = _SimpleTFIDFEmbedder(dimension=16)
    vec = e.encode("hello world hello")
    assert len(vec) == 16
    norm = math.sqrt(sum(x * x for x in vec))
    assert norm == pytest.approx(1.0, abs=1e-6) or norm == 0.0


def test_tfidf_encode_empty_text_returns_zero_vector():
    e = _SimpleTFIDFEmbedder(dimension=8)
    assert e.encode("") == [0.0] * 8


def test_tfidf_encode_identical_text_produces_same_vector():
    e = _SimpleTFIDFEmbedder(dimension=16)
    assert e.encode("alpha beta") == e.encode("alpha beta")


def test_tfidf_encode_batch_consistent_with_sequential():
    texts = ["one two", "three four", "five"]
    batched = _SimpleTFIDFEmbedder(dimension=16).encode_batch(texts)
    expected = _SimpleTFIDFEmbedder(dimension=16)
    individual = [expected.encode(t) for t in texts]
    assert batched == individual


def test_tfidf_doc_count_advances_per_call():
    e = _SimpleTFIDFEmbedder(dimension=8)
    assert e._doc_count == 0
    e.encode("word")
    assert e._doc_count == 1
    e.encode("word again")
    assert e._doc_count == 2


def test_tfidf_dimension_is_respected():
    assert len(_SimpleTFIDFEmbedder(dimension=32).encode("anything")) == 32


# ── EmbeddingService offline routing ─────────────────────────────────


@pytest.mark.parametrize("model", ["default", "tfidf", "offline", "lite", "local"])
def test_offline_models_use_tfidf(model):
    """Offline-named models must resolve to local TF-IDF, never HF/network."""
    vec = EmbeddingService(model=model, dimension=16, storage=None).embed("offline test")
    assert len(vec) == 16


def test_embed_batch_consistency():
    svc = EmbeddingService(model="default", dimension=16, storage=None)
    batched = svc.embed_batch(["alpha", "beta gamma"])
    assert len(batched) == 2 and all(len(v) == 16 for v in batched)


def test_embedding_strategy_enum_members():
    """The strategy enum is part of the public surface; pin its real members."""
    assert EmbeddingStrategy.NAME_ONLY.value == "name"
    assert EmbeddingStrategy.SEMANTIC.value == "semantic"


def test_unknown_hf_model_fails_closed():
    """An explicitly requested hf: model that cannot load must raise.

    Silent TF-IDF fallback would let a benchmark labelled with a semantic
    model measure the lexical stack and publish it as semantic evidence.
    The fail-closed contract presumes the loader library is installed:
    without sentence_transformers the import itself raises a different
    exception (the CI test env installs no embedding extra), so skip.
    """
    import pytest

    pytest.importorskip("sentence_transformers")
    with pytest.raises(RuntimeError, match="Failed to load embedding model"):
        EmbeddingService(
            model="hf:definitely-not-a-real-model-xyz", dimension=8, storage=None
        )


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_tfidf_handles_punctuation_and_en_inflections():
    e = _HashedLexicalEmbedder(dimension=64)
    doc = e.encode("Deploying Kubernetes, configurations! (production-ready)")
    doc_other = e.encode("Baking sourdough bread with rye flour.")
    q_match = e.encode_query("deploy configuration kubernetes")
    q_miss = e.encode_query("unrelated sailboat regatta")

    assert _cosine(doc, q_match) > 0.35
    assert _cosine(doc, q_match) > _cosine(doc_other, q_match)
    assert _cosine(doc, q_miss) == 0.0


def test_tfidf_cjk_bigrams_retrieve_unsegmented_chinese():
    e = _HashedLexicalEmbedder(dimension=128)
    doc = e.encode("今天我们在北京海淀区讨论记忆架构与检索优化")
    doc_other = e.encode("明天去杭州西湖边喝龙井茶")
    q = e.encode_query("北京记忆架构检索")

    assert _cosine(doc, q) > 0.3
    assert _cosine(doc, q) > _cosine(doc_other, q)


def test_tfidf_signed_hashing_preserves_late_terms_over_500_word_vocab():
    e = _HashedLexicalEmbedder(dimension=64)
    filler = [f"uniquetoken{i:04d}filler" for i in range(520)]
    for i in range(0, len(filler), 20):
        e.encode(" ".join(filler[i : i + 20]))
    late_doc = e.encode("zebralateanchor calibration workflow")
    other_doc = e.encode("unrelated early gardening notes")
    q = e.encode_query("zebralateanchor calibration")

    assert len(e._vocab) > 500
    assert _cosine(late_doc, q) > 0.4
    assert _cosine(late_doc, q) > _cosine(other_doc, q)


def test_tfidf_encode_query_never_mutates_stats():
    e = _HashedLexicalEmbedder(dimension=32)
    e.encode("alpha beta gamma")
    snap = (dict(e._vocab), dict(e._idf), e._doc_count)
    vec = e.encode_query("totally unseen query terms zzz")
    assert (dict(e._vocab), dict(e._idf), e._doc_count) == snap
    assert vec == [0.0] * 32


def test_offline_model_routing_preserves_legacy_tfidf_and_enables_hashed_default():
    default_svc = EmbeddingService(model="default", dimension=16, storage=None)
    legacy_svc = EmbeddingService(model="tfidf", dimension=16, storage=None)
    assert type(default_svc._embedder) is _HashedLexicalEmbedder
    assert type(legacy_svc._embedder) is _SimpleTFIDFEmbedder


def test_hashed_embedder_stateless_cold_start_does_not_mutate_stats():
    """Unfitted (_doc_count == 0) transform-only queries must produce live hashed
    vectors without mutating corpus statistics."""
    e = _HashedLexicalEmbedder(dimension=64)
    v_doc = e.encode_query("Never share API keys or credentials with third parties.")
    v_other = e.encode_query("Weekly meeting notes about database refactoring.")
    v_query = e.encode_query("What are the rules about sharing API keys or credentials?")

    assert e._doc_count == 0
    assert e._vocab == {}
    assert any(x != 0.0 for x in v_doc)
    assert _cosine(v_doc, v_query) > 0.35
    assert _cosine(v_doc, v_query) > _cosine(v_other, v_query)


def test_hashed_embedder_filters_stopwords_with_safe_fallback():
    e = _HashedLexicalEmbedder(dimension=64)
    v_clean = e.encode_query("the about is for of to with")
    # Stopword-only input falls back cleanly to non-zero vector rather than crashing.
    assert any(x != 0.0 for x in v_clean)
    v_a = e.encode_query("about the database refactoring summary")
    v_b = e.encode_query("about the photography tripod accessories")
    # Shared stopwords "about"/"the" do not inflate cosine similarity.
    assert _cosine(v_a, v_b) < 0.25


def test_hashed_embedder_cold_to_warm_coordinate_invariance():
    """Vectors encoded while cold (_doc_count == 0) must stay aligned with
    warm (_doc_count > 0) vectors on the same feature space."""
    svc = EmbeddingService(model="default", dimension=64, storage=None)
    v_cold = svc.embed_query_batch(["python deployment pipeline"])[0]
    svc.embed("python deployment pipeline")
    v_warm = svc.embed_query("python deployment pipeline")
    assert _cosine(v_cold, v_warm) > 0.95


def test_embed_query_batch_supports_onnx_style_backend_without_encode_query_batch():
    """Backends exposing encode(str) + encode_batch(list[str]) must not crash."""

    class _OnnxShapedBackend:
        def encode(self, text: str) -> list[float]:
            assert isinstance(text, str)
            return [1.0, 0.0]

        def encode_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
            return [self.encode(t) for t in texts]

    svc = EmbeddingService(model="default", dimension=2, storage=None)
    svc._embedder = _OnnxShapedBackend()
    assert svc.embed_query_batch(["alpha", "beta"]) == [[1.0, 0.0], [1.0, 0.0]]


def test_graph_builder_and_consolidation_preserve_cold_hashed_embedder_stats(tmp_path):
    """GraphBuilder and consolidation must not partially fit _HashedLexicalEmbedder."""
    from memplex.consolidation import _cluster_embedded
    from memplex.models import FieldValue, Function
    from memplex.processing.graph_builder import GraphBuilder
    from memplex.storage.lite.store import LiteMemoryStore

    svc = EmbeddingService(model="default", dimension=64, storage=None)
    assert svc.supports_stateless_query is True
    store = LiteMemoryStore(path=tmp_path / "memory.json")
    gb = GraphBuilder(store, embedding_service=svc)
    fn = Function(
        id="fn-1",
        name="deploy service",
        domain="ops",
        trigger=[FieldValue(desc="deploy service")],
        action=[FieldValue(desc="roll out container")],
    )
    vec = gb._embed_func(fn)
    assert vec is not None and any(x != 0.0 for x in vec)
    assert svc._embedder._doc_count == 0

    rows = {
        "p1": {"id": "p1", "raw_text": "I drink green tea every morning"},
        "p2": {"id": "p2", "raw_text": "I drink green tea each morning"},
    }
    clusters, _ = _cluster_embedded(rows, svc, threshold=0.5)
    assert clusters
    assert svc._embedder._doc_count == 0
