"""Embedding backend selection and fallback tests."""

import os
import sys
import types

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")

from typing import ClassVar

from memplex.retrieval import embedding
from memplex.retrieval.embedding import EmbeddingService


class _FakeSentenceTransformerEmbedder:
    seen_model_names: ClassVar[list[str]] = []
    def __init__(self, model_name: str, dimension: int) -> None:
        self.seen_model_names.append(model_name)
        self.dimension = dimension

    def encode(self, text: str) -> list[float]:
        return [1.0] + [0.0] * (self.dimension - 1)

    def encode_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self.encode(text) for text in texts]


class _BrokenSentenceTransformerEmbedder:
    def __init__(self, model_name: str, dimension: int) -> None:
        raise RuntimeError(f"{model_name} unavailable")


def _install_fake_onnx_runtime(monkeypatch):
    captured: dict[str, object] = {}

    class FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class FakeSession:
        def __init__(self, model_path: str, providers: list[str]) -> None:
            captured["model_path"] = model_path
            captured["providers"] = providers

        def get_inputs(self):
            return [FakeInput("input_ids"), FakeInput("attention_mask")]

        def run(self, output_names, inputs):
            import numpy as np

            captured["input_ids"] = inputs["input_ids"].tolist()
            return [np.array([[1.0, 2.0, 2.0]])]

    class FakeTokenizer:
        @classmethod
        def from_file(cls, path: str):
            captured["tokenizer_path"] = path
            return cls()

        def encode(self, text: str):
            captured["encoded_text"] = text
            return types.SimpleNamespace(ids=[101, 42, 102])

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = FakeSession
    fake_tokenizers = types.ModuleType("tokenizers")
    fake_tokenizers.Tokenizer = FakeTokenizer
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)
    return captured


def test_default_embedding_model_is_offline(monkeypatch):
    def fail_if_called(model_name: str, dimension: int):
        raise AssertionError(f"unexpected HuggingFace model load: {model_name}")

    monkeypatch.setattr(embedding, "_SentenceTransformerEmbedder", fail_if_called)

    service = EmbeddingService(model="default", dimension=8)
    vector = service.embed("offline memory works in mainland china")

    assert len(vector) == 8
    assert any(value != 0.0 for value in vector)


def test_offline_aliases_use_tfidf(monkeypatch):
    def fail_if_called(model_name: str, dimension: int):
        raise AssertionError(f"unexpected HuggingFace model load: {model_name}")

    monkeypatch.setattr(embedding, "_SentenceTransformerEmbedder", fail_if_called)

    for model in ["tfidf", "offline", "lite", "local"]:
        service = EmbeddingService(model=model, dimension=6)
        assert len(service.embed("local fallback")) == 6


def test_explicit_hf_models_opt_into_sentence_transformers(monkeypatch):
    _FakeSentenceTransformerEmbedder.seen_model_names = []
    monkeypatch.setattr(
        embedding,
        "_SentenceTransformerEmbedder",
        _FakeSentenceTransformerEmbedder,
    )

    minilm = EmbeddingService(model="minilm", dimension=4)
    custom = EmbeddingService(model="hf:BAAI/bge-m3", dimension=4)

    assert minilm.embed("semantic recall") == [1.0, 0.0, 0.0, 0.0]
    assert custom.embed("semantic recall") == [1.0, 0.0, 0.0, 0.0]
    assert _FakeSentenceTransformerEmbedder.seen_model_names == [
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-m3",
    ]


def test_hf_model_load_failure_fails_closed(monkeypatch):
    monkeypatch.setattr(
        embedding,
        "_SentenceTransformerEmbedder",
        _BrokenSentenceTransformerEmbedder,
    )

    import pytest

    # An explicitly requested semantic model must not silently degrade to
    # TF-IDF: that would relabel lexical-stack results as semantic ones.
    with pytest.raises(RuntimeError, match="Failed to load embedding model"):
        EmbeddingService(model="bge-m3", dimension=5)


def test_default_auto_enables_local_onnx_when_model_env_is_set(monkeypatch, tmp_path):
    def fail_if_called(model_name: str, dimension: int):
        raise AssertionError(f"unexpected HuggingFace model load: {model_name}")

    model_path = tmp_path / "model.onnx"
    tokenizer_path = tmp_path / "tokenizer.json"
    model_path.write_bytes(b"fake")
    tokenizer_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_MODEL", str(model_path))
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_TOKENIZER", str(tokenizer_path))
    monkeypatch.setattr(embedding, "_SentenceTransformerEmbedder", fail_if_called)
    captured = _install_fake_onnx_runtime(monkeypatch)

    service = EmbeddingService(model="default", dimension=4)
    vector = service.embed("semantic local recall")

    assert len(vector) == 4
    assert vector[-1] == 0.0
    assert any(value != 0.0 for value in vector)
    assert captured["model_path"] == str(model_path)
    assert captured["tokenizer_path"] == str(tokenizer_path)
    assert captured["encoded_text"] == "semantic local recall"


def test_default_local_onnx_load_failure_falls_back_to_tfidf(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_MODEL", str(tmp_path / "missing.onnx"))

    service = EmbeddingService(model="default", dimension=6)
    vector = service.embed("missing local onnx default fallback")

    assert len(vector) == 6
    assert any(value != 0.0 for value in vector)


def test_explicit_local_onnx_without_model_path_raises(monkeypatch):
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_MODEL", raising=False)

    try:
        EmbeddingService(model="local-onnx", dimension=6)
    except ValueError as exc:
        assert "no model path was provided" in str(exc)
    else:
        raise AssertionError("explicit local-onnx requires a model path")


def test_explicit_local_onnx_missing_model_raises(tmp_path):
    missing_model = tmp_path / "missing.onnx"
    service = EmbeddingService(
        model="tfidf",
        dimension=6,
    )
    assert len(service.embed("sanity local fallback")) == 6

    try:
        EmbeddingService(model=f"local-onnx:{missing_model}", dimension=6)
    except RuntimeError as exc:
        assert "Failed to load explicit local ONNX embedding model" in str(exc)
    else:
        raise AssertionError("explicit local-onnx misconfiguration must surface")


# ── TF-IDF query pollution (regression) ────────────────────────────────


def test_tfidf_encode_query_does_not_update_corpus_statistics():
    """Regression: query-time encoding must not mutate vocab/idf/doc_count,
    otherwise stored document vectors drift with query history."""
    embedder = embedding._SimpleTFIDFEmbedder(dimension=8)

    embedder.encode("apple banana")  # document path: stats updated
    vocab_after_fit = dict(embedder._vocab)
    idf_after_fit = dict(embedder._idf)
    doc_count_after_fit = embedder._doc_count
    doc_vector_before = embedder.encode_query("apple banana")

    embedder.encode_query("apple cherry")  # query path: unseen word included

    assert embedder._vocab == vocab_after_fit
    assert embedder._idf == idf_after_fit
    assert embedder._doc_count == doc_count_after_fit
    # Transform-only document vectors are stable across query history.
    assert embedder.encode_query("apple banana") == doc_vector_before


def test_tfidf_encode_query_returns_vector_for_unseen_words():
    embedder = embedding._SimpleTFIDFEmbedder(dimension=8)
    vector = embedder.encode_query("totally unseen words")
    assert len(vector) == 8
    assert embedder.encode_query("") == [0.0] * 8


def test_embedding_service_embed_query_uses_non_mutating_path():
    service = EmbeddingService(model="tfidf", dimension=8)
    service.embed("apple banana")  # fit on a document
    stats_before = (
        dict(service._embedder._vocab),
        dict(service._embedder._idf),
        service._embedder._doc_count,
    )
    vector = service.embed_query("apple cherry")
    assert len(vector) == 8
    stats_after = (
        dict(service._embedder._vocab),
        dict(service._embedder._idf),
        service._embedder._doc_count,
    )
    assert stats_before == stats_after


def test_embedding_service_embed_query_falls_back_to_encode(monkeypatch):
    class _NoQueryEmbedder:
        def __init__(self):
            self.encoded = []

        def encode(self, text):
            self.encoded.append(text)
            return [1.0]

    service = EmbeddingService(model="tfidf", dimension=1)
    stub = _NoQueryEmbedder()
    service._embedder = stub
    assert service.embed_query("q") == [1.0]
    assert stub.encoded == ["q"]


def test_concurrent_embeds_serialize_backend_calls():
    """Regression: model backends are not thread-safe under concurrent
    callers (MPS-backed models wedged the query-pipeline pool and the
    background worker with zero CPU). Every public entry must serialize
    at the service boundary, and concurrent stress must not deadlock."""
    import threading
    import time

    class _SlowBackend:
        def __init__(self) -> None:
            self.in_flight = 0
            self.max_in_flight = 0
            self._guard = threading.Lock()

        def _enter(self):
            with self._guard:
                self.in_flight += 1
                self.max_in_flight = max(self.max_in_flight, self.in_flight)

        def _exit(self):
            with self._guard:
                self.in_flight -= 1

        def encode(self, text):
            self._enter()
            time.sleep(0.01)
            self._exit()
            return [1.0]

        def encode_batch(self, texts, batch_size=32):
            return [self.encode(t) for t in texts]

    service = EmbeddingService(model="tfidf", dimension=1)
    backend = _SlowBackend()
    service._embedder = backend

    errors: list[Exception] = []

    def worker(i: int) -> None:
        try:
            service.embed(f"doc {i}")
            service.embed_query(f"query {i}")
            service.embed_batch([f"a{i}", f"b{i}"])
            service.embed_query_batch([f"q1-{i}", f"q2-{i}"])
        except Exception as exc:  # noqa: BLE001 - surfaced by assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive(), "concurrent embeds deadlocked"
    assert not errors
    assert backend.max_in_flight == 1, "backend calls must be serialized"


def test_local_onnx_true_batch_cls_pooling_query_prefix_and_dir_discovery(monkeypatch, tmp_path):
    """P0: _LocalONNXEmbedder supports true padded batch inference, CLS pooling
    for BGE models, query prefixes, directory discovery, and is_dense."""
    import numpy as np

    model_dir = tmp_path / "bge-small-onnx"
    model_dir.mkdir()
    (model_dir / "model_quantized.onnx").write_bytes(b"fake")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    run_shapes: list[tuple[int, int]] = []
    seen_texts: list[str] = []

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _BatchedSession:
        def __init__(self, model_path: str, providers: list[str]) -> None:
            self.model_path = model_path

        def get_inputs(self):
            return [_FakeInput("input_ids"), _FakeInput("attention_mask"), _FakeInput("token_type_ids")]

        def run(self, _output_names, inputs):
            ids = inputs["input_ids"]
            run_shapes.append(tuple(ids.shape))
            batch, seq = ids.shape
            # 3D token embeddings: token 0 (CLS) carries distinct values from token 1+
            out = np.zeros((batch, seq, 4), dtype=float)
            for b in range(batch):
                out[b, 0, :] = [1.0, float(b + 1), 0.0, 0.0]
                if seq > 1:
                    out[b, 1:, :] = [0.0, 0.0, 1.0, 0.0]
            return [out]

    class _VarLenTokenizer:
        @classmethod
        def from_file(cls, _path: str):
            return cls()

        def encode(self, text: str):
            seen_texts.append(text)
            tokens = [101] + [idx + 10 for idx, _ in enumerate(text.split())] + [102]
            return types.SimpleNamespace(ids=tokens)

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = _BatchedSession
    fake_tokenizers = types.ModuleType("tokenizers")
    fake_tokenizers.Tokenizer = _VarLenTokenizer
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_MODEL", raising=False)
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DIR", str(model_dir))
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_QUERY_PREFIX", "Represent: ")

    svc = EmbeddingService(model="default", dimension=4)
    assert svc.is_dense is True
    assert svc.backend_kind == "local_onnx"
    assert svc._embedder.pooling == "cls"  # auto-detected from bge directory name

    vecs = svc.embed_batch(["short", "a much longer sentence here"], batch_size=8)
    assert len(vecs) == 2
    assert run_shapes == [(2, 7)], "variable-length texts must run in one padded batch"
    # CLS pooling ignores token 1..N (dim 2 stays 0.0)
    assert vecs[0][2] == 0.0 and vecs[1][2] == 0.0

    qvecs = svc.embed_query_batch(["my query", "second query"])
    assert len(qvecs) == 2
    assert seen_texts[-2:] == ["Represent: my query", "Represent: second query"]


def test_local_onnx_batch_falls_back_for_static_batch1_exports(monkeypatch, tmp_path):
    """If an ONNX model rejects batch > 1, encode_batch falls back to per-item encode."""
    import numpy as np

    model_path = tmp_path / "static.onnx"
    model_path.write_bytes(b"fake")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _StaticBatch1Session:
        def __init__(self, model_path: str, providers: list[str]) -> None:
            self.model_path = model_path
            self.providers = providers

        def get_inputs(self):
            return [_FakeInput("input_ids")]

        def run(self, _output_names, inputs):
            ids = inputs["input_ids"]
            if ids.shape[0] != 1:
                raise RuntimeError("Got invalid dimensions for input: batch expected 1")
            return [np.array([[1.0, 0.0, 0.0, 0.0]])]

    class _Tok:
        @classmethod
        def from_file(cls, _path: str):
            return cls()

        def encode(self, _text: str):
            return types.SimpleNamespace(ids=[1, 2])

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = _StaticBatch1Session
    fake_tokenizers = types.ModuleType("tokenizers")
    fake_tokenizers.Tokenizer = _Tok
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)

    svc = EmbeddingService(model=f"local-onnx:{model_path}", dimension=4)
    out = svc.embed_batch(["one", "two", "three"])
    assert out == [[1.0, 0.0, 0.0, 0.0]] * 3
    assert EmbeddingService(model="default", dimension=4).is_dense is False


def test_local_onnx_uses_tokenizer_pad_id_and_keeps_documents_unprefixed(monkeypatch, tmp_path):
    """RoBERTa/XLM-R models use pad_id=1 (not 0), and asymmetric query_prefix
    must apply ONLY to queries — never to Lite VectorIndex document backfills."""
    import numpy as np

    from memplex.storage.lite.vector_index import VectorSearchIndex

    model_dir = tmp_path / "xlmr-e5"
    model_dir.mkdir()
    (model_dir / "model_quantized.onnx").write_bytes(b"fake")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    captured_ids: list[list[list[int]]] = []
    seen_texts: list[str] = []

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Session:
        def __init__(self, model_path: str, providers: list[str]) -> None:
            self.model_path = model_path

        def get_inputs(self):
            return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

        def run(self, _output_names, inputs):
            ids = inputs["input_ids"]
            captured_ids.append(ids.tolist())
            batch = ids.shape[0]
            return [np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (batch, 1))]

    class _XlmrTok:
        @classmethod
        def from_file(cls, _path: str):
            return cls()

        def token_to_id(self, tok: str):
            return 1 if tok == "<pad>" else None

        def encode(self, text: str):
            seen_texts.append(text)
            return types.SimpleNamespace(ids=[0] + [10 + i for i, _ in enumerate(text.split())] + [2])

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = _Session
    fake_tokenizers = types.ModuleType("tokenizers")
    fake_tokenizers.Tokenizer = _XlmrTok
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tokenizers)
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_MODEL", str(model_dir))
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_QUERY_PREFIX", "query: ")

    svc = EmbeddingService(model="default", dimension=4)
    assert svc._embedder._pad_token_id == 1

    # Batch padding uses tokenizer's <pad> ID (1), not 0.
    svc.embed_documents(["short", "a much longer document here"])
    assert captured_ids[-1][0][-4:] == [1, 1, 1, 1]
    assert seen_texts[-2:] == ["short", "a much longer document here"]

    # VectorSearchIndex embeds documents WITHOUT query_prefix and queries WITH query_prefix.
    seen_texts.clear()
    index = VectorSearchIndex()
    index.set_embedder(svc)
    index.search([("d1", "flat in Vienna"), ("d2", "matcha tea")], "where do I live", top_k=2)
    assert "query: where do I live" in seen_texts
    assert "flat in Vienna" in seen_texts
    assert "query: flat in Vienna" not in seen_texts
