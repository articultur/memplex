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


def test_onnx_thread_budget_is_explicit_and_reported(monkeypatch, tmp_path):
    from memplex.retrieval import onnx_bootstrap as bootstrap

    def budget():
        return bootstrap.inspect_embedding_runtime(cache_dir=tmp_path)["local_onnx_threads"]

    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_THREADS", raising=False)
    monkeypatch.setattr(bootstrap.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(bootstrap.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(os, "cpu_count", lambda: 18)
    assert budget() == 8
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert budget() == 0
    monkeypatch.setattr(os, "cpu_count", lambda: 18)
    monkeypatch.setattr(bootstrap.platform, "machine", lambda: "x86_64")
    assert budget() == 0
    monkeypatch.setattr(bootstrap.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(bootstrap.platform, "system", lambda: "Linux")
    assert budget() == 0
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_THREADS", "3")
    assert budget() == 3
    monkeypatch.setattr(bootstrap.platform, "system", lambda: "Darwin")
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_THREADS", "0")
    assert budget() == 0
    for value in ("oops", "-1", "99999999"):
        monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_THREADS", value)
        assert budget() == 8


def test_onnx_cpu_budget_bounds_pool_and_disables_spinning(monkeypatch, tmp_path):
    _install_fake_onnx_runtime(monkeypatch)
    ort = sys.modules["onnxruntime"]
    original = ort.InferenceSession
    seen = []

    class Options:
        def add_session_config_entry(self, key, value):
            self.entry = (key, value)

    def open_session(*args, **kwargs):
        seen.append(kwargs.pop("sess_options", None))
        return original(*args, **kwargs)

    monkeypatch.setattr(ort, "SessionOptions", Options, raising=False)
    monkeypatch.setattr(ort, "InferenceSession", open_session)
    (tmp_path / "tokenizer.json").touch()
    path = tmp_path / "model.onnx"
    path.touch()
    for count in ("2", "0"):
        monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_THREADS", count)
        embedding._LocalONNXEmbedder(str(path), dimension=3)
    assert seen[0].intra_op_num_threads == 2
    assert seen[0].entry == ("session.intra_op.allow_spinning", "0")
    assert seen[1] is None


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


def test_fastembed_backend_asymmetric_query_vs_passage_and_fail_closed(monkeypatch):
    import pytest

    calls: list[tuple[str, list[str]]] = []

    class _FakeTextEmbedding:
        def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
            self.model_name = model_name
            self.cache_dir = cache_dir

        def passage_embed(self, texts, batch_size: int = 32):
            calls.append(("passage", list(texts)))
            return [[3.0, 4.0, 0.0] for _ in texts]

        def query_embed(self, texts, batch_size: int = 32):
            calls.append(("query", list(texts)))
            return [[0.0, 3.0, 4.0] for _ in texts]

        def embed(self, texts, batch_size: int = 32):
            calls.append(("embed", list(texts)))
            return [[1.0, 0.0, 0.0] for _ in texts]

    fake_fe = types.ModuleType("fastembed")
    fake_fe.TextEmbedding = _FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fake_fe)

    svc = EmbeddingService(model="fastembed:e5-small", dimension=4)
    assert svc.backend_kind == "fastembed"
    assert svc.is_dense is True
    assert svc._embedder.model_name == "intfloat/multilingual-e5-small"

    doc_vec = svc.embed_document("lived in Vienna")
    q_vec = svc.embed_query("where do I live")
    assert len(doc_vec) == 4 and doc_vec[-1] == 0.0
    assert abs(doc_vec[0] - 0.6) < 1e-6 and abs(q_vec[2] - 0.8) < 1e-6
    assert calls[0][0] == "passage"
    assert calls[1][0] == "query"

    # Missing fastembed fails closed (never silently degrades to lexical).
    monkeypatch.setitem(sys.modules, "fastembed", None)
    with pytest.raises(RuntimeError, match="fastembed is required"):
        EmbeddingService(model="fastembed", dimension=4)


def test_default_auto_discovers_cached_onnx_dir_and_honors_disable(monkeypatch, tmp_path):
    cache_dir = tmp_path / "onnx_cache"
    cache_dir.mkdir()
    (cache_dir / "model_int8.onnx").write_bytes(b"fake")
    (cache_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_MODEL", raising=False)
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_DIR", raising=False)
    monkeypatch.setattr(EmbeddingService, "_DEFAULT_LOCAL_ONNX_CACHE_DIR", cache_dir)
    _install_fake_onnx_runtime(monkeypatch)

    svc = EmbeddingService(model="default", dimension=4)
    assert svc.backend_kind == "local_onnx"
    assert svc.is_dense is True

    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DISABLE", "1")
    disabled = EmbeddingService(model="default", dimension=4)
    assert disabled.backend_kind == "hashed_lexical"
    assert disabled.is_dense is False


def test_onnx_bootstrap_atomic_download_manifest_inheritance_and_idempotency(
    monkeypatch, tmp_path
):
    """Gap 1: bootstrap_local_onnx_model downloads atomically with SHA-256 manifest,
    falls back from model_quantized.onnx (404) to model.onnx, stays idempotent on
    re-run, and _LocalONNXEmbedder automatically inherits manifest pooling & query_prefix."""
    import json

    import pytest

    from memplex.retrieval.onnx_bootstrap import (
        bootstrap_local_onnx_model,
        inspect_embedding_runtime,
    )

    fetched_urls: list[str] = []

    def fake_fetcher(url: str, dest, _timeout: float) -> int:
        fetched_urls.append(url)
        if url.endswith("model_quantized.onnx"):
            return 404
        if url.endswith("tokenizer.json"):
            dest.write_text('{"version":"1.0"}', encoding="utf-8")
            return 200
        if url.endswith("model.onnx"):
            dest.write_bytes(b"fake-onnx-weights-bytes")
            return 200
        return 404

    cache_dir = tmp_path / "onnx_boot"
    res1 = bootstrap_local_onnx_model(
        preset="bge-small-en",
        cache_dir=cache_dir,
        endpoint="https://hf-mirror.example",
        fetcher=fake_fetcher,
    )
    assert res1["status"] == "downloaded"
    assert res1["preset"] == "bge-small-en"
    assert res1["repo_id"] == "BAAI/bge-small-en-v1.5"
    assert (cache_dir / "model.onnx").is_file()
    assert (cache_dir / "tokenizer.json").is_file()
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["pooling"] == "cls"
    assert manifest["query_prefix"].startswith("Represent this sentence")
    assert manifest["max_length"] == 512
    assert len(manifest["sha256"]["model.onnx"]) == 64
    assert any(u.endswith("onnx/model_quantized.onnx") for u in fetched_urls)
    assert any(u.endswith("onnx/model.onnx") for u in fetched_urls)

    # Second call with same preset is idempotent (zero network fetches).
    count_before = len(fetched_urls)
    res2 = bootstrap_local_onnx_model(
        preset="bge-small-en",
        cache_dir=cache_dir,
        endpoint="https://hf-mirror.example",
        fetcher=fake_fetcher,
    )
    assert res2["status"] == "already_cached"
    assert len(fetched_urls) == count_before

    # Non-HTTPS non-loopback endpoint fails closed.
    with pytest.raises(ValueError, match="HTTPS"):
        bootstrap_local_onnx_model(
            preset="bge-small-en",
            cache_dir=cache_dir,
            endpoint="http://insecure.example",
            force=True,
            fetcher=fake_fetcher,
        )

    # _LocalONNXEmbedder automatically inherits manifest pooling/query_prefix/max_length!
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_POOLING", raising=False)
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_QUERY_PREFIX", raising=False)
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_MAX_LENGTH", raising=False)
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_MODEL", raising=False)
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DIR", str(cache_dir))
    captured = _install_fake_onnx_runtime(monkeypatch)

    svc = EmbeddingService(model="default", dimension=4)
    assert svc.backend_kind == "local_onnx"
    assert svc._embedder.pooling == "cls"
    assert svc._embedder.max_length == 512
    assert svc._embedder.query_prefix.startswith("Represent this sentence")
    svc.embed_query("how do I deploy?")
    assert str(captured["encoded_text"]).startswith("Represent this sentence")

    status = inspect_embedding_runtime(cache_dir=cache_dir)
    assert status["local_onnx_cached"] is True
    assert status["cached_onnx_manifest"]["repo_id"] == "BAAI/bge-small-en-v1.5"


def test_default_auto_bootstrap_and_cached_fastembed_auto_discovery(monkeypatch, tmp_path):
    """Gap 1: model='default' activates dense retrieval via opt-in auto-bootstrap
    OR pre-cached fastembed, and degrades fail-soft when offline."""
    from memplex.retrieval import onnx_bootstrap

    # 1. Opt-in MEMPLEX_EMBEDDING_AUTO_BOOTSTRAP=1 downloads into cache dir and activates ONNX.
    cache_dir = tmp_path / "auto_boot"
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_MODEL", raising=False)
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_DISABLE", raising=False)
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DIR", str(cache_dir))
    monkeypatch.setenv("MEMPLEX_EMBEDDING_AUTO_BOOTSTRAP", "1")
    _install_fake_onnx_runtime(monkeypatch)

    def _stub_boot(*, preset: str, cache_dir: str | None = None, **_kwargs):
        root = tmp_path / "auto_boot"
        root.mkdir(parents=True, exist_ok=True)
        model_p = root / "model_quantized.onnx"
        model_p.write_bytes(b"fake")
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
        return {"status": "downloaded", "model_path": str(model_p)}

    monkeypatch.setattr(onnx_bootstrap, "bootstrap_local_onnx_model", _stub_boot)
    svc = EmbeddingService(model="default", dimension=4)
    assert svc.backend_kind == "local_onnx"
    assert svc.is_dense is True

    # 2. Pre-cached fastembed is auto-discovered by model='default' without network calls.
    fe_cache = tmp_path / "fe_cache"
    (fe_cache / "bge").mkdir(parents=True)
    (fe_cache / "bge" / "model.onnx").write_bytes(b"cached")
    monkeypatch.delenv("MEMPLEX_EMBEDDING_AUTO_BOOTSTRAP", raising=False)
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DIR", str(tmp_path / "empty_onnx"))
    monkeypatch.setattr(EmbeddingService, "_DEFAULT_LOCAL_ONNX_CACHE_DIR", tmp_path / "empty_onnx")
    monkeypatch.setenv("MEMPLEX_FASTEMBED_CACHE_DIR", str(fe_cache))

    class _FakeTextEmbedding:
        def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
            self.model_name = model_name
            self.cache_dir = cache_dir

        def embed(self, texts, batch_size: int = 32):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    fake_fe = types.ModuleType("fastembed")
    fake_fe.TextEmbedding = _FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fake_fe)

    fe_svc = EmbeddingService(model="default", dimension=4)
    assert fe_svc.backend_kind == "fastembed"
    assert fe_svc.is_dense is True


def test_cli_embedding_status_and_setup_plus_end_to_end_dense_paraphrase_recall(
    monkeypatch, tmp_path, capsys
):
    """Gap 1 end-to-end: CLI `embedding status` / `embedding setup` work cleanly,
    and dense embeddings recover zero-lexical-overlap paraphrase queries at rank 1."""
    import json

    from memplex.adapters.cli import main as cli_main
    from memplex.config import MemplexConfig
    from memplex.retrieval import onnx_bootstrap
    from memplex.service import MemplexService

    cache_dir = tmp_path / "cli_onnx"
    rc = cli_main(["--output", "json", "embedding", "status", "--cache-dir", str(cache_dir)])
    assert rc == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["local_onnx_cached"] is False
    assert "bge-small-en" in status_payload["available_presets"]

    def _stub_bootstrap(**kwargs):
        return {
            "status": "downloaded",
            "backend": "local_onnx",
            "preset": kwargs["preset"],
            "cache_dir": str(cache_dir),
            "runtime_ready": True,
        }

    monkeypatch.setattr(onnx_bootstrap, "bootstrap_dense_embedding", _stub_bootstrap)
    rc2 = cli_main(
        [
            "--output",
            "json",
            "embedding",
            "setup",
            "--preset",
            "e5-small",
            "--cache-dir",
            str(cache_dir),
        ]
    )
    assert rc2 == 0
    setup_payload = json.loads(capsys.readouterr().out)
    assert setup_payload["status"] == "downloaded"
    assert setup_payload["preset"] == "e5-small"

    # End-to-end dense semantic paraphrase recall: zero lexical overlap between
    # stored memory ("feline companions") and query ("pet cats") succeeds at rank 1!
    class _SemanticConceptEmbedder:
        is_dense = True

        def __init__(self, model_name: str, dimension: int) -> None:
            self.model_name = model_name
            self.dimension = dimension

        def _vec(self, text: str) -> list[float]:
            low = text.lower()
            if any(w in low for w in ("feline", "cat", "cats", "whiskers", "pet")):
                return [1.0, 0.0, 0.0, 0.0]
            if any(w in low for w in ("database", "postgres", "sql", "schema")):
                return [0.0, 1.0, 0.0, 0.0]
            return [0.0, 0.0, 1.0, 0.0]

        def encode(self, text: str) -> list[float]:
            return self._vec(text)

        def encode_query(self, text: str) -> list[float]:
            return self._vec(text)

        def encode_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
            return [self._vec(t) for t in texts]

        def encode_query_batch(self, texts: list[str]) -> list[list[float]]:
            return [self._vec(t) for t in texts]

    monkeypatch.setattr(embedding, "_SentenceTransformerEmbedder", _SemanticConceptEmbedder)
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "dense_e2e")
    cfg.embedding.model = "bge-small"
    cfg.embedding.dimension = 4
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    try:
        assert svc._embedding_service.is_dense is True
        svc.write_text("Our household keeps two affectionate feline companions named Mochi and Yuzu.")
        svc.write_text("The PostgreSQL schema runs nightly vacuum maintenance on every table.")
        res = svc.query("What pet cats do we own?", top_k=2, explain=False)
        assert res.results
        assert "feline" in res.results[0].summary.lower() or "mochi" in res.results[0].summary.lower()
    finally:
        svc.stop()


def test_onnx_bootstrap_preset_switch_cleans_stale_weights_and_verifies_sha256(tmp_path, monkeypatch):
    """Switching presets removes stale ONNX siblings, honors manifest model_file,
    re-downloads on SHA-256 corruption, rejects injected repo_ids, and honors
    MEMPLEX_LOCAL_ONNX_DIR / MEMPLEX_AUTO_DENSE_DISABLE / fastembed fallback."""
    import json
    from pathlib import Path

    import pytest

    from memplex.retrieval.onnx_bootstrap import (
        bootstrap_local_onnx_model,
        discover_onnx_model_file,
        inspect_embedding_runtime,
        resolve_onnx_preset,
    )

    for bad_repo in ("foo/bar?token=1#frag", "//evil.com/repo", "/etc/passwd", "a/b/c", "a/../b"):
        with pytest.raises(ValueError):
            resolve_onnx_preset(bad_repo)

    cache_dir = tmp_path / "onnx_switch"
    bootstrap_local_onnx_model(
        preset="bge-small-en",
        cache_dir=cache_dir,
        fetcher=lambda _u, dst, _t: (dst.write_bytes(b"old-quantized-weights"), 200)[1],
    )
    assert (cache_dir / "model_quantized.onnx").is_file()

    # Switch to a preset where only onnx/model.onnx exists (404 on quantized):
    # stale model_quantized.onnx must be cleaned up and discover must pick model.onnx.
    def _model_only_fetch(url: str, dst: Path, _timeout: float) -> int:
        if "model_quantized.onnx" in url:
            return 404
        dst.write_bytes(b"new-minilm-weights")
        return 200

    res2 = bootstrap_local_onnx_model(
        preset="minilm", cache_dir=cache_dir, force=True, fetcher=_model_only_fetch
    )
    assert Path(res2["model_path"]).name == "model.onnx"
    assert not (cache_dir / "model_quantized.onnx").exists()
    assert discover_onnx_model_file(cache_dir) == cache_dir / "model.onnx"
    assert EmbeddingService._discover_onnx_model_in_dir(str(cache_dir)) == str(
        cache_dir / "model.onnx"
    )

    # Corrupting cached weights breaks SHA-256 -> force=False must re-download instead of skipping.
    (cache_dir / "model.onnx").write_bytes(b"corrupted-partial-bytes")
    repaired = bootstrap_local_onnx_model(
        preset="minilm", cache_dir=cache_dir, force=False, fetcher=_model_only_fetch
    )
    assert repaired["status"] == "downloaded"
    assert (cache_dir / "model.onnx").read_bytes() == b"new-minilm-weights"

    # MEMPLEX_LOCAL_ONNX_DIR is respected by inspect_embedding_runtime when cache_dir=None.
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DIR", str(cache_dir))
    diag = inspect_embedding_runtime()
    assert diag["local_onnx_cached"] is True
    assert Path(diag["cached_onnx_model"]).name == "model.onnx"
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_DIR")

    # Boolean max_length in manifest must NOT become max_length=1.
    manifest_path = cache_dir / "manifest.json"
    bad_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_manifest["max_length"] = True
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    captured: dict[str, object] = {}

    class _CaptureONNX:
        is_dense = True

        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        def encode(self, _text: str) -> list[float]:
            return [1.0, 0.0]

    monkeypatch.setattr(embedding, "_LocalONNXEmbedder", _CaptureONNX)
    svc_cap = EmbeddingService(model=f"local-onnx:{cache_dir}", dimension=2)
    assert svc_cap.is_dense is True
    assert captured["max_length"] == 256

    # MEMPLEX_AUTO_DENSE_DISABLE=1 suppresses default cached ONNX auto-discovery.
    monkeypatch.setattr(EmbeddingService, "_DEFAULT_LOCAL_ONNX_CACHE_DIR", cache_dir)
    monkeypatch.setenv("MEMPLEX_AUTO_DENSE_DISABLE", "1")
    resolved, _explicit = EmbeddingService._resolve_local_onnx_model_path("default", "default")
    assert resolved == ""
    monkeypatch.delenv("MEMPLEX_AUTO_DENSE_DISABLE")

    # When implicit cached ONNX fails to load, model='default' must fall through to cached fastembed.
    def _broken_onnx(**_kwargs):
        raise ImportError("onnxruntime missing")

    class _FakeFastEmbed:
        is_dense = True

        def __init__(self, model_name: str, dimension: int, cache_dir: str | None = None) -> None:
            self.model_name = model_name
            self.dimension = dimension

        def encode(self, _text: str) -> list[float]:
            return [0.5, 0.5]

    fe_cache = tmp_path / "fe_cache"
    fe_cache.mkdir()
    (fe_cache / "model.onnx").write_bytes(b"fe")
    monkeypatch.setenv("MEMPLEX_FASTEMBED_CACHE_DIR", str(fe_cache))
    monkeypatch.setattr(embedding, "_LocalONNXEmbedder", _broken_onnx)
    monkeypatch.setattr(embedding, "_FastEmbedEmbedder", _FakeFastEmbed)
    fallback_svc = EmbeddingService(model="default", dimension=2)
    assert isinstance(fallback_svc._embedder, _FakeFastEmbed)
    assert fallback_svc.is_dense is True
