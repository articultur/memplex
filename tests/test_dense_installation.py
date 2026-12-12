"""Exercise model switching against representative offline mirrors."""

from pathlib import Path

import pytest

from memplex.retrieval.onnx_bootstrap import bootstrap_local_onnx_model, inspect_embedding_runtime


def test_failed_model_switch_preserves_the_complete_working_pair(tmp_path):
    def fetch(url, dest, timeout):
        if url.endswith("tokenizer.json"):
            dest.write_bytes(b"alternate" if "MiniLM" in url else b"original")
        elif "MiniLM" in url:
            return 404
        else:
            dest.write_bytes(b"weights")
        return 200

    bootstrap_local_onnx_model(cache_dir=tmp_path, fetcher=fetch)
    prior = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(RuntimeError, match="ONNX artifact"):
        bootstrap_local_onnx_model(preset="minilm", cache_dir=tmp_path, fetcher=fetch)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == prior


def test_chinese_preset_downloads_matching_tokenizer_and_onnx_export(tmp_path):
    def fetch(url, dest, timeout):
        if "Xenova/bge-small-zh-v1.5/resolve/" not in url:
            return 404
        dest.write_bytes(b"tokenizer" if url.endswith("tokenizer.json") else b"weights")
        return 200

    result = bootstrap_local_onnx_model(preset="bge-small-zh", cache_dir=tmp_path, fetcher=fetch)
    assert result["manifest"]["dimension"] == 512
    assert Path(result["tokenizer_path"]).read_bytes() == b"tokenizer"
    assert Path(result["model_path"]).read_bytes() == b"weights"


def test_corrupted_weights_are_not_reported_as_ready(tmp_path, monkeypatch):
    def fetch(url, dest, timeout):
        dest.write_bytes(b"download")
        return 200

    monkeypatch.setattr("memplex.retrieval.onnx_bootstrap._has_module", lambda name: name != "fastembed")
    result = bootstrap_local_onnx_model(cache_dir=tmp_path, fetcher=fetch)
    assert inspect_embedding_runtime(cache_dir=tmp_path)["local_onnx_ready"]
    Path(result["model_path"]).write_bytes(b"broken")
    status = inspect_embedding_runtime(cache_dir=tmp_path)
    assert not status["local_onnx_ready"]
    assert not status["dense_ready_for_default"]
    assert "--force" in status["recommended_action"]


def test_explicit_load_checks_cached_digests_before_runtime_initialization(tmp_path):
    from memplex.retrieval.embedding import EmbeddingService

    def fetch(url, dest, timeout):
        dest.write_bytes(b"initial contents")
        return 200

    result = bootstrap_local_onnx_model(cache_dir=tmp_path, fetcher=fetch)
    Path(result["tokenizer_path"]).write_bytes(b"wrong tokenizer")
    with pytest.raises(RuntimeError, match="integrity"):
        EmbeddingService(model=f"local-onnx:{tmp_path}")


def test_activation_error_restores_the_last_complete_cache(tmp_path, monkeypatch):
    import os

    def fetch(url, dest, _timeout):
        dest.write_bytes(b"switch" if "MiniLM" in url else b"original")
        return 200

    bootstrap_local_onnx_model(cache_dir=tmp_path, fetcher=fetch)
    baseline = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    replace = os.replace

    def interrupt(src, dst):
        if Path(dst) == tmp_path / "manifest.json":
            raise OSError("interrupted activation")
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted activation"):
        bootstrap_local_onnx_model(cache_dir=tmp_path, preset="minilm", fetcher=fetch)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == baseline


def test_status_tracks_default_disable_and_native_dimension_without_loading_runtime(tmp_path, monkeypatch):
    def fetch(_url, dest, _timeout):
        dest.write_bytes(b"abcdef")
        return 200

    monkeypatch.setattr("memplex.retrieval.onnx_bootstrap._has_module", lambda name: name != "fastembed")
    for key in ("MEMPLEX_LOCAL_ONNX_MODEL", "MEMPLEX_LOCAL_ONNX_DIR", "MEMPLEX_LOCAL_ONNX_DISABLE",
                "MEMPLEX_AUTO_DENSE_DISABLE"):
        monkeypatch.delenv(key, raising=False)
    bootstrap_local_onnx_model(cache_dir=tmp_path, preset="bge-small-zh", fetcher=fetch)
    info = inspect_embedding_runtime(cache_dir=tmp_path)
    assert info["native_dimension"] == 512
    assert info["dimension_mismatch"] and info["cached_bytes"] == 12
    assert "512" in info["recommended_action"]
    monkeypatch.setenv("MEMPLEX_AUTO_DENSE_DISABLE", "1")
    disabled = inspect_embedding_runtime(cache_dir=tmp_path, dimension=512)
    assert disabled["local_onnx_ready"] and not disabled["dense_ready_for_default"]
    assert not disabled["dimension_mismatch"]
    assert "disabled" in disabled["recommended_action"].lower()


def test_status_resolves_explicit_embedding_model_path(tmp_path, monkeypatch):
    monkeypatch.setattr("memplex.retrieval.onnx_bootstrap._has_module", lambda name: True)
    model = tmp_path / "custom.onnx"
    model.write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_bytes(b"tok")
    status = inspect_embedding_runtime(config_model=f"local-onnx:{model}")
    assert status["cached_onnx_model"] == str(model)
    assert status["local_onnx_ready"]


def test_e5_marks_passages_in_manifest_and_unprefixed_model_remains_plain(tmp_path):
    def fetch(url, dest, timeout):
        dest.write_bytes(b"model" if url.endswith(".onnx") else b"tokenizer")
        return 200

    e5 = bootstrap_local_onnx_model(preset="e5-small", cache_dir=tmp_path, fetcher=fetch)
    assert e5["manifest"]["document_prefix"] == "passage: "
    bge = bootstrap_local_onnx_model(preset="bge-small-en", cache_dir=tmp_path, fetcher=fetch)
    assert bge["manifest"]["document_prefix"] == ""


def test_old_e5_manifest_and_operator_override_use_correct_prefix(tmp_path, monkeypatch):
    import json

    from memplex.retrieval import embedding

    model = tmp_path / "model.onnx"
    model.write_bytes(b"test")
    (tmp_path / "tokenizer.json").write_text("{}")
    metadata = {"preset": "e5-small", "repo_id": "intfloat/multilingual-e5-small", "query_prefix": "query: "}
    (tmp_path / "manifest.json").write_text(json.dumps(metadata))
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_DOCUMENT_PREFIX", raising=False)
    monkeypatch.setattr(embedding, "_LocalONNXEmbedder", lambda **kw: kw)
    builder = object.__new__(embedding.EmbeddingService)
    assert builder._build_local_onnx_embedder(str(model), 384)["document_prefix"] == "passage: "
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DOCUMENT_PREFIX", "")
    assert builder._build_local_onnx_embedder(str(model), 384)["document_prefix"] == ""


def test_e5_single_query_batch_and_static_batch_fallback_never_double_prefix():
    from types import SimpleNamespace

    from memplex.retrieval.embedding import _LocalONNXEmbedder

    model = object.__new__(_LocalONNXEmbedder)
    model.document_prefix, model.query_prefix = "passage: ", "query: "
    seen = []

    def unsupported_batch(_texts):
        raise ValueError("static batch size 1")

    model._session = SimpleNamespace(run=lambda _names, _inputs: [[0.0]])
    model._encode_batch_inputs = unsupported_batch
    model._encode_inputs = lambda text: seen.append(text) or {}
    model._normalize_output = lambda data, _mask: data
    model.encode("doc")
    model.encode_query("ask")
    model.encode_batch(["one", "two", "three"], batch_size=2)
    model.encode_query_batch(["四", "五"])
    assert seen == [
        "passage: doc", "query: ask", "passage: one", "passage: two",
        "passage: three", "query: 四", "query: 五",
    ]


def test_unknown_dominated_queries_abstain_per_item_even_with_an_instruction_prefix():
    from types import SimpleNamespace

    from memplex.retrieval.embedding import _LocalONNXEmbedder

    model = object.__new__(_LocalONNXEmbedder)
    model.dimension = 2
    model.max_length = 32
    model.query_prefix = "A long, known instruction: "
    model.document_prefix = ""
    tokens = {
        "unsupported": ["[CLS]", "[UNK]", "[UNK]", "?", "[SEP]"],
        "mixed": ["[CLS]", "major", "release", "[UNK]", "[SEP]"],
    }
    model._tokenizer = SimpleNamespace(encode=lambda text: SimpleNamespace(tokens=tokens[text]))
    model._encode_prepared = lambda _text: [1.0, 0.0]
    model._encode_prefixed_batch = lambda items, prefix, size: [[1.0, 0.0] for _ in items]
    assert model.encode_query("unsupported") == [0.0, 0.0]
    assert model.encode_query("mixed") == [1.0, 0.0]
    assert model.encode_query_batch(["mixed", "unsupported", "mixed"]) == [
        [1.0, 0.0], [0.0, 0.0], [1.0, 0.0],
    ]
    assert model.encode_batch(["unsupported"]) == [[1.0, 0.0]]


def test_multilingual_preset_uses_pinned_quantized_pair(tmp_path):
    urls = []

    def fetch(url, dest, timeout):
        urls.append(url)
        dest.write_bytes(b"stub")
        return 200

    result = bootstrap_local_onnx_model(preset="bge-m3", cache_dir=tmp_path, fetcher=fetch)
    manifest = result["manifest"]
    assert (manifest["dimension"], manifest["pooling"], manifest["query_prefix"]) == (1024, "cls", "")
    revision = manifest["revision"]
    assert len(revision) == 40
    assert len(urls) == 2
    assert all(f"Xenova/bge-m3/resolve/{revision}/" in url for url in urls)
    assert manifest["remote_file"] == "onnx/model_quantized.onnx"


def test_managed_probe_verifies_the_effective_tokenizer(tmp_path, monkeypatch):
    from memplex.retrieval.embedding import EmbeddingService

    def fetch(_url, dest, _timeout):
        dest.write_bytes(b"installer contents")
        return 200

    bootstrap_local_onnx_model(cache_dir=tmp_path, fetcher=fetch)
    override = tmp_path / "renamed-copy.json"
    override.write_bytes(b"other vocabulary")
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_TOKENIZER", str(override))
    monkeypatch.setenv("MEMPLEX_LOCAL_ONNX_DIR", str(tmp_path))
    assert inspect_embedding_runtime()["cache_integrity"] == "failed"
    with pytest.raises(RuntimeError, match="integrity"):
        EmbeddingService(model="local-onnx")
    override.write_bytes(b"installer contents")
    assert inspect_embedding_runtime()["cache_integrity"] == "verified"


def test_embedding_probe_does_not_bootstrap_or_fetch_a_missing_model(tmp_path, monkeypatch, capsys):
    import json

    from memplex.adapters.cli import main

    monkeypatch.setenv("MEMPLEX_EMBEDDING_AUTO_BOOTSTRAP", "1")
    monkeypatch.setattr("memplex.retrieval.onnx_bootstrap.bootstrap_dense_embedding", lambda **_: pytest.fail("network"))
    code = main(["--output", "json", "embedding", "status", "--cache-dir", str(tmp_path), "--probe"])
    assert code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["probe"]["status"] == "unavailable"
    assert not list(tmp_path.iterdir())


def test_probe_uses_both_encoders_and_matches_experiment_identity(tmp_path, monkeypatch, capsys):
    import json
    from types import SimpleNamespace

    from benchmarks.protocol import embedding_identity
    from memplex.adapters.cli import main
    from memplex.retrieval import embedding

    model = tmp_path / "model.onnx"
    model.write_bytes(b"weights")
    (tmp_path / "tokenizer.json").write_bytes(b"tokenizer")
    calls = []

    def local(model, dimension):
        assert model.startswith("local-onnx:")
        encoder = SimpleNamespace(
            model_path=str(tmp_path / "model.onnx"), _tokenizer=SimpleNamespace(to_str=lambda: "{}"),
            max_length=512, query_prefix="", document_prefix="passage: ", pooling="mean",
        )
        service = SimpleNamespace(
            _embedder=encoder, backend_kind="local_onnx", dimension=dimension, model=model,
            embed_document=lambda s: [1.0] * dimension, embed_query=lambda s: [0.5] * dimension,
        )
        calls.append(service)
        return service

    monkeypatch.setattr(embedding, "EmbeddingService", local)
    monkeypatch.setattr("memplex.retrieval.onnx_bootstrap._has_module", lambda name: True)
    args = ["--output", "json", "embedding", "status", "--cache-dir", str(tmp_path), "--probe"]
    assert main(args) == 0
    probe = json.loads(capsys.readouterr().out)["probe"]
    assert probe["status"] == "pass" and probe["backend"] == "local_onnx"
    identity = embedding_identity(calls[0])
    assert identity["space_sha256"] == probe["space_sha256"]
    calls[0]._embedder.document_prefix = ""
    assert identity["space_sha256"] != embedding_identity(calls[0])["space_sha256"]
    model.write_bytes(b"other")
    assert main([*args, "--previous-space-sha256", probe["space_sha256"]]) == 0
    changed = json.loads(capsys.readouterr().out)["probe"]
    assert changed["persistent_vectors"] == "rebuild_required"


def test_probe_does_not_accept_nonfinite_or_zero_document_vectors(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from memplex.retrieval import embedding, onnx_bootstrap

    service = SimpleNamespace(
        backend_kind="local_onnx", dimension=3, embed_query=lambda _: [0.5, 0.1, 0.0],
    )
    model = tmp_path / "model.onnx"
    model.write_bytes(b"weights")
    monkeypatch.setattr(embedding, "EmbeddingService", lambda **_: service)
    for bad in ([0, 0, 0], [1, float("nan"), 0], [1, float("inf"), 0], [1, 0]):
        service.embed_document = lambda _, vector=bad: vector
        assert onnx_bootstrap.probe_local_onnx(model, 3)["status"] == "failed"
