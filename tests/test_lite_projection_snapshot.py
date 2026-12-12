"""Optional local ONNX restart cache. Authoritative rows always win."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from memplex.models import Function, SourceDocument
from memplex.storage.lite.store import LiteMemoryStore

pytestmark = pytest.mark.skipif(os.name != "posix", reason="private POSIX directory required")

_ENV = "MEMPLEX_LITE_VECTOR_CACHE_DIR"
_PRIVATE = "a deliberately private title 591728"


class _Encoder:
    dimension = 3
    backend_kind = "local_onnx"
    is_dense = True

    def __init__(self, space="a"):
        self.space = space
        self.calls = 0

    def local_projection_fingerprint(self):
        return self.space * 64

    def embed_query(self, _text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        self.calls += 1
        return [[1.0, 0.0, 0.0] if "private" in text else [0.0, 1.0, 0.0] for text in texts]


@pytest.fixture
def private_dir(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    directory = tmp_path / "vectors"
    directory.mkdir(mode=0o700)
    monkeypatch.setenv(_ENV, str(directory))
    return directory


def _add(store, ident, title):
    store.add(Function(id=ident, name=title, domain=""), SourceDocument(type="text", content=title))


def _store(path: Path, model: _Encoder, *, seed=False):
    store = LiteMemoryStore(path)
    store.set_embedder(model)
    if seed:
        _add(store, "record-alpha-1234567", _PRIVATE)
        _add(store, "record-beta-5432198", "unrelated entry")
    return store


def _ranking(store):
    hits = store.vector_search("unseen question", 2)
    return [(r.func_id, r.relevance_score) for r in hits]


def test_private_cache_reuses_only_an_exact_store_and_projection(tmp_path, private_dir):
    path = tmp_path / "memory"
    first = _Encoder()
    expected = _ranking(_store(path, first, seed=True))
    assert first.calls == 1 and expected[0][0] == "record-alpha-1234567"
    file, = private_dir.iterdir()
    assert file.stat().st_mode & 0o077 == 0
    assert not any(v in file.read_bytes() for v in (b"record-alpha", _PRIVATE.encode(), b"unseen question"))
    other = _Encoder()
    assert _ranking(_store(tmp_path / "other", other, seed=True)) == expected
    assert other.calls == 1
    reopened = _Encoder()
    assert _ranking(_store(path, reopened)) == expected
    assert reopened.calls == 0
    changed = _Encoder("b")
    assert _ranking(_store(path, changed)) == expected
    assert changed.calls == 1


def test_content_commit_and_delete_retire_snapshot_including_from_writer_without_encoder(tmp_path, private_dir):
    path = tmp_path / "memory"
    assert _ranking(_store(path, _Encoder(), seed=True))
    assert list(private_dir.iterdir())
    writer = LiteMemoryStore(path)
    writer.delete("record-alpha-1234567")
    assert not list(private_dir.iterdir())
    _add(writer, "record-alpha-1234567", "replacement title")
    encoder = _Encoder()
    assert not _ranking(_store(path, encoder))
    assert encoder.calls == 1


def test_same_ids_with_modified_text_cannot_reuse_a_stale_copy(tmp_path, private_dir):
    path = tmp_path / "memory"
    assert _ranking(_store(path, _Encoder(), seed=True))
    file, = private_dir.iterdir()
    old = file.read_bytes()
    writer = LiteMemoryStore(path)
    writer.delete("record-alpha-1234567")
    _add(writer, "record-alpha-1234567", "entirely different text")
    file.write_bytes(old)
    file.chmod(0o600)
    model = _Encoder()
    assert not _ranking(_store(path, model))
    assert model.calls == 1


@pytest.mark.parametrize("failure", ["truncated", "bitflip", "directory", "symlink", "permissions"])
def test_unusable_or_corrupt_projection_never_breaks_reads(tmp_path, private_dir, failure):
    path = tmp_path / "memory"
    expected = _ranking(_store(path, _Encoder(), seed=True))
    file, = private_dir.iterdir()
    outside = tmp_path / "untouched"
    outside.write_bytes(b"not a cache")
    if failure == "truncated":
        file.write_bytes(file.read_bytes()[:-1])
    elif failure == "bitflip":
        body = bytearray(file.read_bytes())
        body[-1] ^= 1
        file.write_bytes(body)
    elif failure == "permissions":
        file.chmod(0o644)
    else:
        file.unlink()
        if failure == "directory":
            file.mkdir()
        else:
            file.symlink_to(outside)
    model = _Encoder()
    assert _ranking(_store(path, model)) == expected
    assert model.calls == 1 and outside.read_bytes() == b"not a cache"
    if failure == "symlink":
        assert file.is_symlink()


@pytest.mark.parametrize("setting", ["disabled", "shared", "link", "other-backend", "bad-fingerprint"])
def test_only_explicit_private_local_onnx_can_create_files(tmp_path, private_dir, monkeypatch, setting):
    model = _Encoder()
    if setting == "disabled":
        monkeypatch.delenv(_ENV)
    elif setting == "shared":
        private_dir.chmod(0o755)
    elif setting == "link":
        link = tmp_path / "link"
        link.symlink_to(private_dir)
        monkeypatch.setenv(_ENV, str(link))
    elif setting == "other-backend":
        model.backend_kind = "hashed_lexical"
    else:
        model.space = "z"
    assert _ranking(_store(tmp_path / "memory", model, seed=True))
    assert not list(private_dir.iterdir())


def test_deferred_data_cannot_create_a_persistent_projection(tmp_path, private_dir):
    store = _store(tmp_path / "memory", _Encoder())
    with pytest.raises(RuntimeError), store.deferred_commit():
        _add(store, "uncommitted", _PRIVATE)
        _ranking(store)
        assert not list(private_dir.iterdir())
        raise RuntimeError("roll back")
    assert not list(private_dir.iterdir())


def test_reserved_name_without_our_header_is_never_removed_or_replaced(tmp_path, private_dir):
    path = tmp_path / "memory"
    assert _ranking(_store(path, _Encoder(), seed=True))
    file, = private_dir.iterdir()
    file.write_bytes(b"some other file")
    model = _Encoder()
    store = _store(path, model)
    assert _ranking(store) and model.calls == 1
    store.delete("record-alpha-1234567")
    assert file.read_bytes() == b"some other file"


def test_cache_discard_failure_cannot_roll_back_authoritative_deletion(tmp_path, private_dir, monkeypatch):
    path = tmp_path / "memory"
    store = _store(path, _Encoder(), seed=True)
    assert _ranking(store)
    file, = private_dir.iterdir()
    original = Path.unlink

    def unavailable(target, *args, **kwargs):
        if target == file:
            raise PermissionError
        return original(target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", unavailable)
        store.delete("record-alpha-1234567")
    encoder = _Encoder()
    assert file.exists() and not _ranking(_store(path, encoder))
    assert encoder.calls == 1


def test_no_degradation_if_atomic_publication_fails(tmp_path, private_dir, monkeypatch):
    path = tmp_path / "memory"
    store = _store(path, _Encoder(), seed=True)
    replace = os.replace

    def out_of_space(source, dest, **kwargs):
        if Path(dest).parent == private_dir:
            raise OSError("No space left")
        return replace(source, dest, **kwargs)

    monkeypatch.setattr(os, "replace", out_of_space)
    assert _ranking(store)
    assert not list(private_dir.iterdir())


def test_invalid_values_are_rejected_even_with_a_matching_file_checksum(tmp_path, private_dir):
    import hashlib
    import struct

    path = tmp_path / "memory"
    expected = _ranking(_store(path, _Encoder(), seed=True))
    file, = private_dir.iterdir()
    data = bytearray(file.read_bytes())
    data[-40:-32] = struct.pack("<d", float("nan"))
    data[-32:] = hashlib.sha256(data[:-32]).digest()
    file.write_bytes(data)
    model = _Encoder()
    assert _ranking(_store(path, model)) == expected
    assert model.calls == 1
