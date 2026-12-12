"""Optional, disposable local ONNX projections for short-lived Lite readers.

Only a caller-owned private directory enables this cache. There is one file
per store. It holds a fixed-size header, little-endian float64 vectors and a
checksum. No serialized Python objects, row IDs, source or query text.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import stat
import struct
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MAGIC = b"MPXVEC01"
_LIMIT = 512 * 1024 * 1024
_ENV = "MEMPLEX_LITE_VECTOR_CACHE_DIR"


def _private_dir(directory: Path) -> bool:
    mode = directory.lstat()
    return stat.S_ISDIR(mode.st_mode) and mode.st_uid == os.geteuid() and mode.st_mode & 0o077 == 0


def _private_file(info: os.stat_result) -> bool:
    return (
        stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
        and info.st_mode & 0o077 == 0 and info.st_nlink == 1
    )


def _cache_path(store: Path) -> Path | None:
    raw = os.environ.get(_ENV, "")
    if not raw or os.name != "posix":
        return None
    directory = Path(raw).expanduser()
    if not directory.is_absolute() or not _private_dir(directory):
        return None
    namespace = hashlib.sha256(os.fsencode(Path(store).resolve())).hexdigest()
    return directory / f"memplex-{namespace}.vbin"


def _owned_snapshot(path: Path) -> bool:
    if not _private_file(path.lstat()):
        return False
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        return _private_file(os.fstat(fd)) and os.read(fd, len(_MAGIC)) == _MAGIC
    finally:
        os.close(fd)


def discard_projection(store: Path) -> None:
    """Retire the last derived copy on a content commit, even for a lexical writer."""
    try:
        path = _cache_path(store)
        if path and _owned_snapshot(path):
            path.unlink()
    except FileNotFoundError:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Unable to discard optional Lite vector cache (%s)", type(exc).__name__)


@dataclass(frozen=True)
class VectorSnapshot:
    path: Path
    projection: bytes
    dimension: int

    @classmethod
    def for_store(cls, store: Path, embedder: Any) -> VectorSnapshot | None:
        try:
            path = _cache_path(store)
            if path is None or getattr(embedder, "backend_kind", None) != "local_onnx":
                return None
            digest = embedder.local_projection_fingerprint()
            size = embedder.dimension
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                return None
            if type(size) is not int or not 0 < size <= 65536:
                return None
            return cls(path, bytes.fromhex(digest), size)
        except Exception as exc:  # noqa: BLE001 - optional cache discovery cannot prevent service startup
            logger.warning("Lite vector cache unavailable (%s)", type(exc).__name__)
            return None

    def _header(self, documents: list[tuple[str, str]]) -> bytes:
        # Include ordered IDs and text from the current, already selected
        # candidate list. Neither content nor membership comes from the cache.
        digest = hashlib.sha256(self.projection + self.dimension.to_bytes(4, "little"))
        for doc_id, text in documents:
            for value in (doc_id, text):
                raw = value.encode("utf-8")
                digest.update(len(raw).to_bytes(8, "little"))
                digest.update(raw)
        return _MAGIC + digest.digest()

    def load(self, documents: list[tuple[str, str]]) -> bytes | None:
        """Return bounded matrix bytes only if all active inputs still match."""
        size = len(documents) * self.dimension * 8
        try:
            if not 0 < size <= _LIMIT or not _private_dir(self.path.parent) or not _private_file(self.path.lstat()):
                return None
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                meta = os.fstat(stream.fileno())
                header = self._header(documents)
                if not _private_file(meta) or meta.st_size != len(header) + size + 32:
                    return None
                if stream.read(len(header)) != header:
                    return None
                raw = stream.read(size)
                digest = hashlib.sha256(header)
                digest.update(raw)
                if len(raw) != size or stream.read(32) != digest.digest():
                    return None
            return raw
        except (FileNotFoundError, IsADirectoryError):
            return None
        except Exception as exc:  # noqa: BLE001 - an unusable snapshot is a cache miss
            logger.debug("Skipping Lite vector cache (%s)", type(exc).__name__)
            return None

    def save(self, documents: list[tuple[str, str]], vectors: Iterable[Any]) -> None:
        """Publish complete projections atomically. Never touch the authoritative store."""
        temporary: Path | None = None
        try:
            if not 0 < len(documents) * self.dimension * 8 <= _LIMIT or not _private_dir(self.path.parent):
                return
            try:
                if not _owned_snapshot(self.path):
                    return
            except FileNotFoundError:
                pass
            header = self._header(documents)
            digest = hashlib.sha256(header)
            layout = struct.Struct(f"<{self.dimension}d")
            with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=".memplex-vec-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(header)
                for _, vector in zip(documents, vectors, strict=True):
                    if len(vector) != self.dimension or not all(map(math.isfinite, vector)):
                        return
                    raw = layout.pack(*vector)
                    digest.update(raw)
                    stream.write(raw)
                stream.write(digest.digest())
            os.replace(temporary, self.path)
            temporary = None
        except Exception as exc:  # noqa: BLE001 - disk exhaustion must not break recall
            logger.debug("Cannot publish Lite vector cache (%s)", type(exc).__name__)
        finally:
            if temporary:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not remove temporary Lite vector cache")
