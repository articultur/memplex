"""Zero-PyTorch dense embedding bootstrap & runtime discovery (Gap 1).

Provides curated ONNX embedding model presets, atomic HuggingFace/mirror fetch
into ``~/.cache/memplex/onnx`` (writing ``manifest.json`` with pooling, query
prefix, max_length, dimension, and SHA-256 digests), optional ``fastembed``
cache warmup, and non-mutating runtime diagnostics.

All network calls stay strictly opt-in (CLI ``memplex embedding setup`` or
``MEMPLEX_EMBEDDING_AUTO_BOOTSTRAP=1``); default offline paths remain zero-I/O
when no cached dense model is present.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final
from urllib.parse import urlsplit

DEFAULT_ONNX_CACHE_DIR: Final[Path] = Path("~/.cache/memplex/onnx")
DEFAULT_ONNX_PRESET: Final[str] = "bge-small-en"
DEFAULT_HF_ENDPOINT: Final[str] = "https://huggingface.co"
_MANIFEST_FILENAME: Final[str] = "manifest.json"
_MAX_DOWNLOAD_BYTES: Final[int] = 1_500_000_000  # 1.5 GiB safety ceiling
_ONNX_CANDIDATE_NAMES: Final[tuple[str, ...]] = (
    "model_quantized.onnx",
    "model_int8.onnx",
    "model.onnx",
)
_HF_REPO_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
)


@dataclass(frozen=True, slots=True)
class ONNXModelPreset:
    """Curated zero-PyTorch ONNX dense embedding model descriptor."""

    name: str
    repo_id: str
    onnx_candidates: tuple[str, ...]
    tokenizer_file: str
    dimension: int
    pooling: str
    query_prefix: str
    max_length: int
    description: str
    onnx_repository: str = ""
    revision: str = "main"
    document_prefix: str = ""


ONNX_MODEL_PRESETS: Final[dict[str, ONNXModelPreset]] = {
    "bge-small-en": ONNXModelPreset(
        name="bge-small-en",
        repo_id="BAAI/bge-small-en-v1.5",
        onnx_candidates=("onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"),
        tokenizer_file="tokenizer.json",
        dimension=384,
        pooling="cls",
        query_prefix="Represent this sentence for searching relevant passages: ",
        max_length=512,
        description="Compact 384-d English BGE dense encoder (CLS pooling, quantized ONNX).",
    ),
    "bge-small-zh": ONNXModelPreset(
        name="bge-small-zh",
        repo_id="BAAI/bge-small-zh-v1.5",
        # BAAI publishes the training weights. Use a pinned matching ONNX
        # conversion for this backend only, preserving FastEmbed's model id.
        onnx_repository="Xenova/bge-small-zh-v1.5",
        revision="75c43b069aac4d136ba6bc1122f995fedcfd2781",
        onnx_candidates=("onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"),
        tokenizer_file="tokenizer.json",
        dimension=512,
        pooling="cls",
        query_prefix="为这个句子生成表示以用于检索相关文章：",
        max_length=512,
        description="Compact 512-d Chinese BGE dense encoder (CLS pooling, quantized ONNX).",
    ),
    "bge-m3": ONNXModelPreset(
        name="bge-m3",
        repo_id="BAAI/bge-m3",
        onnx_repository="Xenova/bge-m3",
        revision="4de13258303883538bd53b696b452bf8099f0858",
        onnx_candidates=("onnx/model_quantized.onnx",),
        tokenizer_file="tokenizer.json",
        dimension=1024,
        pooling="cls",
        query_prefix="",
        max_length=512,
        description="Multilingual 1024-d BGE-M3 (dense only, quantized ONNX, 512 tokens).",
    ),
    "minilm": ONNXModelPreset(
        name="minilm",
        repo_id="sentence-transformers/all-MiniLM-L6-v2",
        onnx_candidates=("onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"),
        tokenizer_file="tokenizer.json",
        dimension=384,
        pooling="mean",
        query_prefix="",
        max_length=256,
        description="Ultra-fast 384-d MiniLM dense encoder (mean pooling, quantized ONNX).",
    ),
    "e5-small": ONNXModelPreset(
        name="e5-small",
        repo_id="intfloat/multilingual-e5-small",
        onnx_candidates=("onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"),
        tokenizer_file="tokenizer.json",
        dimension=384,
        pooling="mean",
        query_prefix="query: ",
        document_prefix="passage: ",
        max_length=512,
        description="Multilingual 384-d E5 dense encoder (EN/ZH/EU, mean pooling).",
    ),
}

_PRESET_ALIASES: Final[dict[str, str]] = {
    "bge-small": "bge-small-en",
    "bge-small-en-v1.5": "bge-small-en",
    "bge-small-zh-v1.5": "bge-small-zh",
    "all-minilm-l6-v2": "minilm",
    "multilingual-e5-small": "e5-small",
}


def resolve_onnx_preset(name: str) -> ONNXModelPreset:
    """Resolve a preset alias or ``org/repo`` HuggingFace repo into an :class:`ONNXModelPreset`."""
    cleaned = (name or DEFAULT_ONNX_PRESET).strip()
    key = _PRESET_ALIASES.get(cleaned.lower(), cleaned.lower())
    if key in ONNX_MODEL_PRESETS:
        return ONNX_MODEL_PRESETS[key]
    if _HF_REPO_ID_RE.match(cleaned) and ".." not in cleaned:
        pooling = "cls" if "bge" in cleaned.lower() else "mean"
        prefix = "query: " if "e5" in cleaned.lower() else ""
        return ONNXModelPreset(
            name=cleaned,
            repo_id=cleaned,
            onnx_candidates=("onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx"),
            tokenizer_file="tokenizer.json",
            dimension=384,
            pooling=pooling,
            query_prefix=prefix,
            document_prefix="passage: " if prefix else "",
            max_length=512,
            description=f"Custom HuggingFace ONNX repository ({cleaned}).",
        )
    supported = ", ".join(sorted(ONNX_MODEL_PRESETS))
    raise ValueError(f"Unknown ONNX preset {name!r}; expected one of: {supported} or 'org/repo'")


def _validate_endpoint_url(endpoint: str) -> str:
    cleaned = endpoint.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    hostname = parsed.hostname or ""
    is_loopback = hostname in {"localhost", "127.0.0.1", "::1"}
    if not hostname or parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Invalid HuggingFace endpoint URL: {endpoint!r}")
    if parsed.scheme == "https" or (parsed.scheme == "http" and is_loopback):
        return cleaned
    raise ValueError("Embedding bootstrap endpoint must use HTTPS (or loopback HTTP for tests)")


def resolve_hf_endpoint(endpoint: str | None = None) -> str:
    """Resolve and validate the HuggingFace/mirror base URL."""
    raw = (
        (endpoint or "").strip()
        or os.getenv("MEMPLEX_HF_ENDPOINT", "").strip()
        or os.getenv("HF_ENDPOINT", "").strip()
        or DEFAULT_HF_ENDPOINT
    )
    return _validate_endpoint_url(raw)


def _resolve_onnx_cache_dir(cache_dir: str | Path | None = None) -> Path:
    if cache_dir:
        return Path(cache_dir).expanduser()
    env_dir = os.getenv("MEMPLEX_LOCAL_ONNX_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_ONNX_CACHE_DIR.expanduser()


def _is_safe_onnx_filename(name: Any) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and name.endswith(".onnx")
        and "/" not in name
        and "\\" not in name
        and ".." not in name
        and Path(name).name == name
    )


def discover_onnx_model_file(directory: str | Path) -> Path | None:
    """Return the active cached ONNX file in *directory*, honoring ``manifest.json`` first."""
    root = Path(directory).expanduser()
    if not root.is_dir():
        return None
    manifest = read_onnx_manifest(root)
    if manifest is not None:
        recorded = manifest.get("model_file")
        if _is_safe_onnx_filename(recorded):
            recorded_path = root / str(recorded)
            if recorded_path.is_file():
                return recorded_path
    for filename in _ONNX_CANDIDATE_NAMES:
        candidate = root / filename
        if candidate.is_file():
            return candidate
    return None


def read_onnx_manifest(directory: str | Path) -> dict[str, Any] | None:
    """Read ``manifest.json`` from an ONNX cache directory; returns None if missing/invalid."""
    path = Path(directory).expanduser() / _MANIFEST_FILENAME
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _has_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _fastembed_cache_has_models(cache_dir: str | None = None) -> bool:
    raw = cache_dir or os.getenv("MEMPLEX_FASTEMBED_CACHE_DIR", "").strip()
    candidates: list[Path] = []
    if raw:
        candidates.append(Path(raw).expanduser())
    else:
        candidates.append(Path(tempfile.gettempdir()) / "fastembed_cache")
        candidates.append(Path("~/.cache/fastembed").expanduser())
    for root in candidates:
        if not root.is_dir():
            continue
        try:
            for item in root.rglob("*.onnx"):
                if item.is_file():
                    return True
        except OSError:
            continue
    return False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _default_http_fetch(url: str, destination: Path, timeout: float) -> int:
    """Stream *url* into *destination* with size ceiling; returns HTTP status or raises."""
    import requests

    resp = requests.get(url, stream=True, timeout=timeout, allow_redirects=True)
    try:
        final_url = str(getattr(resp, "url", "") or "")
        if final_url:
            _validate_endpoint_url(final_url)
        status = int(resp.status_code)
        if status == 404:
            return 404
        resp.raise_for_status()
        total = 0
        with destination.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=262_144):
                if not chunk:
                    continue
                total += len(chunk)
                if total > _MAX_DOWNLOAD_BYTES:
                    raise ValueError(f"Download exceeded {_MAX_DOWNLOAD_BYTES} bytes limit")
                fh.write(chunk)
        return status
    finally:
        resp.close()


def _atomic_download(
    url: str,
    target: Path,
    *,
    timeout: float,
    fetcher: Callable[[str, Path, float], int],
) -> tuple[bool, int]:
    """Download *url* atomically to *target*. Returns ``(downloaded, http_status)``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        status = int(fetcher(url, tmp_path, timeout))
        if status == 404:
            tmp_path.unlink(missing_ok=True)
            return False, 404
        if status < 200 or status >= 300:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed downloading {url}: HTTP {status}")
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Empty response downloading {url}")
        os.replace(tmp_path, target)
        return True, status
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _cached_manifest_intact(
    manifest: dict[str, Any],
    model_path: Path,
    tok_path: Path,
) -> bool:
    recorded_model = manifest.get("model_file")
    if recorded_model is not None and recorded_model != model_path.name:
        return False
    digests = manifest.get("sha256")
    if not isinstance(digests, dict):
        # Legacy user-supplied ONNX directories can predate the installer.
        return "schema_version" not in manifest and "sha256" not in manifest
    try:
        return (
            digests.get(model_path.name) == _sha256_file(model_path)
            and digests.get("tokenizer.json") == _sha256_file(tok_path)
        )
    except OSError:
        return False


def check_onnx_cache(model: Path, manifest: dict[str, Any] | None, tokenizer: Path | None = None) -> bool:
    """Check locally recorded hashes. They do not authenticate a publisher."""
    if manifest is None:
        return not (model.parent / _MANIFEST_FILENAME).exists()
    return _cached_manifest_intact(manifest, model, tokenizer or model.parent / "tokenizer.json")


def _cleanup_stale_onnx_siblings(target_dir: Path, active_model_name: str) -> None:
    for filename in _ONNX_CANDIDATE_NAMES:
        if filename == active_model_name:
            continue
        sibling = target_dir / filename
        if sibling.is_file():
            sibling.unlink(missing_ok=True)


def _stage_onnx(
    spec: ONNXModelPreset,
    base_url: str,
    target_dir: Path,
    timeout: float,
    fetch_fn: Callable[[str, Path, float], int],
) -> dict[str, Any]:
    repo_id = spec.onnx_repository or spec.repo_id
    existing_tok = target_dir / "tokenizer.json"
    tok_url = f"{base_url}/{repo_id}/resolve/{spec.revision}/{spec.tokenizer_file}"
    tok_ok, tok_status = _atomic_download(tok_url, existing_tok, timeout=timeout, fetcher=fetch_fn)
    if not tok_ok:
        raise RuntimeError(f"Tokenizer download failed ({tok_status}): {tok_url}")

    selected_model_path: Path | None = None
    selected_remote_file = ""
    for candidate in spec.onnx_candidates:
        local_name = Path(candidate).name
        dest = target_dir / local_name
        model_url = f"{base_url}/{repo_id}/resolve/{spec.revision}/{candidate}"
        ok, _status = _atomic_download(model_url, dest, timeout=timeout, fetcher=fetch_fn)
        if ok:
            selected_model_path = dest
            selected_remote_file = candidate
            break
    if selected_model_path is None:
        raise RuntimeError(
            f"Could not download any ONNX artifact for {repo_id} from {base_url} "
            f"(tried: {', '.join(spec.onnx_candidates)})"
        )

    return {
        "schema_version": 1,
        "preset": spec.name,
        "repo_id": repo_id,
        "revision": spec.revision,
        "remote_file": selected_remote_file,
        "model_file": selected_model_path.name,
        "tokenizer_file": "tokenizer.json",
        "dimension": spec.dimension,
        "pooling": spec.pooling,
        "query_prefix": spec.query_prefix,
        "document_prefix": spec.document_prefix,
        "max_length": spec.max_length,
        "sha256": {
            selected_model_path.name: _sha256_file(selected_model_path),
            "tokenizer.json": _sha256_file(existing_tok),
        },
        "endpoint": base_url,
        "bootstrapped_at": datetime.now(UTC).isoformat(),
    }


_ACTIVATION_LOCK = threading.Lock()


def _activate_cache(stage: Path, target: Path, model_file: str) -> None:
    """Publish manifest last and roll back previous files on activation errors."""
    names = ("tokenizer.json", model_file, _MANIFEST_FILENAME)
    published: list[str] = []
    with _ACTIVATION_LOCK:
        # Advisory locking also serializes separate setup CLI processes
        # on POSIX. Closing the directory fd releases the lock on all exits.
        fd = None
        try:
            if os.name == "posix":
                import fcntl

                fd = os.open(target, os.O_RDONLY)
                fcntl.flock(fd, fcntl.LOCK_EX)
            for name in names:
                dest = target / name
                if dest.is_file():
                    backup = stage / (name + ".prior")
                    try:
                        os.link(dest, backup)
                    except OSError:
                        shutil.copy2(dest, backup)
                os.replace(stage / name, dest)
                published.append(name)
            _cleanup_stale_onnx_siblings(target, model_file)
        except BaseException:
            for name in reversed(published):
                prior = stage / (name + ".prior")
                if prior.exists():
                    os.replace(prior, target / name)
                else:
                    (target / name).unlink(missing_ok=True)
            raise
        finally:
            if fd is not None:
                os.close(fd)


def bootstrap_local_onnx_model(
    *,
    preset: str = DEFAULT_ONNX_PRESET,
    cache_dir: str | Path | None = None,
    endpoint: str | None = None,
    force: bool = False,
    timeout: float = 120.0,
    fetcher: Callable[[str, Path, float], int] | None = None,
) -> dict[str, Any]:
    """Download a curated quantized ONNX dense model + tokenizer + manifest into *cache_dir*."""
    spec = resolve_onnx_preset(preset)
    repo_id = spec.onnx_repository or spec.repo_id
    base_url = resolve_hf_endpoint(endpoint)
    target_dir = _resolve_onnx_cache_dir(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    existing_model = discover_onnx_model_file(target_dir)
    existing_tok = target_dir / "tokenizer.json"
    existing_manifest = read_onnx_manifest(target_dir)
    if (
        not force
        and existing_model is not None
        and existing_tok.is_file()
        and existing_manifest is not None
        and existing_manifest.get("repo_id") == repo_id
        and existing_manifest.get("revision", "main") == spec.revision
        and _cached_manifest_intact(existing_manifest, existing_model, existing_tok)
    ):
        return {
            "status": "already_cached",
            "backend": "local_onnx",
            "preset": spec.name,
            "repo_id": repo_id,
            "cache_dir": str(target_dir),
            "model_path": str(existing_model),
            "tokenizer_path": str(existing_tok),
            "manifest": existing_manifest,
            "runtime_ready": _has_module("onnxruntime") and _has_module("tokenizers"),
        }

    # Stage the complete pair on the same filesystem. In particular, never
    # overwrite a working tokenizer before we know the new weights exist.
    with tempfile.TemporaryDirectory(dir=target_dir, prefix=".onnx-") as tmp:
        stage = Path(tmp)
        manifest = _stage_onnx(spec, base_url, stage, timeout, fetcher or _default_http_fetch)
        selected_model_path = target_dir / manifest["model_file"]
        (stage / _MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _activate_cache(stage, target_dir, selected_model_path.name)

    return {
        "status": "downloaded",
        "backend": "local_onnx",
        "preset": spec.name,
        "repo_id": repo_id,
        "cache_dir": str(target_dir),
        "model_path": str(selected_model_path),
        "tokenizer_path": str(existing_tok),
        "manifest": manifest,
        "runtime_ready": _has_module("onnxruntime") and _has_module("tokenizers"),
    }


def bootstrap_fastembed_model(
    *,
    preset: str = DEFAULT_ONNX_PRESET,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Warm a zero-PyTorch ``fastembed`` model cache and verify embedding output."""
    spec = resolve_onnx_preset(preset)
    try:
        from fastembed import TextEmbedding  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "fastembed is not installed. Run 'pip install fastembed' or use "
            "--backend local-onnx with 'pip install memplex[local-onnx]'."
        ) from exc
    kwargs: dict[str, Any] = {"model_name": spec.repo_id}
    resolved_cache = (
        str(Path(cache_dir).expanduser())
        if cache_dir
        else os.getenv("MEMPLEX_FASTEMBED_CACHE_DIR", "").strip() or None
    )
    if resolved_cache:
        kwargs["cache_dir"] = resolved_cache
    model = TextEmbedding(**kwargs)
    probe = list(model.embed(["memplex dense embedding warmup"]))
    dim = len(list(probe[0])) if probe else spec.dimension
    return {
        "status": "ready",
        "backend": "fastembed",
        "preset": spec.name,
        "repo_id": spec.repo_id,
        "cache_dir": resolved_cache or "",
        "dimension": dim,
        "runtime_ready": True,
    }


def bootstrap_dense_embedding(
    *,
    backend: str = "auto",
    preset: str = DEFAULT_ONNX_PRESET,
    cache_dir: str | Path | None = None,
    endpoint: str | None = None,
    force: bool = False,
    timeout: float = 120.0,
    fetcher: Callable[[str, Path, float], int] | None = None,
) -> dict[str, Any]:
    """Bootstrap a local dense semantic embedding backend (``local-onnx`` or ``fastembed``)."""
    mode = (backend or "auto").strip().lower()
    if mode not in {"auto", "local-onnx", "onnx", "fastembed"}:
        raise ValueError(f"Unsupported embedding bootstrap backend: {backend!r}")
    has_onnx = _has_module("onnxruntime") and _has_module("tokenizers")
    has_fastembed = _has_module("fastembed")

    if mode == "fastembed" or (mode == "auto" and has_fastembed and not has_onnx and fetcher is None):
        return bootstrap_fastembed_model(preset=preset, cache_dir=cache_dir)

    result = bootstrap_local_onnx_model(
        preset=preset,
        cache_dir=cache_dir,
        endpoint=endpoint,
        force=force,
        timeout=timeout,
        fetcher=fetcher,
    )
    if not result["runtime_ready"]:
        result["install_hint"] = 'pip install "memplex[local-onnx]"'
    return result


def _diagnostic_locations(config_model: str, cache_dir: str | Path | None) -> tuple[Path, Path | None, Path]:
    """Resolve explicit model selectors without importing or initializing a runtime."""
    selector = config_model.strip()
    model_env = os.getenv("MEMPLEX_LOCAL_ONNX_MODEL", "").strip()
    if selector.lower().startswith(("local-onnx:", "onnx:")):
        model_env = selector.split(":", 1)[1].strip()
    if model_env and not cache_dir:
        path = Path(model_env).expanduser()
        root = path if path.is_dir() else path.parent
        model = discover_onnx_model_file(path) if path.is_dir() else (path if path.is_file() else None)
    else:
        root = _resolve_onnx_cache_dir(cache_dir)
        model = discover_onnx_model_file(root)
    override = os.getenv("MEMPLEX_LOCAL_ONNX_TOKENIZER", "").strip()
    tokenizer = Path(override).expanduser() if override else root / "tokenizer.json"
    return root, model, tokenizer


def _cached_bytes(paths: tuple[Path | None, ...]) -> int:
    try:
        return sum(p.stat().st_size for p in paths if p and p.is_file())
    except OSError:
        return 0


def local_onnx_threads() -> int:
    """Return 0 to keep ORT defaults. Bound the pool on large Apple Silicon CPUs."""
    override = os.getenv("MEMPLEX_LOCAL_ONNX_THREADS", "").strip()
    if re.fullmatch(r"[0-9]{1,2}", override) and int(override) <= 64:
        return int(override)
    if (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and (os.cpu_count() or 0) >= 12
    ):
        return 8
    return 0


def inspect_embedding_runtime(
    *,
    config_model: str = "default",
    dimension: int = 384,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Non-mutating, zero-network diagnostic snapshot of dense embedding readiness."""
    target_dir, onnx_file, tok_file = _diagnostic_locations(config_model, cache_dir)
    manifest = read_onnx_manifest(target_dir)

    has_ort = _has_module("onnxruntime")
    has_tok = _has_module("tokenizers")
    has_fastembed = _has_module("fastembed")
    has_st = _has_module("sentence_transformers")
    local_onnx_cached = onnx_file is not None and tok_file.is_file()
    intact = onnx_file is not None and check_onnx_cache(onnx_file, manifest, tok_file)
    local_onnx_ready = local_onnx_cached and intact and has_ort and has_tok
    fastembed_cached = has_fastembed and _fastembed_cache_has_models()
    auto_disabled = any(
        os.getenv(key, "").strip().lower() in {"1", "true", "yes"}
        for key in ("MEMPLEX_LOCAL_ONNX_DISABLE", "MEMPLEX_AUTO_DENSE_DISABLE")
    )
    explicit = bool(os.getenv("MEMPLEX_LOCAL_ONNX_DIR", "").strip() or os.getenv("MEMPLEX_LOCAL_ONNX_MODEL", "").strip())
    dense_ready_for_default = (local_onnx_ready and explicit) or (
        not auto_disabled and (local_onnx_ready or fastembed_cached)
    )
    native = (manifest or {}).get("dimension")
    mismatch = type(native) is int and native > 0 and native != dimension

    if local_onnx_cached and not intact:
        hint = "ONNX cache integrity check failed. Reinstall with memplex embedding setup --force"
    elif auto_disabled and not explicit and config_model == "default":
        hint = "Automatic dense discovery is disabled. Use an explicit model path or remove the disable flag."
    elif local_onnx_ready and mismatch:
        hint = (
            f"Model dimension {native}, configured output {dimension}. "
            f"Use MEMPLEX_EMBEDDING_DIMENSION={native} for native vectors. "
            "Rebuild stored embeddings when changing model or dimension."
        )
    elif local_onnx_ready:
        hint = "Local ONNX dense cache and runtime are ready."
    elif local_onnx_cached and not (has_ort and has_tok):
        hint = 'ONNX model is cached; install runtime via: pip install "memplex[local-onnx]"'
    elif fastembed_cached:
        hint = "Local fastembed cache and runtime are ready."
    elif has_ort and has_tok:
        hint = "ONNX runtime installed; download dense weights via: memplex embedding setup"
    elif has_fastembed:
        hint = "fastembed installed; warm dense model via: memplex embedding setup --backend fastembed"
    else:
        hint = (
            'No local dense runtime installed (falling back to hashed lexical). '
            'Run: pip install "memplex[local-onnx]" && memplex embedding setup'
        )

    return {
        "configured_model": config_model,
        "configured_dimension": dimension,
        "native_dimension": native,
        "dimension_mismatch": mismatch,
        "local_onnx_threads": local_onnx_threads(),
        "cached_bytes": _cached_bytes((onnx_file, tok_file)),
        "auto_discovery_disabled": auto_disabled,
        "cache_integrity": "missing" if not local_onnx_cached else (
            "failed" if not intact else ("verified" if manifest and manifest.get("sha256") else "unmanaged")
        ),
        "cache_dir": str(target_dir),
        "cached_onnx_model": str(onnx_file) if onnx_file else None,
        "cached_onnx_tokenizer": str(tok_file) if tok_file.is_file() else None,
        "cached_onnx_manifest": manifest,
        "runtimes": {
            "onnxruntime": has_ort,
            "tokenizers": has_tok,
            "fastembed": has_fastembed,
            "sentence_transformers": has_st,
        },
        "local_onnx_cached": local_onnx_cached,
        "local_onnx_ready": local_onnx_ready,
        "fastembed_cached": fastembed_cached,
        "dense_ready_for_default": dense_ready_for_default,
        "available_presets": sorted(ONNX_MODEL_PRESETS),
        "recommended_action": hint,
    }


def local_onnx_identity(encoder: Any, dimension: int) -> dict[str, str]:
    """Fingerprint the loaded projection without exposing a user's paths or prefixes."""
    def fingerprint(value: Any) -> str:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    identity = {"weights_sha256": _sha256_file(Path(encoder.model_path))}
    tokenizer = getattr(encoder, "_tokenizer", None)
    if tokenizer is not None and callable(getattr(tokenizer, "to_str", None)):
        identity["tokenizer_sha256"] = hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()
    identity["options_sha256"] = fingerprint({
        key: getattr(encoder, key, None)
        for key in ("max_length", "pooling", "query_prefix", "document_prefix")
    })
    identity["space_sha256"] = fingerprint({"backend": "local_onnx", "dimension": dimension, **identity})
    return identity


def probe_local_onnx(
    model: Path, dimension: int, *, previous_space: str | None = None,
) -> dict[str, Any]:
    """Run a fixed query and document locally. Never open a store or resolve a remote backend."""
    from memplex.retrieval.embedding import EmbeddingService

    try:
        if previous_space is not None and not re.fullmatch("[0-9a-fA-F]{64}", previous_space):
            raise ValueError("expected a 64-character SHA-256 fingerprint")
        service = EmbeddingService(model=f"local-onnx:{model}", dimension=dimension)
        if service.backend_kind != "local_onnx":
            raise ValueError("unexpected backend")
        vectors = (service.embed_document("Local memory test"), service.embed_query("Memory test"))
        for vector in vectors:
            if len(vector) != dimension or not all(map(math.isfinite, vector)) or not any(vector):
                raise ValueError("expected a finite, nonzero vector of the configured dimension")
        identity = local_onnx_identity(service._embedder, dimension)
    except Exception as exc:  # noqa: BLE001 - CLI must report local runtime/driver failures
        return {"status": "failed", "reason": str(exc)}
    state = "unknown"
    if previous_space:
        state = "same_projection" if previous_space.lower() == identity["space_sha256"] else "rebuild_required"
    return {
        "status": "pass", "backend": service.backend_kind, "dimension": dimension,
        "persistent_vectors": state, **identity,
    }
