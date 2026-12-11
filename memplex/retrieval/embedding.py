"""EmbeddingService -- vector embedding generation, storage and refresh.

Supports an offline default embedder, optional HuggingFace-backed models,
optional local ONNX models, configurable dimension, batch size, and Contextual
Retrieval (Anthropic's document-context prefix injection).

Embedding strategies::

    NAME_ONLY    -- function name only
    NAME_DOMAIN  -- name + domain
    FULL         -- name + trigger + action + benefit
    SEMANTIC     -- concise semantic summary for search

Usage::

    svc = EmbeddingService(model="default", storage=store, vector_store=vs)
    vector = svc.embed("some text")
    svc.refresh_all()
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import threading
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Optional

from memplex.models import Function, RefreshResult

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_EN_SUFFIXES = (
    "ation",
    "ition",
    "ments",
    "ment",
    "ness",
    "ings",
    "ing",
    "ies",
    "ied",
    "ers",
    "er",
    "est",
    "ed",
    "ly",
    "es",
    "s",
)


def _light_stem(token: str) -> str:
    """Strip one common English inflection suffix while keeping >=3-char root."""
    for suffix in _EN_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


_LEXICAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "am", "an", "and", "any", "are", "as", "at", "be", "been",
        "being", "but", "by", "can", "could", "did", "do", "does", "for", "from",
        "had", "has", "have", "he", "her", "here", "him", "his", "how", "i", "if",
        "in", "into", "is", "it", "its", "just", "may", "me", "might", "mine",
        "must", "my", "no", "not", "of", "on", "or", "our", "ours", "shall",
        "she", "should", "so", "some", "than", "that", "the", "their", "them",
        "then", "there", "these", "they", "this", "those", "to", "too", "us",
        "very", "was", "we", "were", "what", "when", "where", "which", "who",
        "whom", "why", "will", "with", "would", "you", "your", "yours",
    }
)
_CJK_STOP_CHARS: frozenset[str] = frozenset(
    {"的", "了", "是", "在", "和", "有", "我", "你", "他", "她", "它", "们", "这", "那", "个", "就", "都", "也", "很", "不", "吗", "呢", "吧", "啊"}
)


def _tfidf_features(text: str) -> list[tuple[str, float]]:
    """Extract Unicode tokens, English stems/boundary 3-grams, and CJK bigrams."""
    lowered = text.lower()
    features: list[tuple[str, float]] = []
    for match in _CJK_RUN_RE.finditer(lowered):
        run = match.group(0)
        cjk_unigrams = [(f"u:{ch}", 0.35) for ch in run if ch not in _CJK_STOP_CHARS]
        if cjk_unigrams:
            features.extend(cjk_unigrams)
        else:
            features.extend((f"u:{ch}", 0.35) for ch in run)
        for i in range(len(run) - 1):
            features.append((f"c:{run[i : i + 2]}", 1.0))
    non_cjk = _CJK_RUN_RE.sub(" ", lowered)
    raw_words = _WORD_TOKEN_RE.findall(non_cjk)
    content_words = [tok for tok in raw_words if tok not in _LEXICAL_STOPWORDS]
    selected_words = content_words if content_words else (raw_words if not features else [])
    include_boundary_ngrams = len(text) <= 256
    for tok in selected_words:
        features.append((tok, 1.0))
        if tok.isascii() and tok.isalpha() and len(tok) >= 3:
            features.append((f"s:{_light_stem(tok)}", 0.5))
            if include_boundary_ngrams and len(tok) >= 5:
                features.append((f"g:{tok[:3]}", 0.25))
                features.append((f"g:{tok[-3:]}", 0.25))
    return features


def _weighted_feature_counts(
    features: list[tuple[str, float]],
) -> tuple[dict[str, float], float]:
    tf: dict[str, float] = {}
    total_weight = 0.0
    for feat, weight in features:
        tf[feat] = tf.get(feat, 0.0) + weight
        total_weight += weight
    return tf, total_weight


def _bucket_and_sign(feature: str, dimension: int) -> tuple[int, float]:
    """Deterministic signed blake2b feature hashing (invariant across cold/warm states)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    hashed = int.from_bytes(digest, "little")
    sign = 1.0 if ((hashed >> 63) & 1) == 0 else -1.0
    return hashed % dimension, sign

if TYPE_CHECKING:
    from memplex.storage.base import MemoryStore
    from memplex.storage.vector import VectorStore as VectorStoreProtocol

logger = logging.getLogger(__name__)

# Type alias for embedding vectors
Vector = list[float]


# ── Embedding strategies ────────────────────────────────────────────


class EmbeddingStrategy(Enum):
    """Controls how a Function is converted to embeddable text."""

    NAME_ONLY = "name"
    NAME_DOMAIN = "name_domain"
    FULL = "full"
    SEMANTIC = "semantic"


# ── Embedder backends ───────────────────────────────────────────────


class _SentenceTransformerEmbedder:
    """Wraps ``sentence_transformers.SentenceTransformer``.

    The device comes from ``MEMPLEX_EMBEDDING_DEVICE`` (e.g. ``mps`` on
    Apple Silicon, ``cuda`` on GPU hosts); the default is CPU, which keeps
    behaviour identical for environments that never set the variable.
    """

    def __init__(self, model_name: str, dimension: int) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self.model_name = model_name
        device = os.environ.get("MEMPLEX_EMBEDDING_DEVICE", "").strip()
        if device:
            self._model = SentenceTransformer(model_name, device=device)
        else:
            self._model = SentenceTransformer(model_name)
        self.dimension = dimension

    def encode(self, text: str) -> Vector:
        return self._model.encode([text])[0].tolist()

    def encode_batch(self, texts: list[str], batch_size: int = 32) -> list[Vector]:
        embeddings = self._model.encode(texts, batch_size=batch_size)
        return [e.tolist() for e in embeddings]

    def encode_query_batch(self, texts: list[str]) -> list[Vector]:
        """Stateless backend: identical to :meth:`encode_batch`."""
        return self.encode_batch(texts)


class _SimpleTFIDFEmbedder:
    """Local embedder used for offline/default operation.

    Uses a TF-IDF-inspired bag-of-words representation.  The dimension
    is fixed to the number of unique words seen so far (padded / truncated
    to *dimension*).
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self._vocab: dict = {}  # word -> index
        self._idf: dict = {}  # word -> idf score
        self._doc_count: int = 0

    def encode(self, text: str) -> Vector:
        """Encode a document, updating vocab/idf corpus statistics."""
        return self._encode(text, update_stats=True)

    def encode_query(self, text: str) -> Vector:
        """Encode a query WITHOUT updating vocab/idf statistics.

        Query-time encoding must not mutate the corpus statistics, otherwise
        stored document vectors would drift with query history.
        """
        return self._encode(text, update_stats=False)

    def _encode(self, text: str, update_stats: bool) -> Vector:
        words = text.lower().split()
        if not words:
            return [0.0] * self.dimension

        if update_stats:
            # Update vocabulary (document path only)
            self._doc_count += 1
            unique_words = set(words)
            for w in unique_words:
                if w not in self._vocab:
                    self._vocab[w] = len(self._vocab)
                self._idf[w] = self._idf.get(w, 0) + 1

        # TF-IDF vector (legacy modulo-overwrite contract preserved for model="tfidf")
        vec = [0.0] * self.dimension
        tf: dict[str, int] = {}
        for w in words:
            tf[w] = tf.get(w, 0) + 1

        for w, count in tf.items():
            # Transform-only texts have no coordinate for unknown terms.
            if not update_stats and w not in self._vocab:
                continue
            idx = self._vocab.get(w, -1) % self.dimension
            idf = self._doc_count / (self._idf.get(w, 1) + 1)
            vec[idx] = (count / len(words)) * math.log(idf + 1)

        # L2 normalize
        norm = sum(x * x for x in vec) ** 0.5
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def encode_batch(self, texts: list[str], batch_size: int = 32) -> list[Vector]:
        # Batch convenience: document-side semantics (mutates stats), kept
        # for parity with the stateless backends.
        return [self.encode(t) for t in texts]

    def encode_query_batch(self, texts: list[str]) -> list[Vector]:
        """Transform-only batch: query-time encoding must never drift the
        corpus statistics (same contract as :meth:`encode_query`)."""
        return [self.encode_query(t) for t in texts]


class _HashedLexicalEmbedder(_SimpleTFIDFEmbedder):
    """Enhanced lexical TF-IDF with EN stems, 3-grams, CJK bigrams, and signed hashing."""

    def _encode(self, text: str, update_stats: bool) -> Vector:
        features = _tfidf_features(text)
        if not features:
            return [0.0] * self.dimension

        if update_stats:
            self._doc_count += 1
            for feat in {f for f, _ in features}:
                if feat not in self._vocab:
                    self._vocab[feat] = len(self._vocab)
                self._idf[feat] = self._idf.get(feat, 0) + 1

        vec = [0.0] * self.dimension
        tf, total_weight = _weighted_feature_counts(features)
        denom = total_weight if total_weight > 0.0 else 1.0

        # Cold/unfitted transform-only mode (e.g., fresh store or post-restart
        # where no document has mutated _doc_count): project every feature via
        # deterministic signed hashing without mutating corpus stats so the
        # default vector leg and reranker remain live instead of all-zeros.
        stateless_hash = (not update_stats) and self._doc_count == 0
        for feat, weight in tf.items():
            if stateless_hash:
                idx, sign = _bucket_and_sign(feat, self.dimension)
                vec[idx] += sign * math.log1p(weight) / denom
                continue
            # Transform-only texts on a fitted corpus skip unseen terms.
            if not update_stats and feat not in self._vocab:
                continue
            if feat not in self._vocab:
                continue
            idx, sign = _bucket_and_sign(feat, self.dimension)
            idf = self._doc_count / (self._idf.get(feat, 1) + 1)
            vec[idx] += sign * (weight / denom) * math.log(idf + 1)

        norm = sum(x * x for x in vec) ** 0.5
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec


class _LocalONNXEmbedder:
    """Offline ONNX embedding backend for locally cached models."""

    def __init__(
        self,
        model_path: str,
        dimension: int,
        tokenizer_path: str | None = None,
        max_length: int = 256,
    ) -> None:
        import numpy as np
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        resolved_model = Path(model_path).expanduser()
        if not resolved_model.exists():
            raise FileNotFoundError(f"Local ONNX model not found: {resolved_model}")

        resolved_tokenizer = (
            Path(tokenizer_path).expanduser()
            if tokenizer_path
            else resolved_model.parent / "tokenizer.json"
        )
        if not resolved_tokenizer.exists():
            raise FileNotFoundError(f"Local ONNX tokenizer not found: {resolved_tokenizer}")

        self.model_path = str(resolved_model)
        self.dimension = dimension
        self.max_length = max(1, max_length)
        self._np = np
        self._tokenizer = Tokenizer.from_file(str(resolved_tokenizer))
        self._session = ort.InferenceSession(
            str(resolved_model),
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [item.name for item in self._session.get_inputs()]

    def encode(self, text: str) -> Vector:
        inputs = self._encode_inputs(text)
        outputs = self._session.run(None, inputs)
        return self._normalize_output(outputs[0], inputs.get("attention_mask"))

    def encode_batch(self, texts: list[str], batch_size: int = 32) -> list[Vector]:
        return [self.encode(text) for text in texts]

    def encode_query_batch(self, texts: list[str]) -> list[Vector]:
        """Stateless ONNX backend: identical to :meth:`encode_batch`."""
        return self.encode_batch(texts)

    def _encode_inputs(self, text: str) -> dict:
        encoding = self._tokenizer.encode(text)
        ids = list(getattr(encoding, "ids", []) or [])[: self.max_length]
        if not ids:
            ids = [0]
        attention_mask = [1] * len(ids)

        inputs = {}
        if "input_ids" in self._input_names:
            inputs["input_ids"] = self._np.array([ids], dtype=self._np.int64)
        if "attention_mask" in self._input_names:
            inputs["attention_mask"] = self._np.array(
                [attention_mask],
                dtype=self._np.int64,
            )
        if "token_type_ids" in self._input_names:
            inputs["token_type_ids"] = self._np.zeros(
                (1, len(ids)),
                dtype=self._np.int64,
            )
        if not inputs:
            inputs[self._input_names[0]] = self._np.array([ids], dtype=self._np.int64)
        return inputs

    def _normalize_output(self, output, attention_mask=None) -> Vector:
        arr = self._np.asarray(output, dtype=float)
        if arr.ndim == 3:
            token_embeddings = arr[0]
            if attention_mask is not None:
                mask = self._np.asarray(attention_mask[0], dtype=float)[:, None]
                denom = max(float(mask.sum()), 1.0)
                vec = (token_embeddings * mask).sum(axis=0) / denom
            else:
                vec = token_embeddings.mean(axis=0)
        elif arr.ndim == 2:
            vec = arr[0]
        else:
            vec = arr.reshape(-1)

        values = [float(value) for value in vec.tolist()]
        if len(values) < self.dimension:
            values.extend([0.0] * (self.dimension - len(values)))
        elif len(values) > self.dimension:
            values = values[: self.dimension]

        norm = sum(value * value for value in values) ** 0.5
        if norm > 0:
            values = [value / norm for value in values]
        return values


# ── Remote embedding service boundary ───────────────────────────────


class RemoteEmbedder:
    """OpenAI-compatible ``/embeddings`` endpoint backend.

    The embedding model as a service boundary: seeding throughput is no
    longer bound to one process's CPU/MPS (bge-m3 profiled at ~74ms per
    long text in-process), and embedding workers scale independently of
    the store. Selected with ``model="remote"`` plus
    ``embedding.remote_url`` / ``remote_model`` / ``remote_api_key``.

    Fail-closed by contract: HTTP errors, malformed payloads, and
    dimension mismatches raise -- this backend never silently degrades
    to TF-IDF (a deployment labelled semantic must stay semantic).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        dimension: int,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_request_size: int = 16,
    ) -> None:
        # Managed endpoints cap inputs per request (bigmodel rejects
        # larger lists with a bare 400); chunk well under the common caps.
        if not base_url:
            raise ValueError("remote embedding requires embedding.remote_url")
        try:
            import requests
        except ImportError as exc:  # pragma: no cover - requests is a core dep
            raise RuntimeError("requests is required for remote embeddings") from exc
        self._requests = requests
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._dimension = dimension
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout = timeout
        self._max_request_size = max(1, max_request_size)

    def _post(self, texts: list[str]) -> list[Vector]:
        resp = self._requests.post(
            f"{self._base_url}/embeddings",
            json={"model": self._model, "input": list(texts)},
            headers=self._headers,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        # OpenAI-compatible servers may return data out of order; the
        # mandatory "index" field restores request order.
        entries = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
        if len(entries) != len(texts):
            raise ValueError(
                f"remote embedding returned {len(entries)} vectors for "
                f"{len(texts)} inputs"
            )
        vectors: list[Vector] = []
        for entry in entries:
            vector = [float(value) for value in entry.get("embedding", [])]
            if len(vector) != self._dimension:
                raise ValueError(
                    f"remote embedding dimension {len(vector)} does not "
                    f"match configured embedding.dimension {self._dimension}"
                )
            vectors.append(vector)
        return vectors

    def encode(self, text: str) -> Vector:
        return self._post([text])[0]

    def encode_query(self, text: str) -> Vector:
        # Stateless backend: query embedding is document embedding.
        return self.encode(text)

    def encode_batch(self, texts: list[str], batch_size: int = 32) -> list[Vector]:
        if not texts:
            return []
        size = max(1, batch_size)
        vectors: list[Vector] = []
        for start in range(0, len(texts), size):
            vectors.extend(self._post(texts[start : start + size]))
        return vectors

    def encode_query_batch(self, texts: list[str]) -> list[Vector]:
        # Chunked to the endpoint's per-request input cap; each request is
        # still a server-side batch.
        if not texts:
            return []
        vectors: list[Vector] = []
        for start in range(0, len(texts), self._max_request_size):
            vectors.extend(self._post(texts[start : start + self._max_request_size]))
        return vectors


# ── EmbeddingService ─────────────────────────────────────────────────


class EmbeddingService:
    """Vector embedding service.

    Parameters
    ----------
    model:
        Embedding model name. ``"default"`` uses local retrieval and local
        embeddings, and auto-enables local ONNX only when
        ``MEMPLEX_LOCAL_ONNX_MODEL`` points at an existing local model.
        ``"tfidf"``, ``"offline"``, and ``"lite"`` force local TF-IDF
        embeddings. Use ``"local-onnx"``, ``"local-onnx:<path>``, or
        ``"onnx:<path>"`` for a local ONNX model. Use ``"minilm"``,
        ``"bge-m3"``, ``"bge-small"``, a raw sentence-transformers model id, or
        ``"hf:<model-id>"`` to opt into HuggingFace-backed embeddings.
    dimension:
        Embedding vector dimension.
    storage:
        Optional :class:`MemoryStore` for ``refresh`` / ``refresh_all``.
    vector_store:
        Optional :class:`VectorStore` for upsert operations.
    batch_size:
        Default batch size for :meth:`embed_batch` (wired from
        ``config.embedding.batch_size`` by the service layer).
    contextual_retrieval:
        Default for :meth:`embed_function`'s *use_contextual* (wired
        from ``config.embedding.contextual_retrieval`` by the service
        layer).
    """

    _OFFLINE_MODELS: ClassVar[set[str]] = {
        "default",
        "tfidf",
        "offline",
        "lite",
        "local",
        "lexical",
        "hashed",
        "tfidf-v2",
    }
    _HF_PREFIX = "hf:"
    _LOCAL_ONNX_MODELS: ClassVar[set[str]] = {"local-onnx", "onnx"}
    _LOCAL_ONNX_PREFIXES = ("local-onnx:", "onnx:")
    _MODEL_MAP: ClassVar[dict[str, str]] = {
        "minilm": "sentence-transformers/all-MiniLM-L6-v2",
        "bge-m3": "BAAI/bge-m3",
        "bge-small": "BAAI/bge-small-en-v1.5",
    }

    def __init__(
        self,
        model: str = "default",
        dimension: int = 384,
        storage: MemoryStore | None = None,
        vector_store: VectorStoreProtocol | None = None,
        batch_size: int = 32,
        contextual_retrieval: bool = True,
        remote_url: str | None = None,
        remote_model: str = "",
        remote_api_key: str | None = None,
        remote_timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.dimension = dimension
        self.storage = storage
        self.vector_store = vector_store
        self.batch_size = batch_size
        self.contextual_retrieval = contextual_retrieval
        self._remote_url = remote_url
        self._remote_model = remote_model
        self._remote_api_key = remote_api_key
        self._remote_timeout = remote_timeout
        self._embedder = self._create_embedder(model, dimension)
        # Model backends are not thread-safe under concurrent callers
        # (observed: the query-pipeline thread pool and the background
        # worker hitting the same MPS-backed model wedged both threads
        # with zero CPU). Serialize every backend call at this boundary;
        # RLock because batch helpers delegate to single-text paths on
        # the same object.
        self._model_lock = threading.RLock()
        # Sparse leg backend (BGEM3FlagModel): lazily loaded, False once a
        # load/encode failed (leg off for the process lifetime).
        self._sparse_model: object | None = None

    # ── Public API ──────────────────────────────────────────────────

    @property
    def supports_stateless_query(self) -> bool:
        """True when transform-only query encoding works without prior fitting."""
        return type(self._embedder) is not _SimpleTFIDFEmbedder

    def embed(self, text: str) -> Vector:
        """Generate an embedding vector for a single text."""
        with self._model_lock:
            return self._embedder.encode(text)

    def embed_sparse_batch(
        self, texts: list[str], batch_size: int | None = None
    ) -> list[dict[str, float]] | None:
        """bge-m3 sparse lexical weights (token-id string -> weight).

        Only available when FlagEmbedding is importable and the
        configured model is bge-m3; returns None otherwise so the sparse
        retrieval leg fails closed to off (never blocks a query). The
        sparse backend is a separate lazy instance - SentenceTransformer
        cannot expose bge-m3's lexical head - serialized under the same
        model lock.
        """
        if self.model != "bge-m3":
            return None
        with self._model_lock:
            if self._sparse_model is None:
                try:
                    from FlagEmbedding import BGEM3FlagModel  # type: ignore

                    self._sparse_model = BGEM3FlagModel(
                        "BAAI/bge-m3", use_fp16=False
                    )
                except Exception:  # noqa: BLE001 - no backend = leg off
                    self._sparse_model = False
                    return None
            if self._sparse_model is False:
                return None
            backend = self._sparse_model
            clamped = [t[:8192] if len(t) > 8192 else t for t in texts]
            chunk = min(batch_size or self.batch_size, 16) or 16
            weights: list[dict[str, float]] = []
            for i in range(0, len(clamped), chunk):
                part = clamped[i : i + chunk]
                try:
                    out = backend.encode(part, return_sparse=True)
                except Exception:  # noqa: BLE001 - sparse failure = leg off
                    return None
                for lex in out["lexical_weights"]:
                    weights.append(
                        {k: float(v) for k, v in lex.items() if float(v) > 0.0}
                    )
            return weights

    def embed_query(self, text: str) -> Vector:
        """Embed a query-time text without mutating corpus statistics.

        Backends with internal statistics (TF-IDF) expose ``encode_query``
        so that document vectors do not drift with query history; other
        backends fall back to the regular ``encode``.
        """
        with self._model_lock:
            encode_query = getattr(self._embedder, "encode_query", None)
            if callable(encode_query):
                return encode_query(text)
            return self._embedder.encode(text)

    def embed_batch(self, texts: list[str], batch_size: int | None = None) -> list[Vector]:
        """Batch generate embedding vectors.

        *batch_size* defaults to the service-level default configured at
        construction (``self.batch_size``) when not given explicitly.
        """
        if batch_size is None:
            batch_size = self.batch_size
        with self._model_lock:
            return self._embedder.encode_batch(texts, batch_size=batch_size)

    def embed_query_batch(self, texts: list[str], batch_size: int | None = None) -> list[Vector]:
        """Batch transform-only embeddings (see :meth:`embed_query`).

        Caps per-text length and chunk size: very large batches of very
        long texts wedge the MPS backend with all threads parked and
        zero CPU (observed on 6k-char corpus backfills), so the
        transform-only path clamps defensively.
        """
        if not texts:
            return []
        clamped = [t[:8192] if len(t) > 8192 else t for t in texts]
        chunk = min(batch_size or self.batch_size, 16) or 16
        with self._model_lock:
            encode_query_batch = getattr(self._embedder, "encode_query_batch", None)
            encode_batch = getattr(self._embedder, "encode_batch", None)
            vectors: list[Vector] = []
            for start in range(0, len(clamped), chunk):
                part = clamped[start : start + chunk]
                if callable(encode_query_batch):
                    vectors.extend(encode_query_batch(part))
                elif callable(encode_batch):
                    vectors.extend(encode_batch(part))
                else:
                    vectors.extend(self._embedder.encode(item) for item in part)
            return vectors

    def embed_function(
        self,
        func: Function,
        source: object | None = None,
        use_contextual: bool | None = None,
    ) -> Vector:
        """Generate an embedding for a Function.

        When *source* is available and *use_contextual* is True, a document
        context prefix is prepended (Contextual Retrieval). *use_contextual*
        defaults to the configured ``self.contextual_retrieval`` when not
        given explicitly.
        """
        if use_contextual is None:
            use_contextual = self.contextual_retrieval
        content = self.function_to_text(func)
        if use_contextual and source is not None:
            origin = (
                getattr(source, "url", None) or str(getattr(source, "source_path", "")) or "unknown"
            )
            content = f"[文档: {origin} | 领域: {func.domain or '未分类'}] {content}"
        return self.embed(content)

    def function_to_text(
        self,
        func: Function,
        strategy: EmbeddingStrategy = EmbeddingStrategy.FULL,
    ) -> str:
        """Convert a Function to embeddable text per *strategy*."""
        if strategy == EmbeddingStrategy.NAME_ONLY:
            return func.name

        if strategy == EmbeddingStrategy.NAME_DOMAIN:
            return f"{func.name} {func.domain or ''}"

        if strategy == EmbeddingStrategy.SEMANTIC:
            parts = [func.name, func.domain or ""]
            triggers = [fv.desc for fv in func.trigger if fv.status == "active"][:2]
            actions = [fv.desc for fv in func.action if fv.status == "active"][:2]
            if triggers:
                parts.append(f"触发: {'; '.join(triggers)}")
            if actions:
                parts.append(f"动作: {'; '.join(actions)}")
            return " ".join(parts)

        # FULL
        parts = [func.name, func.domain or ""]
        for fv in func.trigger:
            if fv.status == "active":
                parts.append(fv.desc)
        for fv in func.action:
            if fv.status == "active":
                parts.append(fv.desc)
        for fv in func.benefit:
            if fv.status == "active":
                parts.append(fv.desc)
        return " ".join(parts)

    def refresh(self, func_id: str) -> None:
        """Re-embed a single Function and upsert into the vector store."""
        if self.storage is None or self.vector_store is None:
            logger.warning("Cannot refresh: storage or vector_store not configured")
            return
        func = self.storage.get(func_id)
        if func is None:
            logger.warning("Function %s not found for refresh", func_id)
            return
        vector = self.embed_function(func)
        self.vector_store.upsert(func_id, vector)

    def refresh_all(self, batch_size: int = 100) -> RefreshResult:
        """Re-embed all Functions in batches and upsert into the vector store.

        Used after model or strategy changes.
        """
        if self.storage is None or self.vector_store is None:
            logger.warning("Cannot refresh_all: storage or vector_store not configured")
            return RefreshResult(total=0, refreshed=0)

        refreshed = 0
        offset = 0

        while True:
            batch = self.storage.list_functions(offset=offset, limit=batch_size)
            if not batch:
                break

            texts = [self.function_to_text(f) for f in batch]
            vectors = self.embed_batch(texts)
            self.vector_store.upsert_batch({f.id: v for f, v in zip(batch, vectors)})
            refreshed += len(batch)
            offset += batch_size

        return RefreshResult(total=refreshed, refreshed=refreshed)

    # ── Private ─────────────────────────────────────────────────────

    def _create_embedder(self, model: str, dimension: int):
        """Create the appropriate embedder backend."""
        model_key = (model or "default").strip()
        model_lookup_key = model_key.lower()

        onnx_model_path, onnx_explicit = self._resolve_local_onnx_model_path(
            model_key,
            model_lookup_key,
        )
        if onnx_model_path:
            try:
                return _LocalONNXEmbedder(
                    model_path=onnx_model_path,
                    tokenizer_path=os.getenv("MEMPLEX_LOCAL_ONNX_TOKENIZER"),
                    max_length=self._local_onnx_max_length(),
                    dimension=dimension,
                )
            except Exception as exc:
                if onnx_explicit:
                    raise RuntimeError(
                        f"Failed to load explicit local ONNX embedding model "
                        f"{onnx_model_path}: {exc}"
                    ) from exc
                logger.warning(
                    "Failed to load local ONNX embedding model %s: %s. "
                    "Falling back to hashed lexical embedder",
                    onnx_model_path,
                    exc,
                )
                return _HashedLexicalEmbedder(dimension=dimension)

        if onnx_explicit:
            raise ValueError(
                "Local ONNX embedding requested but no model path was provided. "
                "Set MEMPLEX_LOCAL_ONNX_MODEL or use "
                "MEMPLEX_EMBEDDING_MODEL=local-onnx:/path/to/model.onnx."
            )

        if model_lookup_key == "tfidf":
            logger.debug("Using legacy TF-IDF embedder for embedding model %s", model_key)
            return _SimpleTFIDFEmbedder(dimension=dimension)

        if model_lookup_key in self._OFFLINE_MODELS:
            logger.debug("Using hashed lexical embedder for embedding model %s", model_key)
            return _HashedLexicalEmbedder(dimension=dimension)

        if model_lookup_key in {"remote", "http", "api"}:
            if not self._remote_url:
                raise ValueError(
                    "embedding.model='remote' requires embedding.remote_url "
                    "(or MEMPLEX_EMBEDDING_REMOTE_URL) pointing at an "
                    "OpenAI-compatible /embeddings endpoint."
                )
            if not self._remote_model:
                raise ValueError(
                    "embedding.model='remote' requires embedding.remote_model "
                    "(the server-side model name)."
                )
            logger.debug(
                "Using remote embedding service %s (model %s)",
                self._remote_url,
                self._remote_model,
            )
            return RemoteEmbedder(
                base_url=self._remote_url,
                model=self._remote_model,
                dimension=dimension,
                api_key=self._remote_api_key,
                timeout=self._remote_timeout,
            )

        if model_lookup_key.startswith(self._HF_PREFIX):
            model_name = model_key[len(self._HF_PREFIX) :]
        else:
            model_name = self._MODEL_MAP.get(model_lookup_key, model_key)

        # An explicitly requested semantic model must not silently degrade
        # to TF-IDF: a benchmark or deployment labelled "minilm" would then
        # measure the lexical stack and publish it as semantic evidence.
        try:
            return _SentenceTransformerEmbedder(model_name, dimension)
        except ImportError as exc:
            raise RuntimeError(
                f"sentence-transformers is required for embedding model "
                f"{model_key!r} (resolved to {model_name!r}) but is not "
                f"installed; install the 'embedding' extra or use a "
                f"'default'/'offline' model."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model {model_name!r} "
                f"(requested {model_key!r}): {exc}"
            ) from exc

    @classmethod
    def _resolve_local_onnx_model_path(
        cls,
        model_key: str,
        model_lookup_key: str,
    ) -> tuple[str, bool]:
        """Resolve a local ONNX model path from model string or environment."""
        for prefix in cls._LOCAL_ONNX_PREFIXES:
            if model_lookup_key.startswith(prefix):
                return model_key.split(":", 1)[1].strip(), True

        if model_lookup_key in cls._LOCAL_ONNX_MODELS:
            return os.getenv("MEMPLEX_LOCAL_ONNX_MODEL", "").strip(), True

        if model_lookup_key == "default":
            return os.getenv("MEMPLEX_LOCAL_ONNX_MODEL", "").strip(), False

        return "", False

    @staticmethod
    def _local_onnx_max_length() -> int:
        """Return local ONNX tokenizer max length from environment."""
        try:
            return int(os.getenv("MEMPLEX_LOCAL_ONNX_MAX_LENGTH", "256"))
        except ValueError:
            return 256
