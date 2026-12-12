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

    is_dense: ClassVar[bool] = True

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
    """Offline ONNX embedding backend for locally cached dense models.

    Supports true padded batch inference (falling back safely to single-item
    inference for static batch-1 exports), configurable CLS/mean pooling, and
    optional query instruction prefixes.
    """

    is_dense: ClassVar[bool] = True

    def __init__(
        self,
        model_path: str,
        dimension: int,
        tokenizer_path: str | None = None,
        max_length: int = 256,
        pooling: str = "auto",
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        import numpy as np
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        from memplex.retrieval.onnx_bootstrap import local_onnx_threads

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
        self.pooling = self._resolve_pooling(pooling, resolved_model)
        self.query_prefix = query_prefix or ""
        self.document_prefix = document_prefix or ""
        self._np = np
        self._tokenizer = Tokenizer.from_file(str(resolved_tokenizer))
        self._pad_token_id = self._resolve_pad_token_id(self._tokenizer)
        self.intra_op_threads = local_onnx_threads() if hasattr(ort, "SessionOptions") else 0
        options = {}
        if self.intra_op_threads:
            pool = ort.SessionOptions()
            pool.intra_op_num_threads = self.intra_op_threads
            pool.add_session_config_entry("session.intra_op.allow_spinning", "0")
            options["sess_options"] = pool
        self._session = ort.InferenceSession(
            str(resolved_model),
            providers=["CPUExecutionProvider"],
            **options,
        )
        self._input_names = [item.name for item in self._session.get_inputs()]

    @staticmethod
    def _resolve_pad_token_id(tokenizer: object) -> int:
        padding = getattr(tokenizer, "padding", None)
        if isinstance(padding, dict):
            pad_id = padding.get("pad_id")
            if type(pad_id) is int and pad_id >= 0:
                return pad_id
        token_to_id = getattr(tokenizer, "token_to_id", None)
        if callable(token_to_id):
            for token in ("<pad>", "[PAD]"):
                resolved = token_to_id(token)
                if type(resolved) is int and resolved >= 0:
                    return resolved
        return 0

    @staticmethod
    def _resolve_pooling(pooling: str, resolved_model: Path) -> str:
        mode = (pooling or "auto").strip().lower()
        if mode in {"mean", "cls"}:
            return mode
        hint = f"{resolved_model.parent.name}/{resolved_model.name}".lower()
        return "cls" if "bge" in hint else "mean"

    def encode(self, text: str) -> Vector:
        return self._encode_prepared(self.document_prefix + text)

    def _encode_prepared(self, text: str) -> Vector:
        inputs = self._encode_inputs(text)
        outputs = self._session.run(None, inputs)
        return self._normalize_output(outputs[0], inputs.get("attention_mask"))

    def _query_usable(self, text: str) -> bool:
        # Count the user's words before adding a language-specific instruction.
        # Otherwise an English instruction can hide a mostly unknown query.
        tokenizer = getattr(self, "_tokenizer", None)
        if tokenizer is None:
            return True
        tokens = getattr(tokenizer.encode(text), "tokens", ())[: self.max_length]
        specials = {"[CLS]", "[SEP]", "[PAD]", "<s>", "</s>", "<pad>"}
        content = [token for token in tokens if token not in specials]
        return 2 * sum(token in {"[UNK]", "<unk>"} for token in content) <= len(content)

    def encode_query(self, text: str) -> Vector:
        if not self._query_usable(text):
            return [0.0] * self.dimension
        return self._encode_prepared(self.query_prefix + text)

    def encode_batch(self, texts: list[str], batch_size: int = 32) -> list[Vector]:
        return self._encode_prefixed_batch(texts, self.document_prefix, batch_size)

    def _encode_prefixed_batch(self, texts: list[str], prefix: str, batch_size: int) -> list[Vector]:
        size = max(1, batch_size)
        vectors: list[Vector] = []
        for start in range(0, len(texts), size):
            chunk = texts[start : start + size]
            vectors.extend(self._encode_chunk([prefix + text for text in chunk] if prefix else chunk))
        return vectors

    def encode_query_batch(self, texts: list[str]) -> list[Vector]:
        """Preserve input positions even when some queries require lexical fallback."""
        usable = [self._query_usable(text) for text in texts]
        selected = [text for text, keep in zip(texts, usable, strict=True) if keep]
        vectors = iter(self._encode_prefixed_batch(selected, self.query_prefix, 32))
        return [next(vectors) if keep else [0.0] * self.dimension for keep in usable]

    def _encode_chunk(self, chunk: list[str]) -> list[Vector]:
        if len(chunk) == 1:
            return [self._encode_prepared(chunk[0])]
        try:
            inputs = self._encode_batch_inputs(chunk)
            outputs = self._session.run(None, inputs)
            batch_vecs = self._normalize_batch_output(
                outputs[0], inputs.get("attention_mask"), expected_batch=len(chunk)
            )
            if batch_vecs is not None:
                return batch_vecs
        except Exception as exc:  # noqa: BLE001 - static batch-1 ONNX export fallback
            logger.debug("ONNX batched run fell back to per-item encode: %s", exc)
        return [self._encode_prepared(text) for text in chunk]

    def _tokenize_ids(self, text: str) -> list[int]:
        encoding = self._tokenizer.encode(text)
        ids = list(getattr(encoding, "ids", []) or [])[: self.max_length]
        return ids if ids else [0]

    def _encode_inputs(self, text: str) -> dict:
        ids = self._tokenize_ids(text)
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

    def _encode_batch_inputs(self, texts: list[str]) -> dict:
        token_lists = [self._tokenize_ids(text) for text in texts]
        max_len = max(len(ids) for ids in token_lists)
        padded_ids: list[list[int]] = []
        padded_masks: list[list[int]] = []
        for ids in token_lists:
            pad_len = max_len - len(ids)
            padded_ids.append(ids + [self._pad_token_id] * pad_len)
            padded_masks.append([1] * len(ids) + [0] * pad_len)

        inputs = {}
        if "input_ids" in self._input_names:
            inputs["input_ids"] = self._np.array(padded_ids, dtype=self._np.int64)
        if "attention_mask" in self._input_names:
            inputs["attention_mask"] = self._np.array(padded_masks, dtype=self._np.int64)
        if "token_type_ids" in self._input_names:
            inputs["token_type_ids"] = self._np.zeros(
                (len(texts), max_len),
                dtype=self._np.int64,
            )
        if not inputs:
            inputs[self._input_names[0]] = self._np.array(padded_ids, dtype=self._np.int64)
        return inputs

    def _finalize_vector(self, vec) -> Vector:
        values = [float(value) for value in vec.tolist()]
        if len(values) < self.dimension:
            values.extend([0.0] * (self.dimension - len(values)))
        elif len(values) > self.dimension:
            values = values[: self.dimension]

        norm = sum(value * value for value in values) ** 0.5
        if norm > 0:
            values = [value / norm for value in values]
        return values

    def _pool_tokens(self, token_embeddings, mask_row=None):
        if self.pooling == "cls":
            return token_embeddings[0]
        if mask_row is not None:
            mask = self._np.asarray(mask_row, dtype=float)[:, None]
            denom = max(float(mask.sum()), 1.0)
            return (token_embeddings * mask).sum(axis=0) / denom
        return token_embeddings.mean(axis=0)

    def _normalize_output(self, output, attention_mask=None) -> Vector:
        arr = self._np.asarray(output, dtype=float)
        if arr.ndim == 3:
            mask_row = attention_mask[0] if attention_mask is not None else None
            vec = self._pool_tokens(arr[0], mask_row)
        elif arr.ndim == 2:
            vec = arr[0]
        else:
            vec = arr.reshape(-1)
        return self._finalize_vector(vec)

    def _normalize_batch_output(
        self, output, attention_mask, *, expected_batch: int
    ) -> list[Vector] | None:
        arr = self._np.asarray(output, dtype=float)
        if arr.ndim not in (2, 3) or arr.shape[0] != expected_batch:
            return None
        vectors: list[Vector] = []
        for idx in range(expected_batch):
            if arr.ndim == 3:
                mask_row = attention_mask[idx] if attention_mask is not None else None
                vec = self._pool_tokens(arr[idx], mask_row)
            else:
                vec = arr[idx]
            vectors.append(self._finalize_vector(vec))
        return vectors


class _FastEmbedEmbedder:
    """Zero-PyTorch local ONNX dense embedder backed by ``fastembed``.

    Uses fastembed's ``passage_embed`` / ``query_embed`` methods when exposed so
    asymmetric dense models (e.g. BGE / E5) apply query prefixes cleanly on the
    query leg without polluting document embeddings.
    """

    is_dense: ClassVar[bool] = True

    def __init__(
        self,
        model_name: str,
        dimension: int,
        cache_dir: str | None = None,
    ) -> None:
        from fastembed import TextEmbedding  # type: ignore

        self.model_name = model_name
        self.dimension = dimension
        kwargs: dict[str, object] = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = str(Path(cache_dir).expanduser())
        self._model = TextEmbedding(**kwargs)

    def _finalize(self, raw_vec) -> Vector:
        values = [float(value) for value in list(raw_vec)]
        if len(values) < self.dimension:
            values.extend([0.0] * (self.dimension - len(values)))
        elif len(values) > self.dimension:
            values = values[: self.dimension]
        norm = sum(value * value for value in values) ** 0.5
        if norm > 0:
            values = [value / norm for value in values]
        return values

    def _run_embed(
        self, texts: list[str], *, is_query: bool, batch_size: int = 32
    ) -> list[Vector]:
        if not texts:
            return []
        method = (
            getattr(self._model, "query_embed", None)
            if is_query
            else getattr(self._model, "passage_embed", None)
        )
        if not callable(method):
            method = self._model.embed
        try:
            raw_iter = method(texts, batch_size=max(1, batch_size))
        except TypeError:
            raw_iter = method(texts)
        return [self._finalize(vec) for vec in raw_iter]

    def encode(self, text: str) -> Vector:
        return self._run_embed([text], is_query=False, batch_size=1)[0]

    def encode_query(self, text: str) -> Vector:
        return self._run_embed([text], is_query=True, batch_size=1)[0]

    def encode_batch(self, texts: list[str], batch_size: int = 32) -> list[Vector]:
        return self._run_embed(texts, is_query=False, batch_size=batch_size)

    def encode_query_batch(self, texts: list[str]) -> list[Vector]:
        return self._run_embed(texts, is_query=True, batch_size=32)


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

    is_dense: ClassVar[bool] = True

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
        embeddings, and auto-enables local ONNX when ``MEMPLEX_LOCAL_ONNX_MODEL``,
        ``MEMPLEX_LOCAL_ONNX_DIR``, or ``~/.cache/memplex/onnx`` contains a local
        ONNX model + ``tokenizer.json`` (opt out via ``MEMPLEX_LOCAL_ONNX_DISABLE=1``).
        ``"tfidf"``, ``"offline"``, and ``"lite"`` force local lexical/TF-IDF
        embeddings. Use ``"local-onnx"``, ``"local-onnx:<path>"``, or
        ``"onnx:<path>"`` for explicit local ONNX (requires ``memplex[local-onnx]``).
        Use ``"fastembed"`` or ``"fastembed:<model>"`` for the optional zero-PyTorch
        ``fastembed`` backend (installed separately via ``pip install fastembed``;
        fails closed when unavailable). Use ``"minilm"``, ``"bge-m3"``,
        ``"bge-small"``, a raw sentence-transformers model id, or ``"hf:<model-id>"``
        to opt into HuggingFace-backed embeddings.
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
    _FASTEMBED_PREFIX = "fastembed:"
    _FASTEMBED_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
    _LOCAL_ONNX_MODELS: ClassVar[set[str]] = {"local-onnx", "onnx"}
    _LOCAL_ONNX_PREFIXES = ("local-onnx:", "onnx:")
    _DEFAULT_LOCAL_ONNX_CACHE_DIR = Path("~/.cache/memplex/onnx")
    _MODEL_MAP: ClassVar[dict[str, str]] = {
        "minilm": "sentence-transformers/all-MiniLM-L6-v2",
        "bge-m3": "BAAI/bge-m3",
        "bge-small": "BAAI/bge-small-en-v1.5",
        "bge-small-zh": "BAAI/bge-small-zh-v1.5",
        "bge-base": "BAAI/bge-base-en-v1.5",
        "e5-small": "intfloat/multilingual-e5-small",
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

    @property
    def backend_kind(self) -> str:
        """Canonical label for the active embedder backend."""
        if isinstance(self._embedder, _SentenceTransformerEmbedder):
            return "sentence_transformers"
        if isinstance(self._embedder, _LocalONNXEmbedder):
            return "local_onnx"
        if isinstance(self._embedder, _FastEmbedEmbedder):
            return "fastembed"
        if isinstance(self._embedder, RemoteEmbedder):
            return "remote"
        if isinstance(self._embedder, _HashedLexicalEmbedder):
            return "hashed_lexical"
        if isinstance(self._embedder, _SimpleTFIDFEmbedder):
            return "tfidf"
        return "custom"

    @property
    def is_dense(self) -> bool:
        """True when backed by a neural/dense semantic encoder rather than lexical hashing."""
        return not isinstance(self._embedder, _SimpleTFIDFEmbedder)

    def local_projection_fingerprint(self) -> str | None:
        """Bind an optional Lite restart cache to the actual local encoder."""
        if not isinstance(self._embedder, _LocalONNXEmbedder):
            return None
        import onnxruntime

        from memplex.retrieval.onnx_bootstrap import local_onnx_identity

        identity = local_onnx_identity(self._embedder, self.dimension)
        if "tokenizer_sha256" not in identity:
            return None
        # Dynamic quantization may depend on the runtime and batch composition.
        value = (
            f"doc-v1:{identity['space_sha256']}:{onnxruntime.__version__}:"
            f"{self.batch_size}:{self._embedder.intra_op_threads}"
        )
        return hashlib.sha256(value.encode()).hexdigest()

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

    def embed_document(self, text: str) -> Vector:
        """Embed a document/passage without mutating TF-IDF stats or adding query prefixes."""
        if self.is_dense:
            return self.embed(text)
        return self.embed_query(text)

    def embed_documents(
        self, texts: list[str], batch_size: int | None = None
    ) -> list[Vector]:
        """Batch embed documents/passages without mutating TF-IDF stats or adding query prefixes."""
        if not texts:
            return []
        if not self.is_dense:
            return self.embed_query_batch(texts, batch_size=batch_size)
        clamped = [t[:8192] if len(t) > 8192 else t for t in texts]
        chunk = min(batch_size or self.batch_size, 16) or 16
        with self._model_lock:
            encode_batch = getattr(self._embedder, "encode_batch", None)
            vectors: list[Vector] = []
            for start in range(0, len(clamped), chunk):
                part = clamped[start : start + chunk]
                if callable(encode_batch):
                    vectors.extend(encode_batch(part, batch_size=chunk))
                else:
                    vectors.extend(self._embedder.encode(item) for item in part)
            return vectors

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

    @staticmethod
    def _manifest_for_onnx_path(onnx_model_path: str) -> dict[str, object]:
        from memplex.retrieval.onnx_bootstrap import check_onnx_cache, read_onnx_manifest

        path = Path(onnx_model_path).expanduser()
        manifest = read_onnx_manifest(path.parent)
        override = os.getenv("MEMPLEX_LOCAL_ONNX_TOKENIZER", "").strip()
        if not check_onnx_cache(path, manifest, Path(override).expanduser() if override else None):
            raise ValueError("ONNX cache integrity check failed. Re-run memplex embedding setup --force")
        return dict(manifest) if isinstance(manifest, dict) else {}

    def _build_local_onnx_embedder(
        self, onnx_model_path: str, dimension: int
    ) -> _LocalONNXEmbedder:
        manifest = self._manifest_for_onnx_path(onnx_model_path)
        env_pooling = os.getenv("MEMPLEX_LOCAL_ONNX_POOLING", "").strip()
        pooling = env_pooling or str(manifest.get("pooling") or "auto")
        env_prefix = os.getenv("MEMPLEX_LOCAL_ONNX_QUERY_PREFIX")
        query_prefix = (
            env_prefix
            if env_prefix is not None
            else str(manifest.get("query_prefix") or "")
        )
        # Older preset manifests predate asymmetric document instructions.
        # Explicit empty values preserve the legacy projection when needed.
        legacy_e5 = manifest.get("repo_id") == "intfloat/multilingual-e5-small"
        document_prefix = os.getenv(
            "MEMPLEX_LOCAL_ONNX_DOCUMENT_PREFIX",
            str(manifest.get("document_prefix", "passage: " if legacy_e5 else "") or ""),
        )
        max_len_raw = os.getenv("MEMPLEX_LOCAL_ONNX_MAX_LENGTH", "").strip()
        if max_len_raw:
            max_length = self._local_onnx_max_length()
        else:
            raw_manifest_len = manifest.get("max_length")
            max_length = (
                int(raw_manifest_len)
                if isinstance(raw_manifest_len, int)
                and not isinstance(raw_manifest_len, bool)
                and raw_manifest_len > 0
                else 256
            )
        return _LocalONNXEmbedder(
            model_path=onnx_model_path,
            tokenizer_path=os.getenv("MEMPLEX_LOCAL_ONNX_TOKENIZER", "").strip() or None,
            max_length=max_length,
            dimension=dimension,
            pooling=pooling,
            query_prefix=query_prefix,
            document_prefix=document_prefix,
        )

    @staticmethod
    def _auto_dense_disabled() -> bool:
        for env_name in ("MEMPLEX_LOCAL_ONNX_DISABLE", "MEMPLEX_AUTO_DENSE_DISABLE"):
            if os.getenv(env_name, "").strip().lower() in {"1", "true", "yes"}:
                return True
        return False

    def _try_auto_dense_default(
        self, dimension: int, *, skip_onnx_bootstrap: bool = False
    ):
        """Try opt-in ONNX auto-bootstrap or pre-cached fastembed under model='default'."""
        if self._auto_dense_disabled():
            return None
        from memplex.retrieval.onnx_bootstrap import (
            DEFAULT_ONNX_PRESET,
            _fastembed_cache_has_models,
            bootstrap_local_onnx_model,
        )

        if not skip_onnx_bootstrap and os.getenv(
            "MEMPLEX_EMBEDDING_AUTO_BOOTSTRAP", ""
        ).strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            preset = os.getenv("MEMPLEX_LOCAL_ONNX_PRESET", "").strip() or DEFAULT_ONNX_PRESET
            cache_dir = os.getenv("MEMPLEX_LOCAL_ONNX_DIR", "").strip() or str(
                self._DEFAULT_LOCAL_ONNX_CACHE_DIR
            )
            try:
                boot = bootstrap_local_onnx_model(preset=preset, cache_dir=cache_dir)
                model_path = str(boot.get("model_path") or "")
                if model_path:
                    return self._build_local_onnx_embedder(model_path, dimension)
            except Exception as exc:  # noqa: BLE001 - auto-bootstrap degrades fail-soft on default
                logger.warning(
                    "Auto-bootstrap of local ONNX dense model (%s) failed: %s. "
                    "Falling back to hashed lexical embedder",
                    preset,
                    exc,
                )

        auto_fe = os.getenv("MEMPLEX_EMBEDDING_AUTO_FASTEMBED", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        fe_cache = os.getenv("MEMPLEX_FASTEMBED_CACHE_DIR", "").strip() or None
        if auto_fe or _fastembed_cache_has_models(fe_cache):
            raw_fe = os.getenv("MEMPLEX_FASTEMBED_MODEL", "").strip()
            fe_model = (
                self._MODEL_MAP.get(raw_fe.lower(), raw_fe)
                if raw_fe
                else self._FASTEMBED_DEFAULT_MODEL
            )
            try:
                return _FastEmbedEmbedder(
                    model_name=fe_model,
                    dimension=dimension,
                    cache_dir=fe_cache,
                )
            except Exception as exc:  # noqa: BLE001 - auto-discovered fastembed degrades fail-soft
                logger.debug("Auto fastembed activation skipped: %s", exc)
        return None

    def _create_fastembed_embedder(self, model_key: str, model_lookup_key: str, dimension: int):
        raw_fe = (
            model_key[len(self._FASTEMBED_PREFIX) :].strip()
            if model_lookup_key.startswith(self._FASTEMBED_PREFIX)
            else os.getenv("MEMPLEX_FASTEMBED_MODEL", "").strip()
        )
        fe_model = (
            self._MODEL_MAP.get(raw_fe.lower(), raw_fe)
            if raw_fe
            else self._FASTEMBED_DEFAULT_MODEL
        )
        fe_cache = os.getenv("MEMPLEX_FASTEMBED_CACHE_DIR", "").strip() or None
        try:
            return _FastEmbedEmbedder(
                model_name=fe_model,
                dimension=dimension,
                cache_dir=fe_cache,
            )
        except ImportError as exc:
            raise RuntimeError(
                f"fastembed is required for embedding model {model_key!r} "
                f"(resolved to {fe_model!r}) but is not installed; install "
                f"fastembed or configure local-onnx / default."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load fastembed embedding model {fe_model!r} "
                f"(requested {model_key!r}): {exc}"
            ) from exc

    def _create_remote_embedder(self, dimension: int) -> RemoteEmbedder:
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
                return self._build_local_onnx_embedder(onnx_model_path, dimension)
            except Exception as exc:
                if onnx_explicit:
                    raise RuntimeError(
                        f"Failed to load explicit local ONNX embedding model "
                        f"{onnx_model_path}: {exc}"
                    ) from exc
                logger.warning(
                    "Failed to load local ONNX embedding model %s: %s. "
                    "Checking remaining auto-dense backends before hashed lexical fallback",
                    onnx_model_path,
                    exc,
                )
                if model_lookup_key == "default":
                    auto_dense = self._try_auto_dense_default(
                        dimension, skip_onnx_bootstrap=True
                    )
                    if auto_dense is not None:
                        return auto_dense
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

        if model_lookup_key == "default":
            auto_dense = self._try_auto_dense_default(dimension)
            if auto_dense is not None:
                return auto_dense
            logger.debug("Using hashed lexical embedder for embedding model %s", model_key)
            return _HashedLexicalEmbedder(dimension=dimension)

        if model_lookup_key in self._OFFLINE_MODELS:
            logger.debug("Using hashed lexical embedder for embedding model %s", model_key)
            return _HashedLexicalEmbedder(dimension=dimension)

        if model_lookup_key == "fastembed" or model_lookup_key.startswith(self._FASTEMBED_PREFIX):
            return self._create_fastembed_embedder(model_key, model_lookup_key, dimension)

        if model_lookup_key in {"remote", "http", "api"}:
            return self._create_remote_embedder(dimension)

        model_name = (
            model_key[len(self._HF_PREFIX) :]
            if model_lookup_key.startswith(self._HF_PREFIX)
            else self._MODEL_MAP.get(model_lookup_key, model_key)
        )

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
    def _discover_onnx_model_in_dir(cls, raw_dir: str) -> str:
        directory = raw_dir.strip()
        if not directory:
            return ""
        from memplex.retrieval.onnx_bootstrap import discover_onnx_model_file

        found = discover_onnx_model_file(directory)
        return str(found) if found is not None else ""

    @classmethod
    def _resolve_local_onnx_model_path(
        cls,
        model_key: str,
        model_lookup_key: str,
    ) -> tuple[str, bool]:
        """Resolve a local ONNX model path from model string or environment."""
        for prefix in cls._LOCAL_ONNX_PREFIXES:
            if model_lookup_key.startswith(prefix):
                raw_target = model_key.split(":", 1)[1].strip()
                resolved = cls._discover_onnx_model_in_dir(raw_target) or raw_target
                return resolved, True

        env_model = os.getenv("MEMPLEX_LOCAL_ONNX_MODEL", "").strip()
        if env_model:
            env_model = cls._discover_onnx_model_in_dir(env_model) or env_model
        else:
            env_model = cls._discover_onnx_model_in_dir(os.getenv("MEMPLEX_LOCAL_ONNX_DIR", ""))

        if model_lookup_key in cls._LOCAL_ONNX_MODELS:
            return env_model, True

        if model_lookup_key == "default":
            if env_model:
                return env_model, False
            if not cls._auto_dense_disabled():
                cached_model = cls._discover_onnx_model_in_dir(
                    str(cls._DEFAULT_LOCAL_ONNX_CACHE_DIR)
                )
                if cached_model and (Path(cached_model).parent / "tokenizer.json").is_file():
                    return cached_model, False
            return "", False

        return "", False

    @staticmethod
    def _local_onnx_max_length() -> int:
        """Return local ONNX tokenizer max length from environment."""
        try:
            return int(os.getenv("MEMPLEX_LOCAL_ONNX_MAX_LENGTH", "256"))
        except ValueError:
            return 256
