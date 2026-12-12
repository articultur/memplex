"""Lazy in-memory embedding cache and cosine search for the lite backend.

The lite backend's semantic retrieval leg mirrors the postgres
tsvector + pgvector hybrid: documents are embedded once, cached by
content hash, and matched to the query embedding by cosine similarity.
Vectors live in memory by default. A private opt-in local ONNX snapshot
can avoid re-embedding after restarts, never acting as a source of truth. Swapping the
embedding model via a fresh ``set_embedder`` call drops the cache so
stale vectors from another model can never leak into rankings.

Cosine uses a bounded per-index NumPy matrix when available, with a
pure-Python fallback. PostgreSQL owns scale-out search via pgvector.
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass
from hashlib import sha1
from typing import Any

from memplex.storage.lite.vector_snapshot import VectorSnapshot

logger = logging.getLogger(__name__)

Vector = list[float]
_MAX_MATRIX_BYTES = 32 * 1024 * 1024


@dataclass
class _CosineCache:
    """One immutable numerical projection of a content-checked candidate set."""

    rows: dict[str, Vector] | None = None
    matrix: Any = None
    norms: Any = None

    def matches(self, items: list[tuple[str, Vector]]) -> bool:
        # Each cache miss replaces the vector object. Keeping the reference
        # prevents object-id reuse, and comparing IDs also checks row order.
        return self.rows is not None and len(items) == len(self.rows) and all(
            key == prior and vector is saved
            for (key, vector), (prior, saved) in zip(items, self.rows.items())
        )


def _batch_cosine(
    query: Vector, vectors: dict[str, Vector], cache: _CosineCache | None = None,
) -> list[tuple[str, float]]:
    """Cosine scores of one query against many vectors, matching _cosine."""
    try:
        import numpy as np  # pylint: disable=import-outside-toplevel
    except ImportError:  # pragma: no cover - numpy is a core extra
        return [
            (doc_id, _cosine(query, vector))
            for doc_id, vector in vectors.items()
            if len(vector) == len(query)
        ]
    dim = len(query)
    matching = [(doc_id, vector) for doc_id, vector in vectors.items() if len(vector) == dim]
    if not matching:
        return []
    if cache is not None and cache.matches(matching):
        matrix, doc_norms = cache.matrix, cache.norms
    else:
        matrix = np.asarray([vector for _, vector in matching], dtype=np.float64)
        doc_norms = np.sqrt((matrix * matrix).sum(axis=1))
        if cache is not None:
            if matrix.nbytes + doc_norms.nbytes <= _MAX_MATRIX_BYTES:
                cache.rows, cache.matrix, cache.norms = dict(matching), matrix, doc_norms
            else:
                cache.rows = cache.matrix = cache.norms = None
    query_array = np.asarray(query, dtype=np.float64)
    # Matrix-vector BLAS can change summation order with batch size. Keep
    # identical rows tied across small, packed and partially updated blocks.
    dots = np.einsum("ij,j->i", matrix, query_array)
    query_norm = float(np.sqrt((query_array * query_array).sum()))
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(
            (doc_norms > 0) & (query_norm > 0), dots / (doc_norms * query_norm), 0.0
        )
    sims = np.clip(sims, 0.0, 1.0)
    return [(doc_id, float(sim)) for (doc_id, _), sim in zip(matching, sims)]


def _cosine(a: Vector, b: Vector) -> float:
    """Cosine similarity of two equal-length vectors, clipped to [0, 1].

    Negative similarities (dissimilar text under some embedding models)
    clip to 0 so they never contribute to leg fusion; zero vectors score
    0 rather than dividing by ~0.
    """
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    similarity = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return max(0.0, similarity)


@dataclass(slots=True, eq=False)
class _Block:
    """Primary storage for one batch of vectors, with no parallel Python float lists."""

    matrix: Any
    norms: Any


@dataclass(slots=True)
class _Row:
    block: _Block
    index: int


def _restored_vectors(snapshot: VectorSnapshot, documents: list[tuple[str, str]]) -> list[_Row]:
    """Check all rows before accepting any of them. Limit temporary allocations."""
    raw = snapshot.load(documents)
    if raw is None:
        return []
    try:
        import numpy as np

        matrix = np.frombuffer(raw, dtype="<f8").reshape(len(documents), snapshot.dimension)
        vectors: list[_Row] = []
        for start in range(0, len(matrix), 1024):
            batch = matrix[start:start + 1024]
            if not np.isfinite(batch).all():
                return []
            block = _Block(batch, np.sqrt((batch * batch).sum(axis=1)))
            vectors.extend(_Row(block, i) for i in range(len(batch)))
        return vectors
    except (ImportError, ValueError, MemoryError):
        return []


def _stored_vector(row: Vector | _Row) -> Any:
    return row.block.matrix[row.index] if isinstance(row, _Row) else row


def _pack_batch(rows: list[Vector], dimension: int) -> list[Vector | _Row]:
    """Keep heterogeneous custom backends compatible with the scalar fallback."""
    if not rows or not dimension or any(len(vec) != dimension for vec in rows):
        if not all(all(map(math.isfinite, vector)) for vector in rows):
            raise ValueError("nonfinite vector in embedding batch")
        return list(rows)
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - optional in stripped runtime environments
        return _pack_batch(rows, 0)
    matrix = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("nonfinite vector in embedding batch")
    matrix.setflags(write=False)
    block = _Block(matrix, np.sqrt((matrix * matrix).sum(axis=1)))
    return [_Row(block, i) for i in range(len(rows))]


def _packed_scores(
    query: Vector, vectors: dict[str, Vector | _Row],
) -> list[tuple[str, float]]:
    """Score only current candidate positions, even for a subset of a cached block."""
    import numpy as np

    positions: dict[_Block, list[tuple[str, int]]] = {}
    plain: dict[str, Vector] = {}
    for key, vector in vectors.items():
        if isinstance(vector, _Row):
            if vector.block.matrix.shape[1] == len(query):
                positions.setdefault(vector.block, []).append((key, vector.index))
        else:
            plain[key] = vector
    scored = _batch_cosine(query, plain) if plain else []
    q = np.asarray(query, dtype=np.float64)
    norm = float(np.sqrt((q * q).sum()))
    for block, items in positions.items():
        if len(items) == len(block.norms):
            matrix, norms = block.matrix, block.norms
            ordered = False
        else:
            indices = [i for _, i in items]
            matrix, norms = block.matrix[indices], block.norms[indices]
            ordered = True
        dots = np.einsum("ij,j->i", matrix, q)
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = np.where((norms > 0) & (norm > 0), dots / (norms * norm), 0.0)
        values = np.clip(scores, 0.0, 1.0).tolist()
        scored.extend((key, values[pos if ordered else i]) for pos, (key, i) in enumerate(items))
    return scored


def _sparse_batch(encode: Any, texts: list[str]) -> list[dict[str, float]]:
    """Never let a partial or malformed response shift positions in the cache."""
    try:
        batch = encode(texts)
        if not batch or len(batch) != len(texts):
            return []
        if any(not isinstance(row, dict) or not all(map(math.isfinite, row.values())) for row in batch):
            return []
        return [dict(row) for row in batch]
    except Exception as exc:  # noqa: BLE001 - optional sparse backends must not break lexical retrieval
        logger.debug("sparse embedding failed: %s", exc)
        return []


class VectorSearchIndex:
    """Embedding cache plus cosine search over ``(id, text)`` documents.

    The index holds no document corpus: callers pass the candidate list
    per search (the store's authoritative in-memory nodes), and the cache
    avoids re-embedding unchanged texts across queries. Cache entries are
    keyed by document id and validated by the text's SHA-1, so edits
    re-embed while unchanged documents reuse their vector.
    """

    def __init__(self) -> None:
        self._embedder: Any | None = None
        # func_id -> (text sha1, vector)
        self._cache: dict[str, tuple[str, Vector | _Row]] = {}
        self._cosine_cache = _CosineCache()
        # func_id -> (text sha1, sparse weights) for the bge-m3 sparse leg
        self._sparse_cache: dict[str, tuple[str, dict[str, float]]] = {}

    @property
    def enabled(self) -> bool:
        """True when an embedder has been injected and is usable."""
        return self._embedder is not None

    @property
    def hashed_lexical(self) -> bool:
        """The default hash projection reuses features from the text search."""
        return getattr(self._embedder, "backend_kind", None) == "hashed_lexical"

    def set_embedder(self, embedder: Any) -> None:
        """Inject (or replace) the embedder and drop any cached vectors.

        Replacing the embedder invalidates the cache unconditionally:
        vectors from a previous model or dimension must never mix with
        the new one.
        """
        self._embedder = embedder
        self._cache = {}
        self._cosine_cache = _CosineCache()
        self._sparse_cache = {}

    def cached_vector(self, doc_id: str, text: str) -> Vector | None:
        """Return the cached vector for *doc_id* when *text* still hashes
        to the digest it was cached under.

        Read-only probe so callers that already hold the corpus
        projection text (the store's search legs) can attach existing
        vectors to results instead of re-embedding identical texts;
        a digest mismatch returns None and the caller's own fallback
        (re-embedding) stays authoritative.
        """
        cached = self._cache.get(doc_id)
        if cached is None:
            return None
        digest, vector = cached
        if digest != sha1(text.encode("utf-8")).hexdigest():
            return None
        if isinstance(vector, _Row):
            return vector.block.matrix[vector.index].tolist()
        return vector

    def search(
        self,
        documents: list[tuple[str, str]],
        query_text: str,
        top_k: int,
        *,
        snapshot: VectorSnapshot | None = None,
    ) -> list[tuple[str, float]]:
        """Return ``(id, cosine)`` pairs for *query_text*, best first.

        Missing or changed documents are embedded on demand (batched),
        so the first query on a fresh corpus pays the backfill once and
        later queries are cache-only. Equal scores tie-break by id for
        deterministic output. Embedder failures degrade to an empty leg
        (the caller's lexical results stand) instead of failing search.
        """
        if self._embedder is None or top_k <= 0 or not documents:
            return []

        query_vector = self._embed_query(query_text)
        if not query_vector or (getattr(self._embedder, "is_dense", False) and not any(query_vector)):
            return []

        large = len(documents) * (len(query_vector) + 1) * 8 > _MAX_MATRIX_BYTES
        vectors = self._vectors_for(documents, pack_dim=len(query_vector) if large else 0, snapshot=snapshot)
        if any(isinstance(v, _Row) for v in vectors.values()):
            ranked = _packed_scores(query_vector, vectors)
            return heapq.nsmallest(top_k, ranked, key=lambda item: (-item[1], item[0]))
        # Matrix scoring: a pure-Python per-document cosine walk is
        # O(corpus x dim) per query and dominates once the corpus reaches
        # the hundred-thousand-document class. numpy keeps the exact
        # _cosine semantics (clip to [0, 1], zero vectors score 0).
        scored = _batch_cosine(query_vector, vectors, self._cosine_cache)
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]

    def sparse_search(
        self,
        documents: list[tuple[str, str]],
        query_text: str,
        top_k: int,
    ) -> list[tuple[str, float]]:
        """Sparse leg: bge-m3 lexical-weight dot products for *query_text*.

        Returns [] whenever the sparse backend is unavailable (wrong
        model, FlagEmbedding missing, encode failure) - the caller's
        other legs stand, so the leg can never fail a query. Scores are
        raw shared-token weight sums, normalized per query for fusion
        comparability with the other legs.
        """
        if self._embedder is None or top_k <= 0 or not documents:
            return []
        embed_sparse = getattr(self._embedder, "embed_sparse_batch", None)
        if not callable(embed_sparse):
            return []
        projected = [(key, text, sha1(text.encode("utf-8")).hexdigest()) for key, text in documents]
        missing = [
            (key, text, digest) for key, text, digest in projected
            if key not in self._sparse_cache or self._sparse_cache[key][0] != digest
        ]
        if missing:
            batch = _sparse_batch(embed_sparse, [text for _, text, _ in missing])
            if not batch:
                return []
            for (doc_id, _, digest), weights in zip(missing, batch):
                self._sparse_cache[doc_id] = (digest, weights)
        query_batch = _sparse_batch(embed_sparse, [query_text])
        if not query_batch:
            return []
        query_weights = query_batch[0]
        if not query_weights:
            return []
        scored: list[tuple[str, float]] = []
        for doc_id, _, digest in projected:
            cached = self._sparse_cache.get(doc_id)
            if cached is None or cached[0] != digest:
                continue
            score = sum(
                w * cached[1].get(token, 0.0)
                for token, w in query_weights.items()
            )
            if score > 0.0 and math.isfinite(score):
                scored.append((doc_id, score))
        if not scored:
            return []
        top = max(s for _, s in scored)
        scored = [(doc_id, score / top) for doc_id, score in scored]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]

    # ── Internals ────────────────────────────────────────────────────

    def _embed_query(self, text: str) -> Vector:
        """Embed query text without mutating corpus-derived statistics.

        Uses ``embed_query`` when the embedder provides it (the TF-IDF
        backend needs the transform-only path) and falls back to
        ``embed`` otherwise.
        """
        embedder = self._embedder
        assert embedder is not None  # guarded by ``enabled`` / search()
        embed_query = getattr(embedder, "embed_query", None)
        try:
            vector = list(embed_query(text) if callable(embed_query) else embedder.embed(text))
            return vector if all(map(math.isfinite, vector)) else []
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("vector leg: query embedding failed: %s", exc)
            return []

    def _vectors_for(
        self, documents: list[tuple[str, str]], *, pack_dim: int = 0, snapshot: VectorSnapshot | None = None,
    ) -> dict[str, Vector | _Row]:
        """Validate text digests before reusing any row, including a packed one."""
        resolved: dict[str, Vector | _Row] = {}
        misses: list[tuple[str, str]] = []
        for doc_id, text in documents:
            digest = sha1(text.encode("utf-8")).hexdigest()
            cached = self._cache.get(doc_id)
            if cached is not None and cached[0] == digest:
                resolved[doc_id] = cached[1]
            else:
                misses.append((doc_id, text))

        if snapshot is not None and misses and len(misses) == len(documents):
            restored = _restored_vectors(snapshot, documents)
            if restored:
                for (doc_id, text), cached_row in zip(documents, restored, strict=True):
                    self._cache[doc_id] = (sha1(text.encode("utf-8")).hexdigest(), cached_row)
                    resolved[doc_id] = cached_row
                return resolved

        # Bound transient Python lists on the first scan. Previously the
        # cache retained those lists alongside a second giant dense array.
        size = min(1024, max(1, 512 * 1024 // pack_dim)) if pack_dim else max(len(misses), 1)
        for start in range(0, len(misses), size):
            chunk = misses[start:start + size]
            try:
                batch = self._embed_documents(chunk)
                if len(batch) != len(chunk):
                    raise ValueError("document embedding count mismatch")
                owned = _pack_batch([list(v) if v is not None else [] for v in batch], pack_dim)
            except Exception as exc:  # noqa: BLE001 - keep lexical results and retry failed batches on next read
                logger.debug("vector leg: document embedding failed: %s", exc)
                return {}
            for (doc_id, text), vector in zip(chunk, owned, strict=True):
                if not vector:
                    continue
                digest = sha1(text.encode("utf-8")).hexdigest()
                self._cache[doc_id] = (digest, vector)
                resolved[doc_id] = vector
        if snapshot is not None and misses and len(resolved) == len(documents):
            snapshot.save(documents, (_stored_vector(resolved[doc_id]) for doc_id, _ in documents))
        return resolved

    def _embed_documents(self, misses: list[tuple[str, str]]) -> list[Vector]:
        # Batch the backfill: one forward pass per batch instead of one
        # per document — on CPU-bound semantic models (bge-m3) this is
        # the difference between minutes and hours on a 500-document
        # haystack. Falls back to per-document when the backend does
        # not expose batch encoding.
        # Query-time backfill must be transform-only on stats-carrying
        # backends (TF-IDF); encode_batch there would drift corpus
        # statistics with every newly seeded document.
        # Duck-typed batch resolution: the service-level wrapper names
        # it ``embed_query_batch`` while raw embedder backends name it
        # ``encode_query_batch``. Both honor the transform-only
        # contract (stats-carrying backends never mutate corpus
        # statistics); when neither exists the per-document fallback
        # below stays correct, merely slower.
        embed_docs = getattr(self._embedder, "embed_documents", None)
        if callable(embed_docs):
            texts = [text for _, text in misses]
            logger.info("vector backfill: embedding %d documents", len(misses))
            embedded = embed_docs(texts)
        elif getattr(self._embedder, "is_dense", False) and callable(
            getattr(self._embedder, "encode_batch", None)
        ):
            texts = [text for _, text in misses]
            logger.info("vector backfill: embedding %d documents", len(misses))
            embedded = self._embedder.encode_batch(texts)
        else:
            embed_query_batch = getattr(self._embedder, "encode_query_batch", None) or getattr(
                self._embedder, "embed_query_batch", None
            )
            if callable(embed_query_batch):
                texts = [text for _, text in misses]
                logger.info("vector backfill: embedding %d documents", len(misses))
                embedded = embed_query_batch(texts)
            else:
                embedded = [self._embed_transform_only(text) for _, text in misses]
        return embedded

    def _embed_transform_only(self, text: str) -> Vector:
        """Embed one document without mutating embedder corpus statistics or adding query prefixes."""
        embedder = self._embedder
        assert embedder is not None
        embed_doc = getattr(embedder, "embed_document", None)
        try:
            if callable(embed_doc):
                return list(embed_doc(text))
            if getattr(embedder, "is_dense", False):
                encode_fn = getattr(embedder, "embed", None) or getattr(embedder, "encode", None)
                if callable(encode_fn):
                    return list(encode_fn(text))
            embed_query = getattr(embedder, "embed_query", None)
            if callable(embed_query):
                return list(embed_query(text))
            return list(embedder.embed(text))
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("vector leg: document embedding failed: %s", exc)
            return []
