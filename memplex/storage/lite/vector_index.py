"""Lazy in-memory embedding cache and cosine search for the lite backend.

The lite backend's semantic retrieval leg mirrors the postgres
tsvector + pgvector hybrid: documents are embedded once, cached by
content hash, and matched to the query embedding by cosine similarity.
Vectors live in memory only -- like the FTS5 sidecar this is an
acceleration cache over the authoritative JSON pair, rebuilt lazily
(and re-embedded) after restarts, never a source of truth. Swapping the
embedding model via a fresh ``set_embedder`` call drops the cache so
stale vectors from another model can never leak into rankings.

Cosine is computed in pure Python on purpose: the store module is pinned
in the mypy gate while numpy's stubs are excluded there (see the
``[tool.mypy]`` notes in pyproject), and corpora on the lite backend are
dev-scale by its documented boundary -- the postgres backend owns
scale-out vector search via pgvector.
"""

from __future__ import annotations

import logging
import math
from hashlib import sha1
from typing import Any

logger = logging.getLogger(__name__)

Vector = list[float]


def _batch_cosine(query: Vector, vectors: dict[str, Vector]) -> list[tuple[str, float]]:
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
    matrix = np.fromiter(
        (value for _, vector in matching for value in vector),
        dtype=np.float64,
        count=len(matching) * dim,
    ).reshape(len(matching), dim)
    query_array = np.asarray(query, dtype=np.float64)
    dots = matrix @ query_array
    doc_norms = np.sqrt((matrix * matrix).sum(axis=1))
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
        self._cache: dict[str, tuple[str, Vector]] = {}
        # func_id -> (text sha1, sparse weights) for the bge-m3 sparse leg
        self._sparse_cache: dict[str, tuple[str, dict[str, float]]] = {}

    @property
    def enabled(self) -> bool:
        """True when an embedder has been injected and is usable."""
        return self._embedder is not None

    def set_embedder(self, embedder: Any) -> None:
        """Inject (or replace) the embedder and drop any cached vectors.

        Replacing the embedder invalidates the cache unconditionally:
        vectors from a previous model or dimension must never mix with
        the new one.
        """
        self._embedder = embedder
        self._cache = {}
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
        return vector

    def search(
        self,
        documents: list[tuple[str, str]],
        query_text: str,
        top_k: int,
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
        if not query_vector:
            return []

        vectors = self._vectors_for(documents)
        # Matrix scoring: a pure-Python per-document cosine walk is
        # O(corpus x dim) per query and dominates once the corpus reaches
        # the hundred-thousand-document class. numpy keeps the exact
        # _cosine semantics (clip to [0, 1], zero vectors score 0).
        scored = _batch_cosine(query_vector, vectors)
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
        missing = [
            (doc_id, text)
            for doc_id, text in documents
            if doc_id not in self._sparse_cache
        ]
        if missing:
            batch = embed_sparse([text for _, text in missing])
            if batch is None or len(batch) != len(missing):
                return []
            for (doc_id, text), weights in zip(missing, batch):
                digest = sha1(text.encode("utf-8")).hexdigest()
                self._sparse_cache[doc_id] = (digest, weights)
        query_batch = embed_sparse([query_text])
        if not query_batch:
            return []
        query_weights = query_batch[0]
        if not query_weights:
            return []
        scored: list[tuple[str, float]] = []
        for doc_id, text in documents:
            digest = sha1(text.encode("utf-8")).hexdigest()
            cached = self._sparse_cache.get(doc_id)
            if cached is None or cached[0] != digest:
                continue
            score = sum(
                w * cached[1].get(token, 0.0)
                for token, w in query_weights.items()
            )
            if score > 0.0:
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
            if callable(embed_query):
                return list(embed_query(text))
            return list(embedder.embed(text))
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("vector leg: query embedding failed: %s", exc)
            return []

    def _vectors_for(self, documents: list[tuple[str, str]]) -> dict[str, Vector]:
        """Resolve vectors for all documents, embedding misses on demand.

        Document embedding goes through the transform-only ``embed_query``
        path on backends that distinguish the two: query-time backfill
        must never mutate embedder corpus statistics (the TF-IDF backend
        pins this contract), and stateless semantic models treat both
        paths identically.
        """
        resolved: dict[str, Vector] = {}
        misses: list[tuple[str, str]] = []
        for doc_id, text in documents:
            digest = sha1(text.encode("utf-8")).hexdigest()
            cached = self._cache.get(doc_id)
            if cached is not None and cached[0] == digest:
                resolved[doc_id] = cached[1]
            else:
                misses.append((doc_id, text))

        if misses:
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
            for (doc_id, text), vector in zip(misses, embedded):
                if not vector:
                    continue
                digest = sha1(text.encode("utf-8")).hexdigest()
                self._cache[doc_id] = (digest, vector)
                resolved[doc_id] = vector
        return resolved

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
