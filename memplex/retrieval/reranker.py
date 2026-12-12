"""Reranker -- multi-dimensional result re-ranking + optional CrossEncoder.

Two-stage retrieval architecture::

    Stage 1 (bi-encoder, fast):
        Reranker scores candidates across 6 dimensions and returns top-K.

    Stage 2 (cross-encoder, precise, optional):
        CrossEncoderReranker re-scores the top-K with a jointly-encoded model
        for significantly higher accuracy on ambiguous queries.

Usage::

    reranker = Reranker(embedding_service)
    ranked = reranker.rerank("query text", search_results, top_k=10)

    # Optional stage 2
    cross = CrossEncoderReranker(enabled=True)
    ranked = cross.rerank("query text", ranked)
"""

from __future__ import annotations

import logging
import math
import re
from datetime import UTC, datetime, timezone


def _ensure_aware(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


def _recency_timestamp(value: datetime | str | None) -> float:
    """Coerce an updated_at value into a comparable epoch-second float.

    Returns 0.0 for missing/unparseable values so they sort as oldest in
    recency tie-breaks.
    """
    if value is None:
        return 0.0
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except (ValueError, TypeError):
            return 0.0
    try:
        return _ensure_aware(value).timestamp()
    except (OverflowError, OSError, ValueError):
        return 0.0


from typing import TYPE_CHECKING, Any, ClassVar, Optional

from memplex.config import RerankerConfig
from memplex.intent import (
    is_counting_query,
    is_multi_session_query,
    is_preference_query,
    is_procedural_query,
)
from memplex.models import SearchResult, SourceType
from memplex.retrieval.bm25 import _filter_query_terms, _tokenize_search_text, lexical_hash_weight
from memplex.retrieval.embedding import EmbeddingService, Vector
from memplex.retrieval.session_evidence import asks_about_user, starts_with_user_turn

if TYPE_CHECKING:
    from memplex.models import Function
    from memplex.storage.base import MemoryStore

_PROCEDURAL_CONTENT_RE = re.compile(
    r"(?:^|\n)\s*1[.)][^\n]*(?:\n[^\n]*){0,2}\n\s*2[.)]"
    r"|`[^`\n]{2,80}`"
    r"|\b(?:workaround|root cause|steps?:|fix(?:ed)? by|runbook)\b"
    r"|解决方案|排查步骤|修复方法|绕过方案",
    re.IGNORECASE,
)


_PREFERENCE_CONTENT_RE = re.compile(
    r"\b(?:prefer(?:s|red)?|favou?rite|love[sd]?|enjoy(?:s|ed)?|i\s+(?:always|usually|like\s+to)|"
    r"my\s+(?:current|go-to|setup))\b"
    r"|偏好|喜欢|最爱|常用|习惯",
    re.IGNORECASE,
)


def _preference_boost(result: SearchResult, node: Any) -> float:
    """Return a relevance-scaled boost for preference evidence on recommendation queries."""
    if result.relevance_score < 0.35:
        return 0.0
    scale = min(1.0, result.relevance_score)
    if node is not None and type(node).__name__ == "Preference":
        return 0.06 * scale
    if result.summary and _PREFERENCE_CONTENT_RE.search(result.summary):
        return 0.03 * scale
    return 0.0


def _entity_hub_boost(result: SearchResult, node: Any) -> float:
    """Return a relevance-scaled boost for synthesized cross-session entity hubs."""
    if result.relevance_score < 0.25:
        return 0.0
    if result.domain == "entity-hub":
        return 0.08 * min(1.0, result.relevance_score)
    ns = getattr(node, "namespace", None) if node is not None else None
    if isinstance(ns, dict) and ns.get("entity_hub"):
        return 0.08 * min(1.0, result.relevance_score)
    return 0.0


def _procedural_boost(result: SearchResult, node: Any) -> float:
    """Return a bounded relevance boost for procedural or troubleshooting evidence."""
    if result.relevance_score <= 0.0 or type(node).__name__ == "Preference":
        return 0.0
    if node is not None:
        actions = getattr(node, "action", None)
        if isinstance(actions, (list, tuple)) and actions:
            return 0.08
        if getattr(node, "obs_type", None) == "bugfix":
            return 0.08
    if result.source_type in {SourceType.CODE, SourceType.REQUIREMENT}:
        return 0.08
    if result.summary and _PROCEDURAL_CONTENT_RE.search(result.summary):
        return 0.08
    return 0.0

logger = logging.getLogger(__name__)


# ── Helper ────────────────────────────────────────────────────────────


def cosine_similarity(a: Vector, b: Vector) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    return dot / (norm_a * norm_b + 1e-8)


# ── 6-dimensional Reranker ────────────────────────────────────────────


_EXACT_LOOKUP = re.compile(r'[\x60"_/\\]|[a-zA-Z]\d|\w[.:]\w|\w\(\)|[a-z][A-Z]')


_DEFAULT_WEIGHTS = RerankerConfig().weights


def _semantic_transfer(query: str, results: list[SearchResult], weights: dict[str, float]) -> float:
    """Calibrate the default hybrid weights when no candidate covers the query.

    Relative-max fusion can assign 1.0 to a single incidental word. Scale
    that signal by squared best term coverage and transfer only the residual
    to dense cosine. Preserve custom weights, identifier searches, and raw
    relevance penalties in any pool containing lower-trust sources.
    """
    if weights != _DEFAULT_WEIGHTS or _EXACT_LOOKUP.search(query) or any(hit.trust_tier < 3 for hit in results):
        return 0.0
    terms = set(_filter_query_terms(_tokenize_search_text(query)))
    if len(terms) < 3:
        return 0.0
    best = 0
    for hit in results:
        words = _tokenize_search_text(f"{hit.name} {hit.summary[:2000]}")
        best = max(best, len(terms.intersection(words)))
        if best == len(terms):
            return 0.0
    return weights["raw_relevance"] * (1.0 - (best / len(terms)) ** 2)


class Reranker:
    """Multi-path retrieval result re-ranker.

    Scoring dimensions and default weights::

        raw_relevance       0.25  -- original score from each retrieval path
        semantic_similarity 0.30  -- cosine(query_vec, result_vec)
        recency_decay       0.15  -- exponential decay (~0.61 at 30 days)
        source_authority    0.10  -- requirement > meeting > code > wiki
        frequency           0.10  -- log-scaled access count * recency
        confidence          0.10  -- extraction-quality score persisted on the
                                     node (clamped [0, 1], neutral 0.5 if absent)

    Parameters
    ----------
    embedding_service:
        Provides ``embed()`` for computing semantic similarity.
    weights:
        Optional custom dimension weights (must sum to ~1.0).
    storage:
        Optional :class:`MemoryStore` for reading *access_count*.
    """

    _SOURCE_WEIGHTS: ClassVar[dict[SourceType, float]] = {        SourceType.REQUIREMENT: 1.0,
        SourceType.MEETING: 0.8,
        SourceType.CODE: 0.6,
        SourceType.WIKI: 0.4,
    }

    def __init__(
        self,
        embedding_service: EmbeddingService,
        weights: dict[str, float] | None = None,
        storage: MemoryStore | None = None,
        recency_halflife_days: float = 60.0,
    ) -> None:
        self.embedder = embedding_service
        self.storage = storage
        self.weights = weights or _DEFAULT_WEIGHTS.copy()
        # Exponential recency half-life in days (Mnemosyne-style knob):
        # score = exp(-days_since_update / halflife).
        self.recency_halflife_days = max(1e-6, float(recency_halflife_days))

    # ── Public API ──────────────────────────────────────────────────

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int = 10,
        query_vector: Vector | None = None,
    ) -> list[SearchResult]:
        """Re-rank *results* using the 6-dimensional scoring model.

        Parameters
        ----------
        query:
            Original query text.
        results:
            Candidate results from multi-path retrieval.
        top_k:
            Maximum number of results to return.
        query_vector:
            Pre-computed query embedding (avoids re-embedding).
        """
        if not results:
            return []

        # All time-dependent scores in this invocation share one reference.
        reference_time = datetime.now(UTC)
        procedural_query = is_procedural_query(query)
        preference_query = is_preference_query(query)
        hub_query = is_counting_query(query) or is_multi_session_query(query)
        user_query = asks_about_user(query)

        if query_vector is None:
            query_vector = self._embed_query_text(query)

        # Pre-load all candidate nodes in one batch (avoiding N+1 storage calls).
        node_map: dict[str, Any] = self._hydrate_nodes(results)

        scored: list[tuple[float, float, SearchResult]] = []
        transfer = 0.0
        if getattr(self.embedder, "is_dense", False) is True and any(query_vector):
            transfer = _semantic_transfer(query, results, self.weights)
        elif self.weights == _DEFAULT_WEIGHTS and getattr(self.embedder, "backend_kind", None) == "hashed_lexical":
            share = lexical_hash_weight(hit.domain for hit in results)
            transfer = (share - 1.0) * self.weights["semantic_similarity"]

        for r in results:
            # 1. Raw relevance from the retrieval path
            raw_score = r.relevance_score

            # 2. Semantic similarity (reuse vector_cache when available)
            if r.vector_cache is not None:
                result_vector = r.vector_cache
            else:
                result_vector = self._embed_document_text(r.summary)
            semantic_score = cosine_similarity(query_vector, result_vector)

            # Resolve hydrated node early so recency can fall back to node.updated_at
            # when SearchResult projection omits timestamps (e.g. PG RRF hits).
            func = node_map.get(r.func_id)
            effective_updated_at = (
                r.updated_at
                if r.updated_at is not None
                else (getattr(func, "updated_at", None) if func is not None else None)
            )

            # 3. Recency decay
            recency_score = self._recency_decay(effective_updated_at, reference_time)

            # 4. Source authority
            source_weight = self._source_weight(r.source_type)

            # 5. Frequency (access count * recency of last access)
            frequency_score = self._frequency_score(func, reference_time) if func else 0.5

            # 6. Confidence: extraction-quality score persisted on the node
            #    (Hindsight-style per-memory belief strength).
            confidence_score = self._confidence_score(func)

            # Weighted sum
            final_score = (
                raw_score * (self.weights["raw_relevance"] - transfer)
                + semantic_score * (self.weights["semantic_similarity"] + transfer)
                + recency_score * self.weights["recency_decay"]
                + source_weight * self.weights["source_authority"]
                + frequency_score * self.weights["frequency"]
                + confidence_score * self.weights.get("confidence", 0.0)
            )
            if procedural_query:
                final_score += _procedural_boost(r, func)
            if preference_query:
                final_score += _preference_boost(r, func)
            if hub_query:
                final_score += _entity_hub_boost(r, func)
            if user_query and r.relevance_score >= 0.35 and starts_with_user_turn(r.summary or ""):
                final_score += 0.03 * min(1.0, r.relevance_score)

            scored.append((final_score, _recency_timestamp(effective_updated_at), r))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [r for _, _, r in scored[:top_k]]

    def _hydrate_nodes(self, results: list[SearchResult]) -> dict[str, Any]:
        """Batch-load candidate nodes across Functions and typed/raw collections."""
        if self.storage is None:
            return {}
        unique_ids = list(dict.fromkeys(r.func_id for r in results))
        node_map: dict[str, Any] = {}
        read_nodes = getattr(self.storage, "read_context_nodes", None)
        if (
            callable(read_nodes)
            and getattr(self.storage, "_commit_defer_depth", 0) == 0
            and "get" not in getattr(self.storage, "__dict__", {})
        ):
            try:
                loaded = read_nodes(unique_ids)
                if isinstance(loaded, dict):
                    return {k: v for k, v in loaded.items() if v is not None and not isinstance(v, dict)}
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("rerank: batch read_context_nodes failed (%s); falling back", exc)
        get_many = getattr(self.storage, "get_many", None)
        if callable(get_many):
            try:
                node_map = {k: v for k, v in get_many(unique_ids).items() if v is not None}
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("rerank: batch get_many failed (%s); falling back", exc)
                node_map = {}
        for missing_id in unique_ids:
            if missing_id not in node_map:
                try:
                    node = self.storage.get(missing_id)
                    if node is not None:
                        node_map[missing_id] = node
                except Exception as exc:  # noqa: BLE001 - logged degradation path
                    logger.debug("rerank: storage.get failed for %s: %s", missing_id, exc)
        return node_map

    # ── Dimension scorers ───────────────────────────────────────────

    def _embed_query_text(self, text: str) -> Vector:
        """Embed query-time text without polluting TF-IDF corpus statistics.

        Uses ``embed_query`` when the embedding service provides it (TF-IDF
        backend or asymmetric query prefix), otherwise falls back to ``embed``.
        """
        embed_query = getattr(self.embedder, "embed_query", None)
        if callable(embed_query):
            return embed_query(text)
        return self.embedder.embed(text)

    def _embed_document_text(self, text: str) -> Vector:
        """Embed a document summary without mutating TF-IDF stats or adding query prefixes."""
        embed_doc = getattr(self.embedder, "embed_document", None)
        if callable(embed_doc):
            return embed_doc(text)
        if getattr(self.embedder, "is_dense", False):
            return self.embedder.embed(text)
        return self._embed_query_text(text)

    def _recency_decay(
        self, updated_at: datetime | None | str, reference_time: datetime | None = None
    ) -> float:
        """Exponential time decay, range (0, 1], 0.5 at ``halflife * ln 2`` days.

        ``score = exp(-days_since_update / halflife)`` where the half-life is
        configurable (``reranker.recency_halflife_days``, default 60 →
        ~0.61 at 30 days).
        """
        if updated_at is None:
            return 0.5
        # Handle both datetime objects and ISO strings
        if isinstance(updated_at, str):
            try:
                updated_at = datetime.fromisoformat(updated_at)
            except (ValueError, TypeError):
                return 0.5
        if reference_time is None:
            reference_time = datetime.now(UTC)
        days_since = max(
            0.0,
            (reference_time - _ensure_aware(updated_at)).total_seconds() / 86400.0,
        )
        return min(1.0, math.exp(-days_since / self.recency_halflife_days))

    @staticmethod
    def _confidence_score(func: Function | None) -> float:
        """Extraction-quality confidence persisted on the node, clamped [0, 1].

        Falls back to a neutral 0.5 when the node (or its confidence field)
        is unavailable, so the dimension never dominates by absence.
        """
        confidence = getattr(func, "confidence", None)
        if confidence is None:
            return 0.5
        try:
            value = float(confidence)
        except (TypeError, ValueError):
            return 0.5
        if value != value:  # noqa: PLR0124 - NaN guard
            return 0.5
        return min(1.0, max(0.0, value))

    def _source_weight(self, source_type: SourceType) -> float:
        """Authority weight by source type.

        requirement=1.0 > meeting=0.8 > code=0.6 > wiki=0.4.
        """
        return self._SOURCE_WEIGHTS.get(source_type, 0.5)

    @staticmethod
    def _frequency_score(func: Function, reference_time: datetime | None = None) -> float:
        """Access-frequency score combining count and recency.

        ``freq = log(1+count) / log(1+100)`` normalised to [0, 1].
        Combined with a last-access recency factor: 60% freq + 40% recency.

        A node with no access evidence (count 0, never accessed) scores
        the neutral 0.5 -- the same absence convention as
        :meth:`_confidence_score` -- so the dimension cannot dominate by
        absence. Without it, one earlier retrieval anywhere in history
        swings the score by ~0.4, a rich-get-richer prior that punishes
        never-recalled memories.
        """
        access_count = getattr(func, "access_count", 0)
        last_accessed = getattr(func, "last_accessed_at", None)
        if not access_count and last_accessed is None:
            return 0.5

        # Frequency factor: log-scaled, normalised
        freq = math.log1p(access_count) / math.log1p(100)

        # Recency of last access
        if last_accessed is not None:
            if isinstance(last_accessed, str):
                try:
                    last_accessed = datetime.fromisoformat(last_accessed)
                except (ValueError, TypeError):
                    last_accessed = None
            if last_accessed is not None:
                if reference_time is None:
                    reference_time = datetime.now(UTC)
                days = max(0, (reference_time - _ensure_aware(last_accessed)).days)
                recency = min(1.0, math.exp(-days / 60))
            else:
                recency = 0.3
        else:
            recency = 0.3

        return freq * 0.6 + recency * 0.4


# ── CrossEncoderReranker (stage 2) ────────────────────────────────────


class CrossEncoderReranker:
    """Cross-encoder precision re-ranker (stage 2 of two-stage retrieval).

    Uses a jointly-encoded model (e.g. BGE-reranker-v2-m3) for significantly
    higher accuracy than bi-encoder cosine similarity.  Only runs on the
    top-K candidates from the bi-encoder stage, so latency impact is minimal.

    The model is **lazily loaded** on first use to avoid blocking startup.

    Parameters
    ----------
    model_name:
        HuggingFace model identifier.
    enabled:
        Master switch.  When *False*, :meth:`rerank` returns input unchanged.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        enabled: bool = False,
    ) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self._model = None  # lazy-loaded

    def _load_model(self) -> None:
        """Load the cross-encoder model on first call."""
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
            logger.info("CrossEncoder loaded: %s", self.model_name)
        except ImportError:
            logger.warning(
                "CrossEncoder unavailable (pip install sentence-transformers); "
                "skipping precision re-ranking"
            )
            self.enabled = False
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.warning("Failed to load CrossEncoder %s: %s", self.model_name, exc)
            self.enabled = False

    # ── Public API ──────────────────────────────────────────────────

    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        """Re-score *results* with the cross-encoder.

        Returns results sorted by cross-encoder score (descending).
        When the model is unavailable or disabled, returns input unchanged.
        """
        if not self.enabled or not results:
            return results

        self._load_model()
        if self._model is None:
            return results

        pairs = [(query, r.summary) for r in results]
        scores = self._model.predict(pairs)
        for r, score in zip(results, scores):
            r.relevance_score = float(score)

        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results
