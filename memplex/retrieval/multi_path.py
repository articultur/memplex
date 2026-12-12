"""MultiPathRetriever -- parallel multi-path memory retrieval.

Runs the three retrieval paths used by :class:`MemplexService.query` and
merges their results:

1. ``rag_search``    -- vector + FTS hybrid with FTS fallback.
2. ``wiki_search``   -- dual-index search over compiled wiki pages when a
   wiki searcher is injected, otherwise FTS passthrough.
3. ``graph_search``  -- vector-seeded 1-hop graph traversal.

Each path only requires a :class:`MemoryStore`-like object (an optional
:class:`EmbeddingService` may be added to pre-fill result vectors), so the
retriever is unit-testable with a stub store.

Usage::

    from memplex.retrieval.multi_path import MultiPathRetriever

    retriever = MultiPathRetriever(store)
    rag_hits = retriever.rag_search("login function", top_k=10)
    merged = MultiPathRetriever.merge_multi_path([rag_hits, wiki_hits])
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from itertools import islice
from typing import TYPE_CHECKING, Any, Optional

from memplex.models import SearchResult

if TYPE_CHECKING:
    from memplex.retrieval.embedding import EmbeddingService, Vector
    from memplex.storage.base import MemoryStore

logger = logging.getLogger(__name__)

# Relation-type edges traversed by ``graph_search`` (mirrors the strong
# relationship types used for community detection in ``memplex.wiki``).
_RELATION_EDGE_TYPES = ["REFERENCES", "DEPENDS_ON", "IMPLEMENTS", "ASSOCIATED_WITH"]
_PPR_EDGE_WEIGHTS: dict[str, float] = {
    "DEPENDS_ON": 1.0,
    "IMPLEMENTS": 1.0,
    "REFERENCES": 0.9,
    "SEMANTIC_SIMILAR": 0.7,
    "ASSOCIATED_WITH": 0.45,
}
_PPR_DAMPING = 0.85
_PPR_ITERATIONS = 8
_PPR_MAX_SUBGRAPH_NODES = 64


def paragraph_matches_namespace(
    row: dict, filters: list[dict[str, str | None]],
) -> bool:
    namespace = row.get("namespace")
    if not isinstance(namespace, dict) or not namespace:
        return False
    projection = dict(namespace)
    owner = row.get("owner_subject_id") or row.get("owner_subject")
    projection.setdefault("memplex_user_id", owner)
    projection.setdefault("memplex_subject_id", owner)
    if row.get("workspace_id"):
        projection.setdefault("memplex_workspace_id", row["workspace_id"])
    return any(all(projection.get(key) == value for key, value in branch.items()) for branch in filters)


class MultiPathRetriever:
    """Run the three retrieval paths and merge their results.

    Parameters
    ----------
    store:
        A :class:`MemoryStore`-like object providing ``vector_search``,
        ``fts_search``, ``get_neighbors``, and ``get`` (optionally a bulk
        ``get_many``). The retriever holds no other required collaborator,
        which keeps it straightforward to test in isolation.
    embedding_service:
        Optional :class:`EmbeddingService`. When given, each hit's
        ``vector_cache`` is pre-filled with the hit's own embedding so the
        downstream Reranker can skip re-embedding.
    wiki_searcher:
        Optional duck-typed wiki searcher exposing ``search(text, top_k)``
        and returning :class:`SearchResult` objects (e.g.
        :class:`memplex.wiki.search.DualIndexSearch`).  When given,
        :meth:`wiki_search` runs a real dual-index (FTS + vector) search
        over compiled wiki pages; without it the path passes through to
        ``store.fts_search``.
    """

    def __init__(
        self,
        store: MemoryStore,
        embedding_service: EmbeddingService | None = None,
        wiki_searcher: object | None = None,
    ) -> None:
        self._store = store
        self._embedding_service = embedding_service
        self._wiki_searcher = wiki_searcher

    # ── Retrieval paths ──────────────────────────────────────────────

    def rag_search(
        self,
        text: str,
        top_k: int,
        query_vector: Vector | None = None,
    ) -> list[SearchResult]:
        """RAG vector + FTS hybrid search with FTS fallback.

        Pre-fills ``vector_cache`` on each hit with the hit's OWN embedding
        (when an embedding service is configured) so the downstream Reranker
        can compute a genuine query-vs-result cosine similarity.  The
        *query_vector* parameter is retained for call-site compatibility and
        no longer stored on results -- storing it made the semantic
        dimension a constant ``cos(q, q) == 1.0``.
        """
        results = self._store.vector_search(text, top_k)
        # FTS fallback when vector search returns nothing
        if not results:
            results = self._store.fts_search(text, top_k)
        # Pre-fill vector_cache with each hit's own vector for Reranker reuse
        self._prefill_result_vectors(results)
        return results

    def wiki_search(self, text: str, top_k: int) -> list[SearchResult]:
        """Wiki layer: search over compiled wiki pages.

        When a ``wiki_searcher`` was injected (e.g.
        :class:`memplex.wiki.search.DualIndexSearch`), runs its real
        dual-index (FTS + vector, RRF-merged) search and returns the
        mapped :class:`SearchResult` hits.  Otherwise falls back to
        ``store.fts_search``.
        """
        if self._wiki_searcher is not None:
            try:
                search = getattr(self._wiki_searcher, "search", None)
                if callable(search):
                    wiki_hits = list(search(text, top_k))
                    if wiki_hits:
                        return wiki_hits
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("wiki_search: searcher failed, falling back to FTS: %s", exc)
        return self._store.fts_search(text, top_k)

    @staticmethod
    def _neighbor_summary(neighbor: Any) -> str:
        """Build neighbor summary, appending first trigger/action cue when richer."""
        name = str(getattr(neighbor, "name", "") or "")
        for field_name in ("trigger", "action"):
            items = getattr(neighbor, field_name, None)
            if isinstance(items, (list, tuple)) and items:
                desc = getattr(items[0], "desc", None)
                if isinstance(desc, str) and desc.strip():
                    clean = desc.strip()
                    if clean != name:
                        return (f"{name}: {clean}" if name else clean)[:240]
        return name

    @staticmethod
    def _safe_trust_tier(node: Any) -> int:
        raw = getattr(node, "trust_tier", 3)
        if raw is None or isinstance(raw, bool):
            return 3
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 3

    @classmethod
    def _neighbor_search_result(cls, neighbor: Any, pos: int) -> SearchResult:
        created = neighbor.created_at
        updated = neighbor.updated_at
        return SearchResult(
            func_id=neighbor.id,
            name=neighbor.name,
            domain=neighbor.domain or "",
            relevance_score=round(max(0.25, 0.50 * (0.90 ** pos)), 6),
            summary=cls._neighbor_summary(neighbor),
            trust_tier=cls._safe_trust_tier(neighbor),
            created_at=(
                datetime.fromisoformat(created)
                if isinstance(created, str) and created
                else created
            ),
            updated_at=(
                datetime.fromisoformat(updated)
                if isinstance(updated, str) and updated
                else updated
            ),
            origin=neighbor.origin_session or "",
        )

    def _fetch_seed_neighbors(self, seed_id: str, max_hops: int, quota: int) -> list[Any]:
        """Execute one bounded neighbor fetch for *seed_id*."""
        try:
            try:
                return list(
                    self._store.get_neighbors(
                        seed_id,
                        edge_types=_RELATION_EDGE_TYPES,
                        max_hops=max_hops,
                        limit=quota,
                    )
                )
            except TypeError:
                # A legacy store may omit edge_types, but it must still
                # accept the hard ``limit``. Never fall back to an
                # unbounded neighbour read.
                return list(
                    self._store.get_neighbors(
                        seed_id,
                        max_hops=max_hops,
                        limit=quota,
                    )
                )
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("graph_search: get_neighbors failed for %s: %s", seed_id, exc)
            return []

    def _fetch_subgraph_edges(self, node_ids: list[str]) -> list[Any]:
        """Fetch bounded induced-subgraph edges for PPR scoring when supported."""
        if not node_ids or len(node_ids) > _PPR_MAX_SUBGRAPH_NODES:
            return []
        get_graph = getattr(self._store, "get_graph", None)
        if not callable(get_graph):
            return []
        try:
            graph_data = get_graph(node_ids)
        except Exception as exc:  # noqa: BLE001 - degrades to seed-convergence scoring
            logger.debug("graph_search: get_graph failed, skipping PPR: %s", exc)
            return []
        edges = getattr(graph_data, "edges", None)
        return list(edges) if isinstance(edges, (list, tuple)) else []

    @staticmethod
    def _compute_bounded_ppr(
        unique_seeds: list[SearchResult],
        candidate_ids: set[str],
        edges: list[Any],
    ) -> dict[str, float]:
        """Run bounded Personalized PageRank over the local seed+neighbor subgraph."""
        nodes = {s.func_id for s in unique_seeds} | candidate_ids
        if not edges or not candidate_ids:
            return {}
        adj: dict[str, dict[str, float]] = {nid: {} for nid in nodes}
        edge_count = 0
        for edge in edges:
            src = str(getattr(edge, "source", "") or "")
            dst = str(getattr(edge, "target", "") or "")
            if src == dst or src not in nodes or dst not in nodes:
                continue
            raw_etype = getattr(edge, "edge_type", None)
            etype = str(getattr(raw_etype, "value", raw_etype) or "")
            type_weight = _PPR_EDGE_WEIGHTS.get(etype)
            if type_weight is None:
                continue
            raw_weight = getattr(edge, "weight", 1.0)
            try:
                parsed_weight = float(raw_weight)
                edge_weight = max(0.05, parsed_weight) if math.isfinite(parsed_weight) else 1.0
            except (TypeError, ValueError):
                edge_weight = 1.0
            weight = type_weight * edge_weight
            adj[src][dst] = max(adj[src].get(dst, 0.0), weight)
            adj[dst][src] = max(adj[dst].get(src, 0.0), weight)
            edge_count += 1
        if edge_count == 0:
            return {}

        seed_weights = {
            s.func_id: max(0.1, float(s.relevance_score or 0.1)) for s in unique_seeds
        }
        total_seed = sum(seed_weights.values()) or 1.0
        restart = {nid: seed_weights.get(nid, 0.0) / total_seed for nid in nodes}
        scores = dict(restart)
        deg = {nid: sum(nbrs.values()) for nid, nbrs in adj.items()}

        for _ in range(_PPR_ITERATIONS):
            dangling = sum(scores[nid] for nid in nodes if deg[nid] <= 0.0)
            nxt = {
                nid: (1.0 - _PPR_DAMPING) * restart[nid] + _PPR_DAMPING * dangling * restart[nid]
                for nid in nodes
            }
            for src, nbrs in adj.items():
                total_w = deg[src]
                if total_w <= 0.0 or scores[src] <= 0.0:
                    continue
                share = _PPR_DAMPING * scores[src] / total_w
                for dst, weight in nbrs.items():
                    nxt[dst] += share * weight
            scores = nxt
        peak = max(scores.values(), default=0.0)
        if peak <= 0.0:
            return {}
        return {
            nid: scores[nid] / peak
            for nid in candidate_ids
            if scores.get(nid, 0.0) > 0.0
        }

    def _apply_ppr_scores(
        self,
        unique_seeds: list[SearchResult],
        neighbor_by_id: dict[str, SearchResult],
        seed_hit_counts: dict[str, int],
    ) -> None:
        """Refine neighbor scores via bounded PPR + multi-seed convergence when edges exist."""
        if not neighbor_by_id:
            return
        subgraph_ids = [s.func_id for s in unique_seeds] + list(neighbor_by_id)
        edges = self._fetch_subgraph_edges(subgraph_ids[:_PPR_MAX_SUBGRAPH_NODES])
        ppr = self._compute_bounded_ppr(unique_seeds, set(neighbor_by_id), edges)
        if not ppr:
            return
        for nid, result in neighbor_by_id.items():
            ppr_norm = min(1.0, ppr.get(nid, 0.0))
            convergence_bonus = min(0.25, 0.12 * max(0, seed_hit_counts.get(nid, 1) - 1))
            blended = 0.25 + 0.55 * ppr_norm + convergence_bonus
            result.relevance_score = round(min(0.95, max(0.25, blended)), 6)

    def graph_search(
        self,
        text: str,
        top_k: int,
        query_vector: Vector | None = None,
        max_hops: int = 1,
    ) -> list[SearchResult]:
        """Incremental graph traversal search with bounded PPR & bridge convergence.

        1. Spend part of ``top_k`` on at most three seed Functions.
        2. Divide the remaining budget across bounded neighbour reads of
           at most *max_hops* hops (1 = historical seed + one-hop; 2-3 =
           bounded multi-hop expansion under the same budget).
        3. Score neighbors with bounded Personalized PageRank over the local
           induced subgraph (edge-type weighted and degree-normalized) plus
           multi-seed bridge convergence bonus, degrading cleanly when a store
           omits ``get_graph``.
        4. Filter to relation-type edges and prefill neighbor vector cache.

        The *query_vector* parameter is retained for call-site
        compatibility; seeds get their own embedding in ``vector_cache``
        (see :meth:`rag_search`).
        """
        budget = max(0, int(top_k))
        if budget == 0:
            return []
        seed_limit = min(3, max(1, (budget + 1) // 2))
        seed_results = list(
            islice(self._store.vector_search(text, top_k=seed_limit), seed_limit)
        )
        if not seed_results:
            seed_results = list(
                islice(self._store.fts_search(text, top_k=seed_limit), seed_limit)
            )
        if not seed_results:
            return []

        results: list[SearchResult] = []
        seen: set = set()
        unique_seeds: list[SearchResult] = []
        for seed in seed_results:
            if seed.func_id in seen:
                continue
            seen.add(seed.func_id)
            self._prefill_result_vectors([seed])
            results.append(seed)
            unique_seeds.append(seed)

        # Reserve the full requested seed allowance even when the backend
        # returns fewer hits: seed search may still have spent that work.
        neighbor_budget = max(0, budget - seed_limit)
        if not unique_seeds or neighbor_budget == 0:
            return results[:budget]
        per_seed, remainder = divmod(neighbor_budget, len(unique_seeds))

        neighbor_by_id: dict[str, SearchResult] = {}
        neighbor_order: dict[str, int] = {}
        seed_hit_counts: dict[str, int] = {}
        for index, seed in enumerate(unique_seeds):
            quota = per_seed + (1 if index < remainder else 0)
            if quota == 0:
                continue
            neighbors = self._fetch_seed_neighbors(seed.func_id, max_hops, quota)
            seed_seen: set[str] = set()
            for pos, neighbor in enumerate(islice(neighbors, quota)):
                nid = neighbor.id
                if nid in seen or nid in seed_seen:
                    continue
                seed_seen.add(nid)
                if nid in neighbor_by_id:
                    seed_hit_counts[nid] = seed_hit_counts.get(nid, 1) + 1
                    boosted = min(0.95, neighbor_by_id[nid].relevance_score + 0.15)
                    neighbor_by_id[nid].relevance_score = round(boosted, 6)
                else:
                    neighbor_by_id[nid] = self._neighbor_search_result(neighbor, pos)
                    neighbor_order[nid] = len(neighbor_order)
                    seed_hit_counts[nid] = 1

        self._apply_ppr_scores(unique_seeds, neighbor_by_id, seed_hit_counts)
        ordered_neighbors = sorted(
            neighbor_by_id.values(),
            key=lambda r: (-r.relevance_score, neighbor_order[r.func_id]),
        )
        self._prefill_result_vectors(ordered_neighbors)
        return (results + ordered_neighbors)[:budget]

    # ── Post-retrieval helpers ───────────────────────────────────────

    def _prefill_result_vectors(self, results: list[SearchResult]) -> None:
        """Fill ``vector_cache`` with each result's OWN embedding.

        Skipped when no embedding service is configured; the Reranker then
        embeds result summaries itself. One batched call for all missing
        vectors: per-result encode on a large semantic model (bge-m3) was
        the dominant query-time cost on aggregate-task corpora.
        """
        if self._embedding_service is None:
            return
        missing = [r for r in results if r.vector_cache is None]
        if not missing:
            return
        # Stateless document batch: avoids TF-IDF corpus drift AND avoids
        # applying asymmetric query prefixes to document summaries.
        embed_docs = getattr(self._embedding_service, "embed_documents", None)
        embed_batch = (
            embed_docs
            if callable(embed_docs)
            else getattr(self._embedding_service, "embed_query_batch", None)
        )
        if not callable(embed_batch):
            # Minimal services expose only per-text methods.
            for r in missing:
                r.vector_cache = self._embed_document_text(r.summary)
            return
        batch_size = max(1, int(getattr(self._embedding_service, "batch_size", 32) or 32))
        texts = [r.summary for r in missing]
        vectors: list[Vector] = []
        for start in range(0, len(texts), batch_size):
            vectors.extend(embed_batch(texts[start : start + batch_size]))
        for r, vector in zip(missing, vectors):
            r.vector_cache = vector

    def _embed_document_text(self, text: str) -> Vector:
        """Embed document text without mutating TF-IDF stats or adding query prefixes."""
        embed_doc = getattr(self._embedding_service, "embed_document", None)
        if callable(embed_doc):
            return embed_doc(text)
        if getattr(self._embedding_service, "is_dense", False) and self._embedding_service is not None:
            return self._embedding_service.embed(text)
        return self._embed_query_text(text)

    def _embed_query_text(self, text: str) -> Vector:
        """Embed query-time text without polluting TF-IDF corpus statistics."""
        embed_query = getattr(self._embedding_service, "embed_query", None)
        if callable(embed_query):
            return embed_query(text)
        if self._embedding_service is None:
            return []
        return self._embedding_service.embed(text)

    def _load_functions(self, func_ids: list[str]) -> dict[str, object]:
        """Load Functions by id, preferring a single bulk call.

        Uses the store's ``get_many`` when available (avoids the N+1
        per-result ``get``); otherwise falls back to per-id ``get`` over
        de-duplicated ids.
        """
        unique_ids = list(dict.fromkeys(func_ids))
        get_many = getattr(self._store, "get_many", None)
        if callable(get_many):
            try:
                loaded = get_many(unique_ids)
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug(
                    "filter_by_namespace: bulk get_many failed (%s); "
                    "falling back to per-id get",
                    exc,
                )
            else:
                if isinstance(loaded, dict):
                    return loaded
                return {f.id: f for f in loaded if f is not None}
        return {fid: self._store.get(fid) for fid in unique_ids}

    def _get_typed_node(self, node_id: str) -> object | None:
        """Resolve a Fact/Preference node via the store's optional typed
        APIs (duck-typed ``get_fact`` / ``get_preference``)."""
        for getter_name in ("get_fact", "get_preference"):
            getter = getattr(self._store, getter_name, None)
            if not callable(getter):
                continue
            try:
                node = getter(node_id)
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug(
                    "filter_by_namespace: typed lookup via %s failed for %s: %s",
                    getter_name,
                    node_id,
                    exc,
                )
                node = None
            if node is not None:
                return node
        return None

    def _get_paragraph_row(self, node_id: str) -> dict | None:
        """Resolve an ADR-013 raw-paragraph row (duck-typed) for the
        namespace filter.

        Lite keeps dict rows in ``_paragraphs``; the postgres backend
        exposes ``get_paragraph`` (whose payload carries no identity
        columns, so PG paragraph rows fail closed here until the Phase-B
        retrieval integration). The caller projects the row's P0 identity
        binding into the ``memplex_*`` keys the runtime's OR branches
        match on - the same projection typed nodes get.
        """
        get_paragraph = getattr(self._store, "get_paragraph", None)
        if callable(get_paragraph):
            try:
                return get_paragraph(node_id)
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug(
                    "filter_by_namespace: paragraph lookup failed for %s: %s",
                    node_id,
                    exc,
                )
                return None
        rows = getattr(self._store, "_paragraphs", None)
        if isinstance(rows, dict):
            row = rows.get(node_id)
            return dict(row) if isinstance(row, dict) else None
        return None

    def filter_by_namespace(
        self,
        results: list[SearchResult],
        namespace_filter: dict[str, str | None] | list[dict[str, str | None]],
    ) -> list[SearchResult]:
        """Keep only results whose stored metadata matches a namespace.

        A list of filters is an OR expression; keys inside each filter are
        exact-match AND conditions. ``None`` matches a missing key, which
        lets callers express safe legacy fallbacks without also matching
        newly-versioned records.

        Functions match on their namespace plus ``attributes`` maps.
        Fact/Preference nodes resolve through the optional typed store APIs
        and use their persisted base ``namespace`` projection. Legacy typed
        nodes fall back only to owner/session fields and must match the
        explicit legacy-typed filter marker; unverifiable keys never widen
        visibility.
        """
        if not results:
            return []
        filters = [namespace_filter] if isinstance(namespace_filter, dict) else namespace_filter

        def matches(metadata: dict[str, object]) -> bool:
            return any(
                all(metadata.get(key) == value for key, value in candidate.items())
                for candidate in filters
            )

        funcs_by_id = self._load_functions([r.func_id for r in results])
        filtered: list[SearchResult] = []
        for result in results:
            func = funcs_by_id.get(result.func_id)
            if func is None:
                typed = self._get_typed_node(result.func_id)
                if typed is None:
                    # ADR-013 raw layer: paragraph rows join the filter
                    # through their P0 identity binding. Identity-less
                    # legacy rows (or a backend whose payload carries no
                    # identity) cannot satisfy any runtime branch and
                    # fail closed here; the local-development
                    # compatibility context still reads them via plain
                    # service.query, which applies no runtime filter.
                    para = self._get_paragraph_row(result.func_id)
                    if para is not None and paragraph_matches_namespace(para, filters):
                        filtered.append(result)
                    continue
                projection = dict(getattr(typed, "namespace", {}) or {})
                projection.setdefault("memplex_user_id", getattr(typed, "owner", None))
                projection.setdefault(
                    "memplex_session_id", getattr(typed, "origin_session", None)
                )
                if not getattr(typed, "namespace", None):
                    projection["memplex_legacy_typed"] = "true"
                if matches(projection):
                    filtered.append(result)
                continue
            attrs = dict(getattr(func, "namespace", {}) or {})
            attrs.update(getattr(func, "attributes", {}) or {})
            # S2/S4 fix: project typed identity/ACL fields into the
            # filterable metadata so domain-bound and team-tier filters
            # match even when the write path ran before the namespace
            # projection landed (or via direct store.add).
            if getattr(func, "domain", None):
                attrs.setdefault("domain", getattr(func, "domain", None))
            if getattr(func, "knowledge_tier", None):
                attrs.setdefault("knowledge_tier", getattr(func, "knowledge_tier", None))
            if getattr(func, "visibility", None):
                attrs.setdefault("memplex_visibility", getattr(func, "visibility", None))
            if getattr(func, "workspace_id", None):
                attrs.setdefault("memplex_workspace_id", getattr(func, "workspace_id", None))
            if getattr(func, "tenant_id", None):
                attrs.setdefault("memplex_tenant_id", getattr(func, "tenant_id", None))
            if getattr(func, "owner_subject_id", None):
                attrs.setdefault("memplex_subject_id", getattr(func, "owner_subject_id", None))
            if matches(attrs):
                filtered.append(result)
        return filtered

    @staticmethod
    def merge_multi_path(
        result_lists: list[list[SearchResult]],
    ) -> list[SearchResult]:
        """Merge multi-path results on a comparable per-path score scale.

        The path scores carry incomparable scales -- BM25 magnitudes, wiki
        RRF scores, and the graph path's constant neighbor score -- so
        merging by the maximum raw score lets whichever path reports the
        largest numbers dominate. Each list is therefore normalized by its
        own maximum (its rank-1 hit scores 1.0, weaker hits keep their
        relative magnitude), and a hit found by several paths takes its
        best normalized contribution.

        Within-path magnitude is preserved on purpose: it is the lexical
        match-quality gradient the downstream Reranker's ``raw_relevance``
        dimension consumes. Rank-only fusion (RRF) was measured flattening
        it on the single-path paraphrase workload (high-overlap recall@1
        0.88 -> 0.40) because k-damped ranks barely differ within one
        list.

        Deduplicates by ``func_id``, keeping the highest raw-scored object
        for metadata, then overwrites ``relevance_score`` with the fused
        normalized score. Equal scores tie-break by ``func_id``, so output
        order never depends on which parallel path finished first.
        """
        best: dict[str, SearchResult] = {}
        fused: dict[str, float] = {}
        for results in result_lists:
            path_max = max((r.relevance_score for r in results), default=0.0)
            scale = path_max if path_max > 0.0 else 1.0
            for result in results:
                contribution = result.relevance_score / scale
                if contribution > fused.get(result.func_id, 0.0):
                    fused[result.func_id] = contribution
                current = best.get(result.func_id)
                if current is None or result.relevance_score > current.relevance_score:
                    best[result.func_id] = result
        merged = [
            best[func_id]
            for func_id in sorted(fused, key=lambda fid: (-fused[fid], fid))
        ]
        for result in merged:
            result.relevance_score = fused[result.func_id]
        return merged
