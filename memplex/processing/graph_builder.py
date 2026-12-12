"""GraphBuilder -- construct graph edges from Function nodes.

Detects REFERENCES, DEPENDS_ON, CONFLICTS_WITH, ASSOCIATED_WITH,
SEMANTIC_SIMILAR, and BELONGS_TO edges by analysing cross-references,
name patterns, domain membership, and (optionally) embedding similarity.

Works with :class:`MemoryStore` for persistence, unlike the legacy
``merger/graph_builder.py`` which was single-run only.

Usage::

    builder = GraphBuilder(store, config)
    edges = builder.process(func, existing_graph)
    builder.build_from_batch(functions)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timezone
from functools import cache
from typing import TYPE_CHECKING, Any, Optional

_NO_FINGERPRINT: Any = object()  # stores without a pair fingerprint never match this
from memplex.models import (
    EdgeType,
    Function,
    GraphData,
    GraphEdge,
    domain_node_id,
    validate_domain,
)

if TYPE_CHECKING:
    from memplex.config import GraphConfig, MemplexConfig
    from memplex.storage.base import MemoryStore

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Build graph edges for Function nodes.

    Parameters
    ----------
    store:
        Active :class:`MemoryStore` backend (used for name lookups).
    config:
        Optional :class:`MemplexConfig` (reads ``graph`` sub-config).
    embedding_service:
        Optional duck-typed embedder (anything with an ``embed(text)``
        method, e.g. :class:`EmbeddingService`).  When given, SEMANTIC_SIMILAR
        edges are detected between Functions whose embedding cosine
        similarity exceeds ``graph.semantic_similar_threshold`` (capped at
        ``graph.semantic_similar_max_edges`` per Function).  Without it no
        SEMANTIC_SIMILAR edges are produced.
    """

    def __init__(
        self,
        store: MemoryStore,
        config: MemplexConfig | None = None,
        embedding_service: Any | None = None,
    ) -> None:
        self._store = store
        self._config = config
        self._graph_config: GraphConfig | None = config.graph if config else None
        self._embedding_service = embedding_service

    # ── Public API ──────────────────────────────────────────────────

    def process(
        self,
        func: Function,
        existing_graph: GraphData | None = None,
        *,
        resolve_name: Callable[[str], str | None] | None = None,
    ) -> list[GraphEdge]:
        """Detect and return edges for a single Function.

        Parameters
        ----------
        func:
            The Function to analyse.
        existing_graph:
            Current graph state (used to avoid duplicate edges and
            to look up neighbour nodes).  If ``None``, edges are
            computed from scratch.
        """
        validate_domain(func.domain)
        resolve_name = resolve_name or self._resolve_by_name
        edges: list[GraphEdge] = []
        existing_set = self._edge_set(existing_graph)
        # Batch-local nodes join the conflict scan through the same
        # domain grouping as the stored corpus.
        self._batch_nodes = existing_graph.nodes if existing_graph is not None else []

        # 1. REFERENCES -- from cross_references field
        for ref in func.cross_references:
            target_id = ref.get("target_id", "") if isinstance(ref, dict) else ""
            target_name = ref.get("target", "") if isinstance(ref, dict) else str(ref)
            if target_id:
                edge = self._make_edge(
                    source=func.id,
                    target=target_id,
                    edge_type=EdgeType.REFERENCES.value,
                    evidence=[f"cross_reference from {func.name}"],
                )
            elif target_name:
                resolved = resolve_name(target_name)
                if resolved:
                    edge = self._make_edge(
                        source=func.id,
                        target=resolved,
                        edge_type=EdgeType.REFERENCES.value,
                        evidence=[f"cross_reference: {func.name} -> {target_name}"],
                    )
                else:
                    continue
            else:
                continue

            if self._edge_key(edge) not in existing_set:
                edges.append(edge)
                existing_set.add(self._edge_key(edge))

        # 2. DEPENDS_ON -- from action field references. Matches are capped
        # per Function (longest matched name first: a longer name is a more
        # specific reference), keeping corpus-wide term sharing from growing
        # the graph quadratically.
        all_funcs = self._get_all_funcs()
        action_text, trigger_text = self._name_reference_texts(func)
        max_depends = (
            self._graph_config.depends_on_max_edges if self._graph_config else 20
        )
        matches: list[tuple[int, str]] = []
        for other_id, other_name_lower in self._lowered_name_entries():
            if other_id == func.id:
                continue
            if other_name_lower in action_text or other_name_lower in trigger_text:
                matches.append((len(other_name_lower), other_id))
        matches.sort(reverse=True)
        for _, other_id in matches[:max_depends]:
            key = (func.id, other_id, EdgeType.DEPENDS_ON.value)
            if key not in existing_set:
                other_name = self._func_name_by_id(all_funcs, other_id)
                edges.append(
                    self._make_edge(
                        source=func.id,
                        target=other_id,
                        edge_type=EdgeType.DEPENDS_ON.value,
                        evidence=[f"{func.name} references {other_name}"],
                    )
                )
                existing_set.add(key)

        # 3. CONFLICTS_WITH -- same domain, overlapping trigger/action.
        # Only functions in the same (non-empty) domain can ever conflict,
        # so the scan joins against a domain-grouped index instead of the
        # whole corpus; batch nodes join through the same grouping.
        if func.domain:
            func_triggers = {fv.desc.lower() for fv in func.trigger}
            for other_id, other_triggers in self._conflict_candidates(
                func.domain, exclude_id=func.id
            ):
                if func_triggers & other_triggers:
                    key = (func.id, other_id, EdgeType.CONFLICTS_WITH.value)
                    rev_key = (other_id, func.id, EdgeType.CONFLICTS_WITH.value)
                    if key not in existing_set and rev_key not in existing_set:
                        edges.append(
                            self._make_edge(
                                source=func.id,
                                target=other_id,
                                edge_type=EdgeType.CONFLICTS_WITH.value,
                                evidence=[
                                    f"conflicting definitions in domain {func.domain or 'unknown'}"
                                ],
                            )
                        )
                        existing_set.add(key)

        # 4. BELONGS_TO -- domain membership
        if func.domain:
            domain_id = domain_node_id(func.domain)
            key = (func.id, domain_id, EdgeType.BELONGS_TO.value)
            if key not in existing_set:
                edges.append(
                    self._make_edge(
                        source=func.id,
                        target=domain_id,
                        edge_type=EdgeType.BELONGS_TO.value,
                        evidence=[f"{func.name} belongs to {func.domain}"],
                    )
                )
                existing_set.add(key)

        # 5. ASSOCIATED_WITH -- shared domain with other functions, capped
        # per Function in deterministic id order so same-domain subgraphs
        # stay linear instead of complete.
        if func.domain:
            max_associated = (
                self._graph_config.associated_with_max_edges
                if self._graph_config
                else 20
            )
            same_domain_ids = [
                oid for oid in self._domain_ids(func.domain) if oid != func.id
            ]
            for other_id in same_domain_ids[:max_associated]:
                    key = (func.id, other_id, EdgeType.ASSOCIATED_WITH.value)
                    rev_key = (other_id, func.id, EdgeType.ASSOCIATED_WITH.value)
                    if key not in existing_set and rev_key not in existing_set:
                        edges.append(
                            self._make_edge(
                                source=func.id,
                                target=other_id,
                                edge_type=EdgeType.ASSOCIATED_WITH.value,
                                weight=0.5,
                                evidence=[f"shared domain: {func.domain}"],
                            )
                        )
                        existing_set.add(key)

        # 6. SEMANTIC_SIMILAR -- embedding similarity above the configured
        # threshold (requires an injected embedding service)
        edges.extend(self._detect_semantic_similar(func, all_funcs, existing_set))

        return edges

    def build_from_batch(
        self,
        funcs: list[Function],
    ) -> list[GraphEdge]:
        """Build edges for a batch of Functions.

        The graph is built incrementally: each Function sees edges
        from previously processed Functions in the same batch.
        """
        all_edges: list[GraphEdge] = []
        accumulated_graph = GraphData(nodes=[], edges=[])
        # Every Function may carry the same document references. Reuse
        # their lookups for this build only, including names not found.
        resolve_name = cache(self._resolve_by_name)

        for func in funcs:
            accumulated_graph.nodes.append(func)
            new_edges = self.process(func, accumulated_graph, resolve_name=resolve_name)
            all_edges.extend(new_edges)
            accumulated_graph.edges.extend(new_edges)

        return all_edges

    # ── Edge detection helpers ──────────────────────────────────────

    def _has_name_reference(self, source: Function, target: Function) -> bool:
        """Check if *source* mentions *target*'s name in its action field."""
        target_name = target.name.lower()
        if not target_name:
            return False
        for fv in source.action:
            if target_name in fv.desc.lower():
                return True
        for fv in source.trigger:
            if target_name in fv.desc.lower():
                return True
        return False

    def _conflict_candidates(
        self, domain: str, *, exclude_id: str
    ) -> list[tuple[str, frozenset[str]]]:
        """(func_id, lowered triggers) of same-domain conflict candidates.

        Stored corpus entries come from a fingerprint-guarded grouped
        index; batch-local nodes (not yet stored) join ad hoc.
        """
        fingerprint = getattr(self._store, "_pair_fingerprint", _NO_FINGERPRINT)
        if not hasattr(self, "_conflict_groups") or getattr(
            self, "_conflict_groups_fingerprint", _NO_FINGERPRINT
        ) != fingerprint:
            groups: dict[str, list[tuple[str, frozenset[str]]]] = {}
            for func in self._get_all_funcs():
                if func.domain:
                    groups.setdefault(func.domain, []).append(
                        (func.id, frozenset(fv.desc.lower() for fv in func.trigger))
                    )
            self._conflict_groups = groups
            self._conflict_groups_fingerprint = fingerprint
        candidates = [
            (fid, triggers)
            for fid, triggers in self._conflict_groups.get(domain, ())
            if fid != exclude_id
        ]
        for node in getattr(self, "_batch_nodes", ()):
            if node.domain == domain and node.id != exclude_id:
                candidates.append(
                    (node.id, frozenset(fv.desc.lower() for fv in node.trigger))
                )
        return candidates

    def _detect_conflict(self, a: Function, b: Function) -> bool:
        """Detect if two Functions in the same domain conflict.

        Conflict heuristic:
        - Same domain (non-empty)
        - Overlapping trigger descriptions (substring match)
        """
        if not a.domain or a.domain != b.domain:
            return False
        a_triggers = {fv.desc.lower() for fv in a.trigger}
        b_triggers = {fv.desc.lower() for fv in b.trigger}
        return bool(a_triggers & b_triggers)

    # ── SEMANTIC_SIMILAR edge detection ───────────────────────────────

    def _detect_semantic_similar(
        self,
        func: Function,
        all_funcs: list[Function],
        existing_set: set[tuple],
    ) -> list[GraphEdge]:
        """Detect SEMANTIC_SIMILAR edges via embedding cosine similarity.

        Inactive unless an embedding service was injected.  Candidate
        Functions whose similarity to *func* reaches
        ``graph.semantic_similar_threshold`` are linked, best-first, up to
        ``graph.semantic_similar_max_edges`` per Function.
        """
        if self._embedding_service is None:
            return []
        threshold = (
            self._graph_config.semantic_similar_threshold if self._graph_config else 0.85
        )
        max_edges = (
            self._graph_config.semantic_similar_max_edges if self._graph_config else 10
        )

        func_vec = self._embed_func(func)
        if func_vec is None:
            return []

        scored: list[tuple] = []
        for other in all_funcs:
            if other.id == func.id:
                continue
            key = (func.id, other.id, EdgeType.SEMANTIC_SIMILAR.value)
            rev_key = (other.id, func.id, EdgeType.SEMANTIC_SIMILAR.value)
            if key in existing_set or rev_key in existing_set:
                continue
            other_vec = self._embed_func(other)
            if other_vec is None:
                continue
            similarity = self._cosine_similarity(func_vec, other_vec)
            if similarity >= threshold:
                scored.append((similarity, other))

        scored.sort(key=lambda item: item[0], reverse=True)
        edges: list[GraphEdge] = []
        for similarity, other in scored[:max_edges]:
            edges.append(
                self._make_edge(
                    source=func.id,
                    target=other.id,
                    edge_type=EdgeType.SEMANTIC_SIMILAR.value,
                    weight=similarity,
                    evidence=[f"embedding cosine similarity {similarity:.3f}"],
                )
            )
            existing_set.add((func.id, other.id, EdgeType.SEMANTIC_SIMILAR.value))
        return edges

    def _embed_func(self, func: Function) -> list[float] | None:
        """Embed a Function's text (cached per build batch)."""
        if not hasattr(self, "_embedding_cache"):
            self._embedding_cache: dict[str, list[float] | None] = {}
        if func.id in self._embedding_cache:
            return self._embedding_cache[func.id]
        try:
            service = self._embedding_service
            if service is None:
                raise AttributeError("embedding service is not configured")
            function_to_text = getattr(service, "function_to_text", None)
            text = (
                function_to_text(func)
                if callable(function_to_text)
                else " ".join(
                    part
                    for part in [func.name, func.domain or ""]
                    + [fv.desc for fv in func.trigger + func.action]
                    if part
                )
            )
            embed_doc = getattr(service, "embed_document", None)
            embed_query = getattr(service, "embed_query", None)
            if callable(embed_doc):
                vector = list(embed_doc(text))
            elif getattr(service, "is_dense", False):
                vector = list(service.embed(text))
            elif getattr(service, "supports_stateless_query", False) and callable(embed_query):
                vector = list(embed_query(text))
            else:
                vector = list(service.embed(text))
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("semantic-similar: embed failed for %s: %s", func.id, exc)
            vector = None
        self._embedding_cache[func.id] = vector
        return vector

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    # ── Utility helpers ─────────────────────────────────────────────

    @staticmethod
    def _make_edge(
        source: str,
        target: str,
        edge_type: str,
        weight: float = 1.0,
        evidence: list[str] | None = None,
    ) -> GraphEdge:
        return GraphEdge(
            source=source,
            target=target,
            edge_type=edge_type,
            weight=weight,
            evidence=evidence or [],
            created_at=datetime.now(UTC),
        )

    @staticmethod
    def _edge_key(edge: GraphEdge) -> tuple:
        return (edge.source, edge.target, edge.edge_type)

    @staticmethod
    def _edge_set(graph: GraphData | None) -> set[tuple]:
        if graph is None:
            return set()
        return {(e.source, e.target, e.edge_type) for e in graph.edges}

    def _resolve_by_name(self, name: str) -> str | None:
        """Look up a Function ID by its name via the fingerprint-cached index."""
        try:
            fingerprint = getattr(self._store, "_pair_fingerprint", _NO_FINGERPRINT)
            index = getattr(self, "_id_by_name", None)
            if index is None or getattr(
                self, "_id_by_name_fingerprint", _NO_FINGERPRINT
            ) != fingerprint:
                index = {}
                for func in self._get_all_funcs():
                    if func.name and func.name not in index:
                        index[func.name] = func.id
                self._id_by_name = index
                self._id_by_name_fingerprint = fingerprint
            return index.get(name)
        except Exception:
            logger.debug("graph name lookup failed for %r", name, exc_info=True)
        return None

    def _domain_ids(self, domain: str) -> list[str]:
        """Sorted Function IDs in *domain*, cached per store fingerprint."""
        fingerprint = getattr(self._store, "_pair_fingerprint", _NO_FINGERPRINT)
        groups = getattr(self, "_ids_by_domain", None)
        if groups is None or getattr(
            self, "_ids_by_domain_fingerprint", _NO_FINGERPRINT
        ) != fingerprint:
            by_domain: dict[str, list[str]] = {}
            for func in self._get_all_funcs():
                if func.domain:
                    by_domain.setdefault(func.domain, []).append(func.id)
            for ids in by_domain.values():
                ids.sort()
            self._ids_by_domain = by_domain
            self._ids_by_domain_fingerprint = fingerprint
            groups = by_domain
        return groups.get(domain, [])

    def _get_all_funcs(self) -> list[Function]:
        """Retrieve all stored Functions (cached per build batch).

        The cache is guarded by the store's pair fingerprint when the store
        exposes one (lite backend): publishing a new pair — local or peer —
        invalidates it, so a long-lived builder never scans a stale corpus.
        Stores without a fingerprint keep the historical per-build fetch.
        """
        fingerprint = getattr(self._store, "_pair_fingerprint", _NO_FINGERPRINT)
        if not hasattr(self, "_funcs_cache") or fingerprint != getattr(
            self, "_funcs_fingerprint", _NO_FINGERPRINT
        ):
            try:
                self._funcs_cache = self._store.list_functions(limit=100000)
                self._funcs_fingerprint = fingerprint
            except Exception:  # noqa: BLE001 - broad catch with explicit fallback handling
                self._funcs_cache = []
                self._funcs_fingerprint = fingerprint
        return self._funcs_cache

    def _lowered_name_entries(self) -> list[tuple[str, str]]:
        """(func_id, lowered_name) pairs for the DEPENDS_ON scan, cached."""
        fingerprint = getattr(self._store, "_pair_fingerprint", _NO_FINGERPRINT)
        if not hasattr(self, "_name_entries") or getattr(
            self, "_name_entries_fingerprint", _NO_FINGERPRINT
        ) != fingerprint:
            self._name_entries = [
                (func.id, func.name.lower()) for func in self._get_all_funcs() if func.name
            ]
            self._name_entries_fingerprint = fingerprint
        return self._name_entries

    def _func_name_by_id(self, funcs: list[Function], func_id: str) -> str:
        """Resolve a function name by id in O(1) via a fingerprint-guarded
        index.

        The historical linear scan over *funcs* cost O(N) per DEPENDS_ON
        match (up to ``depends_on_max_edges`` scans per added function) --
        a per-write superlinear term on large corpora. Cache misses are
        batch-local nodes not yet in the stored corpus; only those pay a
        scan of the passed list.
        """
        fingerprint = getattr(self._store, "_pair_fingerprint", _NO_FINGERPRINT)
        index = getattr(self, "_name_by_id", None)
        if index is None or getattr(
            self, "_name_by_id_fingerprint", _NO_FINGERPRINT
        ) != fingerprint:
            index = {f.id: f.name for f in funcs}
            self._name_by_id = index
            self._name_by_id_fingerprint = fingerprint
        name = index.get(func_id)
        if name is not None:
            return name
        return next((f.name for f in funcs if f.id == func_id), func_id)

    def _name_reference_texts(self, source: Function) -> tuple[str, str]:
        """Lowercased action/trigger text of one function, built once."""
        action_text = "\n".join(fv.desc.lower() for fv in source.action)
        trigger_text = "\n".join(fv.desc.lower() for fv in source.trigger)
        return action_text, trigger_text

    def invalidate_cache(self) -> None:
        """Clear the internal function list and embedding caches."""
        for attr in (
            "_funcs_cache",
            "_embedding_cache",
            "_name_entries",
            "_conflict_groups",
            "_name_by_id",
            "_id_by_name",
            "_ids_by_domain",
        ):
            if hasattr(self, attr):
                delattr(self, attr)


# ── Rule-based fallback (no store) ───────────────────────────────────


def build_edges_rule_based(functions: list[Function]) -> list[GraphEdge]:
    """Simple rule-based edge detection when no store is available.

    Detects REFERENCES edges from ``func.cross_references`` (matching by
    name/name_normalized) and ASSOCIATED_WITH edges from shared domains.
    Used by :class:`CoreEngine._build_graph` as the fallback when the
    store-aware :class:`GraphBuilder` cannot run (no store available).
    """
    edges: list[GraphEdge] = []
    seen: set = set()

    for func in functions:
        validate_domain(func.domain)
        # REFERENCES from cross-references
        for ref in func.cross_references:
            target = ref.get("target", "")
            if not target:
                continue
            # Find matching function by name
            for other in functions:
                if other.id == func.id:
                    continue
                if target.lower() in other.name.lower() or target.lower() in other.name_normalized:
                    key = (func.id, other.id, "REFERENCES")
                    if key not in seen:
                        seen.add(key)
                        edges.append(
                            GraphEdge(
                                source=func.id,
                                target=other.id,
                                edge_type="REFERENCES",
                                weight=1.0,
                                evidence=[f"cross-reference: {func.name} -> {other.name}"],
                                created_at=datetime.now(UTC),
                            )
                        )

        # ASSOCIATED_WITH: shared domain
        if func.domain:
            for other in functions:
                if other.id == func.id:
                    continue
                if other.domain == func.domain:
                    key = (func.id, other.id, "ASSOCIATED_WITH")
                    rev_key = (other.id, func.id, "ASSOCIATED_WITH")
                    if key not in seen and rev_key not in seen:
                        seen.add(key)
                        edges.append(
                            GraphEdge(
                                source=func.id,
                                target=other.id,
                                edge_type="ASSOCIATED_WITH",
                                weight=0.5,
                                evidence=[f"shared domain: {func.domain}"],
                                created_at=datetime.now(UTC),
                            )
                        )

    return edges
