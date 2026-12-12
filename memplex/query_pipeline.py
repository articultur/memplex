"""QueryPipeline -- the read-side query pipeline extracted from MemplexService.

This module holds the six-stage ``query`` machinery (intent detection is
injected, then parallel multi-path retrieval, merge/dedupe, authorization
and metadata filters, rerank, injection filter, access-count update, token
budget). ``MemplexService.query`` resolves the request-scoped authorization
context and store, captures its *current* collaborators into a fresh
``QueryPipeline`` (so tests that monkeypatch service instance attributes
stay live), and delegates.

The pipeline never imports host adapters; it depends on the authorization
gate, retrieval collaborators, and the injection-risk registry only.
"""

from __future__ import annotations

import concurrent.futures
import logging
import re
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import UTC, datetime, timezone
from functools import partial
from typing import TYPE_CHECKING, Any

from memplex.auth import LOCAL_DEVELOPMENT_SUBJECT_ID
from memplex.authorization import _RawParagraphView
from memplex.factual_lineage import source_is_current
from memplex.intent import is_counting_query
from memplex.llm.injection_guard import drop_injection_suspected
from memplex.models import Fact, Preference, QueryResult, QueryScope, SearchResult, SourceType
from memplex.processing.trajectory_extractor import (
    is_trajectory_continuation_chunk,
    is_trajectory_text,
)
from memplex.query_explainer import build_query_explanation
from memplex.retrieval.bm25 import _filter_query_terms, _tokenize_search_text
from memplex.retrieval.current_state import (
    CurrentEvidence,
    choose_current,
    current_slot,
    historical_state_query,
)
from memplex.retrieval.multi_path import MultiPathRetriever, paragraph_matches_namespace
from memplex.retrieval.reranker import Reranker
from memplex.retrieval.session_evidence import (
    asks_about_user,
    collection_subject,
    conversation_subject,
    fit_session_reports,
    session_coverage,
    verified_report_date,
)
from memplex.temporal import extract_canonical_state_slot, is_valid_at, query_state_slots

if TYPE_CHECKING:
    from memplex.auth import AuthorizationContext
    from memplex.authorization import AuthorizationGate
    from memplex.config import MemplexConfig
    from memplex.llm import LLMEnhancer
    from memplex.llm.injection_guard import InjectionRiskRegistry
    from memplex.retrieval.embedding import EmbeddingService, Vector
    from memplex.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

_TRAJ_PROC_NAME_RE = re.compile(r"^Procedure \[([^\]#]+)#[0-9a-f]+\]:\s*(.*)$")


def _diversify_trajectory_procedures(results: list[SearchResult]) -> list[SearchResult]:
    """Round-robin trajectory Procedure hits sharing ``(trajectory_id, page_label)``.

    Prevents consecutive near-identical polling/scrolling states of the same page
    from exhausting ``top_k`` and ``max_tokens`` ahead of distinct pages, while
    leaving all non-procedure slots in their exact ranked positions.
    """
    proc_indices: list[int] = []
    buckets: dict[tuple[str, str], list[SearchResult]] = {}
    for idx, hit in enumerate(results):
        if hit.domain != "procedure":
            continue
        match = _TRAJ_PROC_NAME_RE.match(hit.name or "")
        if match is None:
            continue
        key = (match.group(1), match.group(2).strip().lower())
        proc_indices.append(idx)
        buckets.setdefault(key, []).append(hit)
    if len(buckets) < 2 or not any(len(items) > 1 for items in buckets.values()):
        return results
    reordered: list[SearchResult] = []
    depth = 0
    while len(reordered) < len(proc_indices):
        for items in buckets.values():
            if depth < len(items):
                reordered.append(items[depth])
        depth += 1
    out = list(results)
    for slot, hit in zip(proc_indices, reordered):
        out[slot] = hit
    return out


class QueryPipeline:
    """One read-side query execution with its collaborators pre-bound.

    Instances are single-use: :meth:`MemplexService.query` builds one per
    call so the pipeline always sees the service's current attribute values
    (reranker/retriever/LLM monkeypatches included). ``store`` is the
    request-scoped storage facade; ``base_store`` is the service-owned root
    store used to decide whether the shared retriever/reranker apply or a
    scoped one must be constructed (a scoped backend is never handed the
    tenant-global wiki searcher).
    """

    def __init__(
        self,
        *,
        config: MemplexConfig,
        store: Any,
        base_store: Any,
        retriever: MultiPathRetriever,
        embedding_service: EmbeddingService | None,
        llm: LLMEnhancer | None,
        reranker: Reranker | None,
        cross_reranker: CrossEncoderReranker | None,
        injection_risks: InjectionRiskRegistry,
        auth: AuthorizationGate,
        detect_scope: Callable[[str], QueryScope],
        compute_hyde_vector: Callable[[str], Vector | None],
    ) -> None:
        self._config = config
        self._store = store
        self._base_store = base_store
        self._retriever = retriever
        self._embedding_service = embedding_service
        self._llm = llm
        self._reranker = reranker
        self._cross_reranker = cross_reranker
        self._injection_risks = injection_risks
        self._auth = auth
        self._detect_scope = detect_scope
        self._compute_hyde_vector = compute_hyde_vector

    def run(
        self,
        text: str,
        top_k: int = 10,
        owner: str | None = None,
        max_tokens: int = 4000,
        namespace_filter: dict[str, str | None] | list[dict[str, str | None]] | None = None,
        explain: bool = False,
        *,
        context: AuthorizationContext,
        sub_queries: list[str] | None = None,
        orchestration_trigger: str | None = None,
        adaptive_expander: Callable[[str], list[str] | None] | None = None,
    ) -> QueryResult:
        """Execute the six-stage query pipeline and return a QueryResult.

        Pipeline:
        1. Intent detection (LLM first, keyword fallback).
        2. Parallel multi-path retrieval (ThreadPoolExecutor, 3 workers).
        3. Merge + deduplicate by ``func_id`` (keep highest score).
        4. Rerank (6-dim bi-encoder + optional cross-encoder).
        5. Update ``access_count`` (persisted).
        6. Token budget truncation (greedy by ``relevance_score``).

        ``sub_queries`` enables orchestrated retrieval: each decomposed
        sub-query (capped at 3 by the caller) fans out through the same
        scoped multi-path search with its own embedding, and the per-path
        result lists join the main query's before the shared
        merge/dedupe -- the union semantics ``merge_multi_path`` already
        provides. ``None`` (default) keeps the historical single-query
        behaviour byte-for-byte.
        """
        store = self._store
        # A compiled wiki index is not tenant-addressable.  On a scoped
        # backend, use its SQL/FTS path instead of producing global wiki
        # candidates and attempting to remove them afterwards.
        retriever = (
            self._retriever
            if store is self._base_store
            else MultiPathRetriever(
                store,
                embedding_service=self._embedding_service,
                wiki_searcher=None,
            )
        )
        scope = self._detect_scope(text)
        start = datetime.now(UTC)
        trace = (
            self._init_query_trace(text, top_k, max_tokens, scope, namespace_filter)
            if explain
            else None
        )

        # Pre-compute query_vector (multi-path reuse). Query-side embeds
        # use embed_query (transform-only) so TF-IDF corpus statistics do
        # not drift with query history.
        query_vector: Vector | None = None
        if self._embedding_service is not None:
            if self._llm is not None and self._config.embedding.hyde_enabled:
                query_vector = self._compute_hyde_vector(text)
            query_vector = query_vector or self._embedding_service.embed_query(text)
        if trace is not None:
            unusable = (
                query_vector is not None and getattr(self._embedding_service, "is_dense", False)
                and not any(query_vector)
            )
            trace["embedding"]["query_vector_available"] = query_vector is not None and not unusable
            if unusable:
                trace["embedding"]["fallback_reason"] = "zero_dense_query"

        # Candidate budget is decoupled from the caller-facing ``top_k``:
        # ``retrieval.retrieval_budget_multiplier`` widens the merge/rerank
        # pool so ranking sees more than the final window, and
        # ``retrieval.max_retrieval_budget`` is the server-side cost ceiling
        # the derived budget is clamped to. Final results are still
        # truncated to ``results[:top_k]`` downstream.
        retrieval_config = self._config.retrieval
        candidate_budget = min(
            max(int(top_k) * retrieval_config.retrieval_budget_multiplier, int(top_k), 0),
            retrieval_config.max_retrieval_budget,
        )
        subject = collection_subject(text)
        counting = bool(subject) or is_counting_query(text)
        eligible = partial(self._eligible_session_row, context=context, namespace_filter=namespace_filter)
        session_limit = (
            min(top_k, max(candidate_budget // 2, (candidate_budget * 3) // 4))
            if counting
            else min(top_k, candidate_budget // 2)
        )
        session_hits, session_budget = self._search_sessions(
            text, subject, session_limit, owner, eligible, trace, counting=counting,
        )
        all_results = self._parallel_scope_search(
            retriever, subject or text, scope, candidate_budget - session_budget, query_vector, trace
        )
        if sub_queries:
            all_results = self._orchestrated_fanout(
                retriever,
                sub_queries,
                scope,
                top_k,
                all_results,
                trace,
                trigger=orchestration_trigger,
            )
        # Merge results
        results = MultiPathRetriever.merge_multi_path(all_results)
        if trace is not None:
            trace["stages"].append(
                {
                    "stage": "merge_deduplicate",
                    "input_paths": len(all_results),
                    "candidate_budget": candidate_budget,
                    "candidates": len(results),
                }
            )
        results = self._apply_post_merge_filters(
            retriever, results, context, namespace_filter, owner, trace
        )
        results = self._maybe_state_slot_recall(
            text=text,
            retriever=retriever,
            results=results,
            query_vector=query_vector,
            candidate_budget=candidate_budget,
            context=context,
            namespace_filter=namespace_filter,
            owner=owner,
            trace=trace,
        )
        if not sub_queries and adaptive_expander is not None:
            results = self._maybe_adaptive_fanout(
                text=text,
                retriever=retriever,
                scope=scope,
                top_k=top_k,
                candidate_budget=candidate_budget,
                all_results=all_results,
                filtered_results=results,
                query_vector=query_vector,
                context=context,
                namespace_filter=namespace_filter,
                owner=owner,
                adaptive_expander=adaptive_expander,
                trace=trace,
            )
        decision = self._current_evidence(
            text, retriever, context, namespace_filter, owner, candidate_budget, trace,
        )
        if decision is not None:
            results = decision.prioritize([decision.head, *results])
        results = self._rerank_results(
            store, text, results, top_k, query_vector, context, trace, current=decision,
        )
        results = self._select_session_evidence(subject, results, session_hits, eligible, context)
        if decision is not None:
            results = decision.prioritize(results)
        results = _diversify_trajectory_procedures(results)
        results = results[:top_k]
        self._attach_visual_refs(store, results)
        if trace is not None:
            trace["stages"].append({"stage": "top_k", "limit": top_k, "after": len(results)})

        if results:
            try:
                recorder = getattr(store, "record_query_access", store.increment_access_batch)
                recorder([r.func_id for r in results])
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug(
                    "increment_access_batch failed (frequency signal lost for %d results): %s",
                    len(results),
                    exc,
                )

        latency = int((datetime.now(UTC) - start).total_seconds() * 1000)
        results, used, truncated = self._apply_token_budget(
            results, max_tokens, trace, query=text,
            session_ids={hit.func_id for hit in session_hits} if counting else None,
        )
        self._annotate_final_trace(trace, results)

        return QueryResult(
            results=results,
            scope=scope,
            latency_ms=latency,
            tokens_used=used,
            max_tokens=max_tokens,
            truncated=truncated,
            explanation=build_query_explanation(trace),
        )

    @staticmethod
    def _attach_visual_refs(store: Any, results: list[SearchResult]) -> None:
        """Populate ``result.visual_refs`` from stored node namespaces and inline cues."""
        if not results:
            return
        from memplex.processing.multimodal import (
            parse_namespace_screenshot_refs,
            parse_screenshot_refs_from_text,
        )

        ids = list(dict.fromkeys(r.func_id for r in results if r.func_id))
        loaded_nodes: dict[str, Any] = {}
        get_many = getattr(store, "get_many", None)
        if callable(get_many) and ids:
            try:
                raw = get_many(ids)
                if isinstance(raw, dict):
                    loaded_nodes = raw
                elif isinstance(raw, (list, tuple)):
                    loaded_nodes = {
                        str(getattr(n, "id", "")): n for n in raw if getattr(n, "id", None)
                    }
            except Exception:  # noqa: BLE001 - best-effort visual ref enrichment
                loaded_nodes = {}
        for hit in results:
            refs: list[str] = list(hit.visual_refs or ())
            node = loaded_nodes.get(hit.func_id)
            if node is None and hit.func_id:
                for lookup_name in ("get", "get_fact", "get_preference"):
                    lookup_fn = getattr(store, lookup_name, None)
                    if not callable(lookup_fn):
                        continue
                    try:
                        node = lookup_fn(hit.func_id)
                    except Exception:  # noqa: BLE001 - best-effort lookup
                        node = None
                    if node is not None:
                        break
            if node is not None:
                refs.extend(parse_namespace_screenshot_refs(getattr(node, "namespace", None)))
            refs.extend(parse_screenshot_refs_from_text(hit.summary or ""))
            if refs:
                hit.visual_refs = list(dict.fromkeys(refs))[:8]

    def _init_query_trace(
        self,
        text: str,
        top_k: int,
        max_tokens: int,
        scope: QueryScope,
        namespace_filter: dict[str, str | None] | list[dict[str, str | None]] | None,
    ) -> dict[str, Any]:
        return {
            "query": text,
            "top_k": top_k,
            "max_tokens": max_tokens,
            "scope": scope.value,
            "namespace_filter": namespace_filter or {},
            "embedding": {
                "enabled": self._embedding_service is not None,
                "model": self._config.embedding.model,
                "hyde_enabled": bool(self._config.embedding.hyde_enabled),
            },
            "reranker": {
                "enabled": self._reranker is not None,
                "cross_encoder_enabled": self._cross_reranker is not None
                and bool(getattr(self._cross_reranker, "enabled", False)),
            },
            "stages": [],
        }

    @staticmethod
    def _node_to_slot_search_result(node: Any) -> SearchResult | None:
        node_id = str(getattr(node, "id", "") or "")
        if not node_id:
            return None
        if isinstance(node, Fact):
            summary = " ".join(p for p in (node.subject, node.predicate, node.object_) if p) or (node.name or "")
        elif isinstance(node, Preference):
            summary = node.preference or node.name or ""
        else:
            parts = [str(getattr(node, "name", "") or "")]
            for field in ("trigger", "action"):
                for fv in getattr(node, field, None) or ():
                    if getattr(fv, "status", "active") == "active" and getattr(fv, "desc", ""):
                        desc = str(fv.desc)
                        if desc not in parts:
                            parts.append(desc)
            summary = " ".join(p for p in parts if p)
        if not summary:
            return None
        return SearchResult(
            func_id=node_id,
            name=str(getattr(node, "name", "") or summary[:50]),
            domain=str(getattr(node, "domain", "") or ""),
            relevance_score=0.65,
            summary=summary,
            source_type=getattr(node, "source_type", SourceType.WIKI),
            trust_tier=int(getattr(node, "trust_tier", 3) or 3),
            created_at=getattr(node, "created_at", None),
            updated_at=getattr(node, "updated_at", None),
            origin=str(getattr(node, "origin_session", "") or ""),
        )

    @staticmethod
    def _is_live_slot_node(node: Any) -> bool:
        ns = getattr(node, "namespace", None)
        if isinstance(ns, dict) and ns.get("premise_superseded"):
            return False
        if getattr(node, "invalid_at", None) or getattr(node, "superseded_by", None):
            return False
        return not (isinstance(node, Fact) and not is_valid_at(node))

    def _slot_candidates(self, slots: set[str], limit: int) -> Iterator[Any]:
        """Prefer scoped matching rows, retaining discovery of untagged legacy data."""
        lookup = getattr(self._store, "list_state_slot_nodes", None)
        if callable(lookup):
            try:
                matches = list(lookup(slots, limit=limit))
            except Exception as exc:  # noqa: BLE001 - older stores retain the bounded discovery path
                logger.debug("state-slot lookup failed: %s", exc)
            else:
                if matches:
                    yield from matches
                    return
        for lister_name in ("list_functions", "list_facts", "list_preferences"):
            lister = getattr(self._store, lister_name, None)
            if not callable(lister):
                continue
            try:
                nodes = list(lister(limit=1000))
            except TypeError:
                try:
                    nodes = list(lister())
                except Exception as exc:  # noqa: BLE001 - best-effort slot fallback
                    logger.debug("state-slot fallback %s failed: %s", lister_name, exc)
                    continue
            except Exception as exc:  # noqa: BLE001 - best-effort slot fallback
                logger.debug("state-slot fallback %s failed: %s", lister_name, exc)
                continue
            yield from nodes

    def _collect_slot_hits(
        self, slots: set[str], existing_ids: set[str], limit: int = 64,
    ) -> list[SearchResult]:
        slot_hits: list[SearchResult] = []
        for node in self._slot_candidates(slots, limit):
            nid = str(getattr(node, "id", "") or "")
            if not nid or nid in existing_ids or not self._is_live_slot_node(node):
                continue
            ns = getattr(node, "namespace", None)
            node_slot = ns.get("state_slot") if isinstance(ns, dict) else None
            if node_slot and node_slot not in slots:
                continue
            sr = self._node_to_slot_search_result(node)
            if sr is not None and (node_slot or extract_canonical_state_slot(sr.summary)) in slots:
                slot_hits.append(sr)
                existing_ids.add(nid)
        slot_hits.sort(
            key=lambda r: str(r.updated_at or r.created_at or ""),
            reverse=True,
        )
        return slot_hits[:limit]

    def _maybe_state_slot_recall(
        self,
        *,
        text: str,
        retriever: MultiPathRetriever,
        results: list[SearchResult],
        query_vector: Vector | None,
        candidate_budget: int,
        context: AuthorizationContext,
        namespace_filter: dict[str, str | None] | list[dict[str, str | None]] | None,
        owner: str | None,
        trace: dict[str, Any] | None,
    ) -> list[SearchResult]:
        """Recover live canonical-slot nodes on zero/low-overlap state queries."""
        if candidate_budget <= 0 or historical_state_query(text):
            return results
        slots = set(query_state_slots(text))
        if not slots:
            return results
        if results and not asks_about_user(text) and self._first_pass_confidence(text, results, query_vector) >= 0.25:
            return results
        slot_hits = self._collect_slot_hits(slots, {r.func_id for r in results}, min(candidate_budget, 64))
        if not slot_hits:
            return results
        authorized = self._apply_post_merge_filters(
            retriever, slot_hits, context, namespace_filter, owner, None
        )
        if not authorized:
            return results
        if trace is not None:
            trace["stages"].append(
                {
                    "stage": "state_slot_recall",
                    "slots": sorted(slots),
                    "candidates": len(authorized),
                }
            )
        return results + authorized

    def _current_evidence(
        self, text: str, retriever: MultiPathRetriever, context: AuthorizationContext,
        namespace_filter: dict[str, str | None] | list[dict[str, str | None]] | None,
        owner: str | None, budget: int, trace: dict[str, Any] | None,
    ) -> CurrentEvidence | None:
        """A high-confidence lexical match can itself be the obsolete value."""
        slot = current_slot(text)
        lookup = getattr(self._store, "list_state_slot_nodes", None)
        if not slot or budget <= 0 or not callable(lookup):
            return None
        try:
            nodes = lookup({slot}, limit=min(64, max(2, budget)), personal=context)
        except Exception:
            logger.warning("Current state unavailable, keeping the original ranking", exc_info=True)
            return None
        # Only the caller's own first-hand evidence can revise personal state.
        # Shared team results remain searchable but cannot replace that state.
        eligible = {
            node.id: node for node in nodes
            if node.owner_subject_id == context.principal.subject_id
            and node.tenant_id == context.principal.tenant_id and node.workspace_id == context.workspace_id
            and node.trust_tier >= 3 and (node.provenance or {}).get("author_role") != "assistant"
            and self._is_live_slot_node(node) and source_is_current(node)
            and not self._injection_risks.contains(node.id)
        }
        hits = [hit for node in eligible.values() if (hit := self._node_to_slot_search_result(node)) is not None]
        authorized = self._apply_post_merge_filters(retriever, hits, context, namespace_filter, owner, None)
        safe = drop_injection_suspected(
            authorized, self._auth.typed_lookup_for(context), risk_registry=self._injection_risks,
        )
        choice = choose_current(slot, [(eligible[h.func_id], h) for h in safe])
        if trace is not None and choice:
            trace["stages"].append({
                "stage": "current_state", "slot": slot, "candidates": len(safe),
                "older_references": len(choice.older),
            })
        return choice

    def _apply_post_merge_filters(
        self,
        retriever: MultiPathRetriever,
        results: list[SearchResult],
        context: AuthorizationContext,
        namespace_filter: dict[str, str | None] | list[dict[str, str | None]] | None,
        owner: str | None,
        trace: dict[str, Any] | None,
    ) -> list[SearchResult]:
        before_authorization = len(results)
        results = self._auth.filter_authorized_results(results, context)
        if trace is not None:
            trace["stages"].append(
                {
                    "stage": "authorization_filter",
                    "before": before_authorization,
                    "after": len(results),
                    "boundary": "Authenticated tenant and visibility ACL filter.",
                }
            )
        if namespace_filter:
            before_namespace = len(results)
            results = retriever.filter_by_namespace(results, namespace_filter)
            if trace is not None:
                trace["stages"].append(
                    {
                        "stage": "namespace_filter",
                        "before": before_namespace,
                        "after": len(results),
                        "boundary": "exact-match metadata filter; not an ACL engine",
                    }
                )
        if owner is not None:
            before_owner = len(results)
            results = self._filter_by_owner(results, owner, context=context)
            if trace is not None:
                trace["stages"].append(
                    {
                        "stage": "owner_filter",
                        "owner": owner,
                        "before": before_owner,
                        "after": len(results),
                        "boundary": "exact-match owner filter; not an ACL engine",
                    }
                )
        return results

    def _rerank_results(
        self,
        store: Any,
        text: str,
        results: list[SearchResult],
        top_k: int,
        query_vector: Vector | None,
        context: AuthorizationContext,
        trace: dict[str, Any] | None,
        *,
        current: CurrentEvidence | None = None,
    ) -> list[SearchResult]:
        if self._reranker is not None:
            before_rerank = len(results)
            reranker = (
                self._reranker
                if store is self._base_store
                else Reranker(
                    embedding_service=self._embedding_service,
                    weights=self._config.reranker.weights,
                    storage=store,
                    recency_halflife_days=self._config.reranker.recency_halflife_days,
                )
            )
            # A personal update may share no words with the question. Keep
            # its place in the shortlist only if it survived reranking.
            shortlist = top_k * 2
            limit = max(shortlist, len(results)) if current else shortlist
            results = reranker.rerank(text, results, limit, query_vector)
            if current is not None:
                results = current.prioritize(results)[:shortlist]
            if trace is not None:
                trace["stages"].append(
                    {
                        "stage": "rerank",
                        "before": before_rerank,
                        "after": len(results),
                        "weights": dict(self._config.reranker.weights),
                    }
                )
        if self._cross_reranker is not None:
            before_cross = len(results)
            results = self._cross_reranker.rerank(text, results)
            if trace is not None:
                trace["stages"].append(
                    {
                        "stage": "cross_encoder_rerank",
                        "before": before_cross,
                        "after": len(results),
                        "model": self._config.reranker.cross_encoder_model,
                    }
                )
        if results:
            before_injection = len(results)
            results = drop_injection_suspected(
                results,
                self._auth.typed_lookup_for(context),
                risk_registry=self._injection_risks,
            )
            if trace is not None and len(results) != before_injection:
                trace["stages"].append(
                    {
                        "stage": "injection_filter",
                        "before": before_injection,
                        "after": len(results),
                        "boundary": "Drops memories flagged memplex_injection_suspected=true at write time.",
                    }
                )
        return results

    @staticmethod
    def _annotate_final_trace(
        trace: dict[str, Any] | None, results: list[SearchResult]
    ) -> None:
        if trace is None:
            return
        final_ids = {r.func_id for r in results}
        for stage in trace["stages"]:
            refs = stage.get("candidate_refs")
            if refs:
                for ref in refs:
                    ref["in_final"] = ref["id"] in final_ids
        trace["final_results"] = [
            {
                "id": r.func_id,
                "name": r.name,
                "score": r.relevance_score,
                "domain": r.domain,
                "token_estimate": r.token_estimate,
                "source_type": getattr(r.source_type, "value", str(r.source_type)),
            }
            for r in results
        ]

    def _eligible_session_row(self, row: dict, *, context: AuthorizationContext, namespace_filter: Any) -> bool:
        raw_text = str(row.get("raw_text") or "")
        provenance = row.get("provenance")
        # Procedure observations never compete as personal dialogue. Reject
        # these before building or scanning a view of a multi-kilobyte page.
        if (
            bool(row.get("is_trajectory"))
            or (isinstance(provenance, dict) and provenance.get("source_kind") == "trajectory")
            or is_trajectory_text(raw_text)
            or is_trajectory_continuation_chunk(raw_text)
        ):
            return False
        node = _RawParagraphView(row)
        if (not self._auth.is_node_visible(node, context) or self._injection_risks.contains(node.id)
                or not source_is_current(node) or row.get("premise_superseded")
                or row.get("consolidated_into") or node.trust_tier < 3):
            return False
        filters = [namespace_filter] if isinstance(namespace_filter, dict) else namespace_filter
        return not filters or paragraph_matches_namespace(row, filters)

    def _search_sessions(
        self, query: str, subject: str, limit: int, owner: str | None, eligible: Callable[[dict], bool],
        trace: dict[str, Any] | None, *, counting: bool = False,
    ) -> tuple[list[SearchResult], int]:
        search = getattr(self._store, "search_session_evidence", None)
        # The raw view has no owner field. An explicit owner filter uses the
        # existing owner-checked typed candidates on every backend.
        topic = subject or conversation_subject(query)
        full_session_scan = bool(subject or counting)
        if (not topic and not full_session_scan) or not callable(search) or limit <= 0 or owner is not None:
            return [], 0
        try:
            candidates = (
                search(query, limit, eligible)
                if full_session_scan
                else search(query, limit, eligible, conversations_only=True)
            )
            hits = list(candidates)[:limit]
        except Exception:
            logger.warning("Session evidence search unavailable", exc_info=True)
            hits = []
        if trace is not None and (full_session_scan or hits):
            trace["stages"].append({"stage": "session_search", "status": "ok" if hits else "empty",
                                    "candidate_budget": len(hits), "candidates": len(hits)})
        return hits, len(hits)

    def _select_session_evidence(
        self, subject: str, ranked: list[SearchResult], hits: list[SearchResult],
        eligible: Callable[[dict], bool], context: AuthorizationContext,
    ) -> list[SearchResult]:
        if not subject and not hits:
            return ranked
        session_ids = {hit.func_id for hit in hits}
        read = getattr(self._store, "read_context_nodes", None)
        if not callable(read):
            return [hit for hit in ranked if hit.func_id not in session_ids]
        try:
            refs = [hit.report_date_reference for hit in hits if hit.report_date_reference]
            rows = read([hit.func_id for hit in (*hits, *ranked)] + refs)
        except Exception:
            logger.warning("Current session evidence unavailable", exc_info=True)
            return [hit for hit in ranked if hit.func_id not in session_ids]
        heads = [current_hit for hit in hits if (current_hit := _current_session_hit(hit, rows, eligible)) is not None]
        current = []
        sessions = {}
        for hit in ranked:
            node = rows.get(hit.func_id)
            if isinstance(node, dict):
                if node.get("premise_superseded") or node.get("raw_text") != hit.summary:
                    continue
                node = _RawParagraphView(node)
            if (node is None or hit.func_id in session_ids or node.id != hit.func_id
                    or not self._auth.is_node_visible(node, context) or not source_is_current(node)
                    or (node.namespace or {}).get("premise_superseded")):
                continue
            origin = node.origin_session
            if origin and origin != LOCAL_DEVELOPMENT_SUBJECT_ID and node.trust_tier >= 3:
                sessions[hit.func_id] = (node.tenant_id, node.workspace_id, node.owner_subject_id,
                                         (node.provenance or {}).get("agent_id"), origin)
                hit = replace(hit, origin=origin)
            current.append(hit)
        primary = rows.get(current[0].func_id) if not subject and current else None
        if isinstance(primary, (Fact, Preference)) and (
            not primary.source_paragraphs or (primary.provenance or {}).get("extraction") == "factual_capture_v1"
        ):
            # Keep the top independent assertion or verified factual capture in a mixed bank.
            return [current[0], *heads, *session_coverage(current[1:], sessions)]
        return heads + session_coverage(current, sessions)

    @staticmethod
    def _first_pass_confidence(
        text: str,
        results: list[SearchResult],
        query_vector: Vector | None,
    ) -> float:
        """Estimate top-candidate lexical/semantic confidence in [0.0, 1.0]."""
        if not results:
            return 0.0
        q_terms = list(dict.fromkeys(_filter_query_terms(_tokenize_search_text(text))))
        q_norm = (
            sum(x * x for x in query_vector) ** 0.5
            if query_vector
            else 0.0
        )
        best = 0.0
        for hit in results[:3]:
            if q_terms:
                body = f"{hit.name} {hit.summary}"
                doc_terms = set(_tokenize_search_text(body))
                overlap = sum(1 for term in q_terms if term in doc_terms) / len(q_terms)
                best = max(best, overlap)
            vec = getattr(hit, "vector_cache", None)
            if query_vector and q_norm > 0.0 and vec and len(vec) == len(query_vector):
                v_norm = sum(x * x for x in vec) ** 0.5
                if v_norm > 0.0:
                    cos = sum(a * b for a, b in zip(query_vector, vec)) / (q_norm * v_norm)
                    best = max(best, cos)
        return max(0.0, min(1.0, best))

    def _maybe_adaptive_fanout(
        self,
        *,
        text: str,
        retriever: MultiPathRetriever,
        scope: QueryScope,
        top_k: int,
        candidate_budget: int,
        all_results: list[list[SearchResult]],
        filtered_results: list[SearchResult],
        query_vector: Vector | None,
        context: AuthorizationContext,
        namespace_filter: dict[str, str | None] | list[dict[str, str | None]] | None,
        owner: str | None,
        adaptive_expander: Callable[[str], list[str] | None],
        trace: dict[str, Any] | None,
    ) -> list[SearchResult]:
        """Stage-B confidence gate: trigger orchestrated fanout only on weak first-pass hits."""
        threshold = float(getattr(self._config.retrieval, "adaptive_confidence_threshold", 0.25))
        confidence = self._first_pass_confidence(text, filtered_results, query_vector)
        if confidence >= threshold:
            return filtered_results
        reason = "empty_first_pass" if not filtered_results else "low_confidence"
        try:
            extra_subs = adaptive_expander(text)
        except Exception as exc:  # noqa: BLE001 - adaptive expansion degrades cleanly
            logger.debug("adaptive orchestrated expansion failed: %s", exc)
            return filtered_results
        if not extra_subs:
            return filtered_results
        if trace is not None:
            # Replace first-pass post-merge stages so explain output reflects
            # the expanded union pool without duplicating filter entries.
            trace["stages"] = [
                stage
                for stage in trace["stages"]
                if stage.get("stage")
                not in {
                    "merge_deduplicate",
                    "namespace_filter",
                    "owner_filter",
                    "injection_filter",
                }
            ]
        expanded_results = self._orchestrated_fanout(
            retriever,
            extra_subs,
            scope,
            top_k,
            all_results,
            trace,
            trigger=reason,
        )
        merged = MultiPathRetriever.merge_multi_path(expanded_results)
        if trace is not None:
            trace["stages"].append(
                {
                    "stage": "merge_deduplicate",
                    "input_paths": len(expanded_results),
                    "candidate_budget": candidate_budget,
                    "candidates": len(merged),
                }
            )
        return self._apply_post_merge_filters(
            retriever, merged, context, namespace_filter, owner, trace
        )

    def _orchestrated_fanout(
        self,
        retriever: MultiPathRetriever,
        sub_queries: list[str],
        scope: QueryScope,
        top_k: int,
        all_results: list[list[SearchResult]],
        trace: dict[str, Any] | None,
        *,
        trigger: str | None = None,
    ) -> list[list[SearchResult]]:
        """Retrieve per decomposed sub-query and join the union pool.

        Sub-queries ride the same scoped paths and budget discipline as
        the main query; their per-path lists join before merge so
        dedupe/rerank/authorization see one union pool (the semantics
        ``merge_multi_path`` already provides).
        """
        fanout_budget = min(
            max(int(top_k), 8), self._config.retrieval.max_retrieval_budget
        )
        for sub in sub_queries[:3]:
            sub_vector = None
            if self._embedding_service is not None:
                try:
                    sub_vector = self._embedding_service.embed_query(sub)
                except Exception:  # noqa: BLE001 - fan-out degrades to lexical legs
                    sub_vector = None
            all_results.extend(
                self._parallel_scope_search(
                    retriever, sub, scope, fanout_budget, sub_vector, None
                )
            )
        if trace is not None:
            stage_info: dict[str, Any] = {
                "stage": "orchestrated_fanout",
                "sub_queries": len(sub_queries[:3]),
                "fanout_budget": fanout_budget,
                "note": "decomposed sub-queries merged into the union pool",
            }
            if trigger is not None:
                stage_info["trigger"] = trigger
            trace["stages"].append(stage_info)
        return all_results

    def _parallel_scope_search(
        self,
        retriever: MultiPathRetriever,
        text: str,
        scope: QueryScope,
        candidate_budget: int,
        query_vector: Vector | None,
        trace: dict[str, Any] | None,
    ) -> list[list[SearchResult]]:
        """Fan out the scoped retrieval paths under one global budget."""
        # Parallel multi-path retrieval. ``candidate_budget`` is one global
        # budget, not a per-path allowance: otherwise QueryScope.ALL silently
        # triples model-controlled work. Split the budget as evenly as
        # possible; when the budget is smaller than the number of paths, the
        # zero-budget paths are not scheduled.
        searches: list[tuple[str, Any, tuple[Any, ...]]] = []
        if scope in (QueryScope.IMMEDIATE, QueryScope.ALL):
            searches.append(("rag", retriever.rag_search, (query_vector,)))
        if scope in (QueryScope.SYNTHESIS, QueryScope.ALL):
            searches.append(("wiki", retriever.wiki_search, ()))
        if scope in (QueryScope.RELATION, QueryScope.ALL):
            graph_search = retriever.graph_search
            # Clamp at the consumption site: env overrides bypass the
            # dataclass validation, so an out-of-range value must fall
            # back to the historical bounded one-hop behaviour.
            hops = self._config.retrieval.graph_max_hops
            if hops != 1:
                graph_search = partial(
                    retriever.graph_search, max_hops=max(1, min(3, int(hops)))
                )
            searches.append(("graph", graph_search, (query_vector,)))

        per_path, remainder = divmod(candidate_budget, len(searches))
        futures: dict[concurrent.futures.Future, tuple[str, int]] = {}
        with ThreadPoolExecutor(max_workers=len(searches)) as pool:
            for index, (path, search, extra_args) in enumerate(searches):
                path_budget = per_path + (1 if index < remainder else 0)
                if path_budget == 0:
                    continue
                futures[
                    pool.submit(self._timed_path_search, search, text, path_budget, extra_args)
                ] = (
                    path,
                    path_budget,
                )

            all_results: list[list[SearchResult]] = []
            # Merge in path-definition order, never completion order:
            # as_completed ordering is scheduler-dependent, and the
            # downstream merge tie-breaks across path lists, so completion
            # order made retrieval results non-deterministic run to run.
            results_by_path: dict[str, list[SearchResult]] = {}
            stages_by_path: dict[str, dict[str, Any]] = {}
            failed_paths: set[str] = set()
            for future in as_completed(futures):
                path, path_budget = futures[future]
                try:
                    path_results, duration_ms = future.result()
                    results_by_path[path] = path_results
                    if trace is not None:
                        # Candidate refs carry controlled references only
                        # (id/score/rank) -- never memory content.
                        stages_by_path[path] = {
                            "stage": f"{path}_search",
                            "status": "ok" if path_results else "empty",
                            "duration_ms": round(duration_ms, 3),
                            "candidate_budget": path_budget,
                            "candidates": len(path_results),
                            "candidate_refs": [
                                {
                                    "id": r.func_id,
                                    "score": r.relevance_score,
                                    "rank": rank,
                                }
                                for rank, r in enumerate(path_results, start=1)
                            ],
                        }
                        if not path_results:
                            stages_by_path[path]["degraded_reason"] = "path returned no candidates"
                except Exception as exc:  # noqa: BLE001 - logged degradation path
                    logger.warning("Search path %s failed: %s", path, exc)
                    failed_paths.add(path)
                    if trace is not None:
                        stages_by_path[path] = {
                            "stage": f"{path}_search",
                            "status": "failed",
                            "error": str(exc),
                            "degraded_reason": str(exc),
                            "candidate_budget": path_budget,
                            "candidates": 0,
                            "candidate_refs": [],
                        }

            # Deterministic emission: definition order of `searches`.
            for path, _, _ in searches:
                if path in results_by_path:
                    all_results.append(results_by_path[path])
            if trace is not None:
                trace["stages"].extend(
                    stages_by_path[path]
                    for path, _, _ in searches
                    if path in stages_by_path or path in failed_paths
                )

        if scope == QueryScope.RELATION:
            self._backfill_sparse_relation(
                retriever=retriever,
                text=text,
                candidate_budget=candidate_budget,
                query_vector=query_vector,
                graph_hits=results_by_path.get("graph"),
                graph_stage=stages_by_path.get("graph"),
                all_results=all_results,
                trace=trace,
            )

        return all_results

    def _backfill_sparse_relation(
        self,
        *,
        retriever: MultiPathRetriever,
        text: str,
        candidate_budget: int,
        query_vector: Vector | None,
        graph_hits: list[SearchResult] | None,
        graph_stage: dict[str, Any] | None,
        all_results: list[list[SearchResult]],
        trace: dict[str, Any] | None,
    ) -> None:
        """Backfill unused budget via ``rag_search`` when ``RELATION`` hits an unlinked graph.

        ``graph_search`` caps seeds at 3 and spends the rest of its budget on
        neighbor hops; on corpora with no graph edges that leaves at most 3
        results. Reassigning the unreturned budget to ``rag_search`` keeps the
        total retrieval budget strictly within ``candidate_budget``.
        """
        if graph_hits is None or len(graph_hits) > 3:
            return
        remaining_budget = candidate_budget - len(graph_hits)
        if remaining_budget <= 0:
            return
        try:
            rag_hits, duration_ms = self._timed_path_search(
                retriever.rag_search, text, remaining_budget, (query_vector,)
            )
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.warning("Relation fallback rag search failed: %s", exc)
            return
        if not rag_hits:
            return
        all_results.append(rag_hits)
        if trace is not None:
            if graph_stage is not None:
                graph_stage["candidate_budget"] = len(graph_hits)
            trace["stages"].append(
                {
                    "stage": "rag_search",
                    "status": "ok",
                    "duration_ms": round(duration_ms, 3),
                    "candidate_budget": remaining_budget,
                    "candidates": len(rag_hits),
                    "candidate_refs": [
                        {"id": r.func_id, "score": r.relevance_score, "rank": rank}
                        for rank, r in enumerate(rag_hits, start=1)
                    ],
                }
            )

    @staticmethod
    def _timed_path_search(
        search: Callable[..., list[SearchResult]],
        text: str,
        path_budget: int,
        extra_args: tuple[Any, ...],
    ) -> tuple[list[SearchResult], float]:
        """Run one path search and report its wall-clock duration in ms."""
        started = time.perf_counter()
        results = search(text, path_budget, *extra_args)
        return results, (time.perf_counter() - started) * 1000.0

    @staticmethod
    def _collect_window_hits(
        low_summary: str,
        terms: list[str],
        start: int,
        end: int,
        *,
        low_head: str,
        low_tail: str = "",
        require_exclusive: bool = False,
    ) -> list[tuple[int, float, str]]:
        hits: list[tuple[int, float, str]] = []
        for term in dict.fromkeys(terms):
            in_kept = term in low_head or (bool(low_tail) and term in low_tail)
            if require_exclusive and in_kept:
                continue
            weight = 0.4 if in_kept else 1.5
            pos = low_summary.find(term, start, end)
            count = 0
            while pos != -1 and count < 24:
                hits.append((pos, weight, term))
                count += 1
                pos = low_summary.find(term, pos + len(term), end)
        hits.sort()
        return hits

    @staticmethod
    def _best_cluster_start(
        hits: list[tuple[int, float, str]], window_len: int
    ) -> int | None:
        best_score = 0.0
        best_pos: int | None = None
        span = max(80, window_len)
        for idx, (p0, _, _) in enumerate(hits):
            seen: set[str] = set()
            score = 0.0
            for pj, wj, tj in hits[idx:]:
                if pj - p0 > span:
                    break
                if tj not in seen:
                    seen.add(tj)
                    score += wj
            if score > best_score:
                best_score = score
                best_pos = p0
        return best_pos

    @staticmethod
    def _find_middle_anchor(
        summary: str, query: str, head_limit: int, tail_start: int
    ) -> int | None:
        """Locate the densest cluster of query tokens appearing only in the excised middle."""
        if not query or tail_start <= head_limit:
            return None
        terms = [t for t in _filter_query_terms(_tokenize_search_text(query)) if len(t) >= 3]
        if not terms:
            return None
        low_summary = summary.lower()
        hits = QueryPipeline._collect_window_hits(
            low_summary,
            terms,
            head_limit,
            tail_start,
            low_head=low_summary[:head_limit],
            low_tail=low_summary[tail_start:],
            require_exclusive=True,
        )
        return QueryPipeline._best_cluster_start(hits, window_len=400)

    @staticmethod
    def excerpt_summary_for_query(
        summary: str, query: str, max_chars: int = 1500
    ) -> str:
        """Extract a bounded, query-anchored excerpt from a long summary.

        Preserves the opening header/context prefix plus the highest-density
        query-matching window beyond the prefix (falling back to the leading
        *max_chars* rather than low-priority trailing navigation chrome).
        """
        if max_chars <= 0:
            return ""
        if len(summary) <= max_chars:
            return summary
        if not query or max_chars < 60:
            return summary[:max_chars]
        terms = [t for t in _filter_query_terms(_tokenize_search_text(query)) if len(t) >= 3]
        if not terms:
            return summary[:max_chars]
        marker = "\n...\n"
        head_len = min(650, max_chars // 2)
        rem = max_chars - head_len - len(marker)
        if rem < 80:
            return summary[:max_chars]
        low_summary = summary.lower()
        hits = QueryPipeline._collect_window_hits(
            low_summary,
            terms,
            head_len,
            len(summary),
            low_head=low_summary[:head_len],
            require_exclusive=False,
        )
        best_pos = QueryPipeline._best_cluster_start(hits, window_len=max(120, rem - 80))
        if best_pos is None:
            return summary[:max_chars]
        win_start = max(head_len, best_pos - 120)
        win_end = min(len(summary), win_start + rem)
        win_start = max(head_len, win_end - rem)
        if win_start <= head_len:
            return summary[:max_chars]
        return summary[:head_len] + marker + summary[win_start:win_end]

    @staticmethod
    def _truncate_summary_to_budget(
        summary: str, max_tokens: int, query: str = ""
    ) -> str:
        """Bound an oversized summary to strictly fit ``max_tokens``.

        Preserves head + tail by default; when *query* matches content only
        inside the excised middle of a long trajectory, preserves head +
        query-anchored middle window + tail within the same strict ceiling.
        """
        max_chars = max(0, max_tokens * 4 - 1)
        if max_chars <= 0:
            return ""
        if len(summary) <= max_chars:
            return summary
        marker = "\n...\n" if max_chars >= 20 else ("..." if max_chars >= 8 else "")
        if not marker:
            return summary[:max_chars]
        available = max_chars - len(marker)
        head = (available + 1) // 2
        tail = available - head
        if query and max_chars >= 60:
            anchor = QueryPipeline._find_middle_anchor(
                summary, query, head, len(summary) - tail
            )
            if anchor is not None:
                three_avail = max_chars - 2 * len(marker)
                h_len = (three_avail * 3) // 10
                t_len = (three_avail * 3) // 10
                m_len = three_avail - h_len - t_len
                mid_start = max(h_len, min(anchor - m_len // 2, len(summary) - t_len - m_len))
                mid_end = mid_start + m_len
                if h_len < mid_start and mid_end < len(summary) - t_len:
                    return (
                        summary[:h_len]
                        + marker
                        + summary[mid_start:mid_end]
                        + marker
                        + summary[len(summary) - t_len :]
                    )
        return summary[:head] + marker + (summary[len(summary) - tail :] if tail > 0 else "")

    @staticmethod
    def _apply_token_budget(
        results: list[SearchResult],
        max_tokens: int,
        trace: dict[str, Any] | None,
        *,
        query: str = "",
        session_ids: set[str] | None = None,
    ) -> tuple[list[SearchResult], int, bool]:
        """Greedy token-budget truncation by relevance order.

        Never mutates caller ``SearchResult`` objects in place. If the
        top-ranked result alone exceeds ``max_tokens`` because its summary is
        oversized (e.g. long enterprise trajectories/sessions), preserve a
        bounded excerpt that fits strictly within ``max_tokens`` instead of
        dropping the result set to ``[]``.
        """
        truncated = False
        used = 0
        if max_tokens > 0:
            if session_ids:
                results, truncated = fit_session_reports(results, session_ids, query, max_tokens)
            kept: list[SearchResult] = []
            for r in results:
                summary_est = len(r.summary) // 4 + 1
                est = max(r.token_estimate, summary_est)
                if used + est <= max_tokens:
                    kept.append(r if r.token_estimate == est else replace(r, token_estimate=est))
                    used += est
                elif not kept and r.summary and summary_est > max_tokens and est == summary_est:
                    bounded = QueryPipeline._truncate_summary_to_budget(
                        r.summary, max_tokens, query=query
                    )
                    bounded_est = len(bounded) // 4 + 1
                    if bounded and bounded_est <= max_tokens:
                        kept.append(replace(r, summary=bounded, token_estimate=bounded_est))
                        used += bounded_est
                    truncated = True
                else:
                    truncated = True
            results = kept
        else:
            used = sum(r.token_estimate for r in results)
        if trace is not None:
            trace["stages"].append(
                {
                    "stage": "token_budget",
                    "max_tokens": max_tokens,
                    "tokens_used": used,
                    "truncated": truncated,
                    "after": len(results),
                }
            )
        return results, used, truncated

    def _filter_by_owner(
        self,
        results: list[SearchResult],
        owner: str,
        *,
        context: AuthorizationContext,
    ) -> list[SearchResult]:
        """Keep only results whose stored node is owned by *owner*.

        The node's ``owner`` is resolved through the typed-node facade
        (Function first, then the optional Fact/Preference APIs). Nodes
        without an owner never match. Lookup failures keep the result --
        a store hiccup must not silently drop legitimate memory (same
        availability posture as the injection filter).
        """
        kept: list[SearchResult] = []
        for r in results:
            try:
                lookup = self._auth.typed_lookup_for(context)
                node = lookup.get(r.func_id)
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("owner filter: lookup failed for %s, keeping result: %s", r.func_id, exc)
                node = None
            if node is None:
                kept.append(r)
                continue
            if getattr(node, "owner", None) == owner:
                kept.append(r)
        return kept


def _current_session_hit(hit: SearchResult, rows: dict, eligible: Callable[[dict], bool]) -> SearchResult | None:
    row = rows.get(hit.func_id)
    if not isinstance(row, dict) or row.get("id") != hit.func_id or row.get("raw_text") != hit.summary or not eligible(row):
        return None
    if not hit.report_date_reference:
        return replace(hit, source_reported_at=None) if hit.source_reported_at is not None else hit
    witness = rows.get(hit.report_date_reference)
    stamp = None
    if isinstance(witness, dict) and witness.get("id") == hit.report_date_reference and eligible(witness):
        stamp = verified_report_date(row, witness)
    return replace(hit, report_date_reference=hit.report_date_reference if stamp else None, source_reported_at=stamp)
