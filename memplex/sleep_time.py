"""Sleep-time compute (Letta-style idle-time maintenance and precompute).

A daemon that waits for sustained idle (background worker queue empty for
``idle_grace_seconds``) and then, once per ``interval_seconds``:

1. Runs the :meth:`~memplex.service.MemplexService.improve` maintenance
   pass (fact dedupe / expiry / index rebuild).
2. **Precomputes inferences** for the hottest memories: for the top-K
   functions by ``access_count``, resolves their graph neighbourhood and
   pins compact association summaries into the working-memory tier as
   ``[SLEEP-TIME]`` entries — so the next recall surfaces rehearsed
   associations without touching the retrieval pipeline at query time.

Off by default (``sleep_time.enabled``); ``run_once()`` is synchronous and
side-effect-reported for testability. The daemon never raises into the
host: every phase is fail-soft with a debug trace.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import logging
import os
import threading
import time
from collections.abc import Callable
from typing import Any

from memplex.llm.providers.rule_based import RuleBasedProvider

logger = logging.getLogger(__name__)

_SLEEP_PREFIX = "[SLEEP-TIME]"


class SleepTimeAgent:
    """Idle-triggered maintenance + inference precompute daemon."""

    def __init__(
        self,
        service: Any,
        *,
        interval_seconds: float = 3600.0,
        idle_grace_seconds: float = 300.0,
        precompute_top_k: int = 20,
    ) -> None:
        self._service = service
        self._interval = max(1.0, float(interval_seconds))
        self._idle_grace = max(0.0, float(idle_grace_seconds))
        self._top_k = max(1, int(precompute_top_k))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_report: dict[str, Any] = {}

    # ── Public lifecycle ─────────────────────────────────────────────

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="memplex-sleep-time", daemon=True
        )
        self._thread.start()
        logger.info("SleepTimeAgent started (interval=%ss)", self._interval)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._thread = None

    # ── Idle detection ───────────────────────────────────────────────

    def _idle_since(self) -> float:
        """Monotonic timestamp since which the worker queue has been empty."""
        try:
            if self._service._worker.queue_depth > 0:
                return -1.0
        except Exception:  # noqa: BLE001 - best-effort fallback value
            return -1.0
        return time.monotonic()  # caller pairs this with a grace window

    def _run_loop(self) -> None:
        idle_mark: float | None = None
        while not self._stop_event.wait(1.0):
            try:
                if self._service._worker.queue_depth > 0:
                    idle_mark = None
                    continue
                now = time.monotonic()
                if idle_mark is None:
                    idle_mark = now
                if now - idle_mark < self._idle_grace:
                    continue
                # Sustained idle reached: run one pass, then back off.
                self.run_once()
                idle_mark = None
                self._stop_event.wait(self._interval)
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("sleep-time pass failed (will retry): %s", exc)
                idle_mark = None
                self._stop_event.wait(self._interval)

    # ── The pass itself (synchronous, testable) ──────────────────────

    def run_once(self) -> dict[str, Any]:
        report: dict[str, Any] = {
            "improved": {},
            "pinned_inferences": 0,
            "consolidated": {},
            "premises_resolved": {"enabled": False, "superseded": 0},
        }
        try:
            report["improved"] = self._service.improve()
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("sleep-time improve failed: %s", exc)
        try:
            report["pinned_inferences"] = self._precompute_inferences()
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("sleep-time inference precompute failed: %s", exc)
        try:
            report["consolidated"] = self._consolidate_memory()
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("sleep-time consolidation failed: %s", exc)
        try:
            report["premises_resolved"] = self._resolve_premises()
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("sleep-time premise resolution failed: %s", exc)
        if os.environ.get("MEMPLEX_ENTITY_HUBS", "").strip() == "1":
            try:
                report["entity_hubs"] = self._build_entity_hubs()
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("sleep-time entity hubs failed: %s", exc)
        if (
            os.environ.get("MEMPLEX_OPENIE_GRAPH", "").strip().lower() in {"1", "true", "yes"}
            or getattr(getattr(self._service, "_config", None), "graph", None) is not None
            and bool(getattr(self._service._config.graph, "openie_enabled", False))
        ):
            try:
                report["openie_graph"] = self._build_openie_graph()
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("sleep-time openie graph failed: %s", exc)
        if os.environ.get("MEMPLEX_RUNBOOK_REFLECTION", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            try:
                report["runbook_reflection"] = self._reflect_trajectories()
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("sleep-time runbook reflection failed: %s", exc)
        try:
            backfill_report = self._backfill_missing_embeddings()
            if backfill_report is not None:
                report["embeddings_backfilled"] = backfill_report
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("sleep-time embedding backfill failed: %s", exc)
        self.last_report = report
        return report

    def _backfill_missing_embeddings(self) -> dict[str, int] | None:
        from memplex.auth import local_development_context

        store = self._service._store_for(local_development_context())
        backfill = getattr(store, "backfill_missing_embeddings", None)
        if not callable(backfill):
            return None
        return dict(backfill(limit=100))

    def _build_openie_graph(self) -> dict[str, Any]:
        from memplex.auth import local_development_context
        from memplex.processing.openie import build_openie_graph

        sync_complete = self._real_sync_complete()
        store = self._service._store_for(local_development_context())
        return build_openie_graph(
            store,
            sync_complete,
            allow_deterministic=True,
            persist_facts=True,
        ).to_dict()

    def _reflect_trajectories(self) -> dict[str, Any]:
        from memplex.auth import local_development_context
        from memplex.processing.runbook_reflection import reflect_trajectories

        sync_complete = self._real_sync_complete()
        store = self._service._store_for(local_development_context())
        return reflect_trajectories(
            store,
            sync_complete,
            allow_deterministic=True,
        ).to_dict()

    def _real_sync_complete(self) -> Callable[[str], str] | None:
        llm = getattr(self._service, "_llm", None)
        provider = getattr(llm, "llm", llm) if llm is not None else None
        providers = getattr(provider, "_providers", None)
        is_rule_only = provider is None or isinstance(provider, RuleBasedProvider) or (
            isinstance(providers, (list, tuple))
            and all(isinstance(p, RuleBasedProvider) for p in providers)
        )
        complete_fn = None if is_rule_only else getattr(provider, "complete", None)
        return self._wrap_sync_complete(complete_fn) if callable(complete_fn) else None

    def _build_entity_hubs(self) -> dict[str, Any]:
        from memplex.auth import local_development_context
        from memplex.entity_hubs import _deterministic_mode_enabled, build_entity_hubs

        sync_complete = self._real_sync_complete()
        if sync_complete is None and not _deterministic_mode_enabled(False):
            return {"enabled": True, "hubs": 0, "created": [], "note": "no_llm"}

        store = self._service._store_for(local_development_context())
        return build_entity_hubs(store, sync_complete).to_dict()

    def _resolve_premises(self) -> dict[str, Any]:
        if os.environ.get("MEMPLEX_PREMISE_RESOLUTION", "").strip().lower() not in {
            "1",
            "true",
            "yes",
        }:
            return {"enabled": False, "superseded": 0}

        llm = getattr(self._service, "_llm", None)
        provider = getattr(llm, "llm", llm) if llm is not None else None
        providers = getattr(provider, "_providers", None)
        is_rule_only = provider is None or isinstance(provider, RuleBasedProvider) or (
            isinstance(providers, (list, tuple))
            and all(isinstance(p, RuleBasedProvider) for p in providers)
        )
        complete_fn = None if is_rule_only else getattr(provider, "complete", None)
        if not callable(complete_fn):
            return {"enabled": True, "superseded": 0, "skipped_reason": "no_llm"}

        from memplex.auth import local_development_context
        from memplex.premise_resolution import resolve_premises

        sync_complete = self._wrap_sync_complete(complete_fn)
        store = self._service._store_for(local_development_context())
        embedder = getattr(self._service, "_embedding_service", None)
        superseded = resolve_premises(store, sync_complete, embedder=embedder)
        return {"enabled": True, "superseded": superseded}

    @staticmethod
    def _wrap_sync_complete(complete_fn: Callable[[str], Any]) -> Callable[[str], str]:
        def _sync_complete(prompt: str) -> str:
            result = complete_fn(prompt)
            if not inspect.isawaitable(result):
                return str(result)

            async def _await_result() -> Any:
                return await result

            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return str(asyncio.run(_await_result()))

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return str(pool.submit(asyncio.run, _await_result()).result())

        return _sync_complete

    def _consolidate_memory(self) -> dict[str, Any]:
        # ADR-013 F3: episodic -> sustained promotion + forgetting, the
        # same authorized-facade scan pattern as the inference precompute.
        # Disabled-by-default in the module (MEMPLEX_CONSOLIDATION=1).
        from memplex.auth import local_development_context
        from memplex.consolidation import consolidate

        context = local_development_context()
        store = self._service._store_for(context)
        return consolidate(store).to_dict()

    def _precompute_inferences(self) -> int:
        working_memory = getattr(self._service, "_working_memory", None)
        if working_memory is None:
            return 0
        # V3 fix: scan through the authorization gate's store facade (the
        # local-development principal), never the raw base store —
        # production nodes outside the local tenant are filtered before
        # their names can reach the hot-context tier.
        from memplex.auth import local_development_context

        context = local_development_context()
        store = self._service._store_for(context)
        try:
            functions: list = list(store.list_functions(limit=100000))
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("sleep-time list_functions failed: %s", exc)
            return 0
        functions.sort(
            key=lambda f: getattr(f, "access_count", 0) or 0, reverse=True
        )
        hot = [f for f in functions if (getattr(f, "access_count", 0) or 0) > 0][
            : self._top_k
        ]
        pinned = 0
        for func in hot:
            neighbours = self._neighbour_names(store, func.id)
            if not neighbours:
                continue
            summary = (
                f"{_SLEEP_PREFIX} '{func.name}' is graph-adjacent to: "
                + ", ".join(neighbours[:5])
            )
            working_memory.add(
                f"sleep:{func.id}",
                summary,
                category="note",
                pinned=False,
                # Scope to the local-development workspace (V3 fix):
                # sleep-time inferences stay inside their workspace's
                # hot-context tier and never leak cross-workspace.
                scope="tenant:local",
            )
            pinned += 1
        return pinned

    @staticmethod
    def _neighbour_names(store: Any, func_id: str) -> list[str]:
        """One-hop graph neighbours of *func_id* via the store's graph API.

        The store contract is ``get_graph(func_ids: Optional[List[str]])``
        returning the induced sub-graph (requested nodes + connecting
        edges); neighbours come from the edge endpoints.
        """
        try:
            data = store.get_graph([func_id])
        except Exception:  # noqa: BLE001 - best-effort fallback value
            return []
        names: list[str] = []
        for edge in getattr(data, "edges", None) or []:
            source = getattr(edge, "source", None)
            target = getattr(edge, "target", None)
            other = target if source == func_id else source if target == func_id else None
            if other is None:
                continue
            neighbour = store.get(other) if hasattr(store, "get") else None
            name = getattr(neighbour, "name", None) or other
            names.append(str(name))
        return names[:8]
