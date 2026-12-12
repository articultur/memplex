"""MemplexService -- unified user-facing entry point.

Orchestrates intent detection -> multi-path retrieval -> Rerank -> return.
Users call ``service.query(text)`` and never need to know about scopes,
retrieval paths, or ranking internals.

Usage::

    from memplex import MemplexService

    svc = MemplexService()          # uses default config
    svc.start()                    # start background worker

    result = svc.query("登录函数在哪")
    for r in result.results:
        print(r.name, r.relevance_score)

    svc.stop()
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import threading
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timezone
from pathlib import Path
from threading import Condition, RLock
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Optional, cast

from memplex.auth import (
    AuthorizationContext,
    MemoryNotFoundError,
    PrincipalRegistry,
    bind_node_identity,
    resolve_environment_authorization,
)
from memplex.authorization import (
    AuthorizationGate,
    _RawParagraphView,
    _SnapshotAuthorization,
    _TypedNodeLookup,
)
from memplex.capture_identity import (
    capture_scopes_match,
    capture_source_hint,
    scope_captured_data,
)
from memplex.compaction import CompactionPipeline
from memplex.config import MemplexConfig, load_config, validate_deployment_contract
from memplex.context import (
    MAX_CONTEXT_CANDIDATES,
    ContextAssembly,
    ContextCandidate,
    ContextCandidateCache,
)
from memplex.context import (
    assemble_context as _assemble_context,
)
from memplex.core import CoreEngine
from memplex.intent import classify_orchestration_trigger, detect_scope_by_keywords
from memplex.intent import detect_memory_type as _detect_memory_type
from memplex.llm import LLMEnhancer
from memplex.llm.injection_guard import (
    IndirectInjectionGuard,
    InjectionRiskRegistry,
    InjectionScanCounter,
)
from memplex.llm.provider import create_provider
from memplex.llm.providers.rule_based import RuleBasedProvider
from memplex.models import (
    CompactionResult,
    CompactionScope,
    EnhancedQuery,
    ExtractedData,
    Fact,
    FeedbackVerdict,
    Function,
    MemoryFeedback,
    MemoryNode,
    Observation,
    Preference,
    QueryResult,
    QueryScope,
    SearchResult,
    SourceDocument,
    SourceType,
    UpdateResult,
)
from memplex.processing.graph_builder import GraphBuilder
from memplex.query_pipeline import QueryPipeline
from memplex.retrieval.embedding import EmbeddingService, Vector
from memplex.retrieval.multi_path import MultiPathRetriever
from memplex.retrieval.reranker import CrossEncoderReranker, Reranker
from memplex.retrieval.session_evidence import has_dialogue_texts
from memplex.storage import MemoryStore, create_store
from memplex.storage.feedback import FeedbackStore, create_feedback_store
from memplex.storage.migrations.runner import VectorCapabilityRequest
from memplex.storage.pool import (
    PostgresStorageResources,
    PostgresSyncStorageResources,
)
from memplex.sync_repository import SyncCapturePolicy
from memplex.worker import BackgroundTask, BackgroundWorker

if TYPE_CHECKING:
    from memplex.sync_dispatcher import PullResult
    from memplex.sync_protocol import SyncDrainResult

logger = logging.getLogger(__name__)

# Optional callback registered by the HTTP adapter at startup so the
# service health surface can report the SSE subscriber count without a
# reverse domain→adapter import. Returns int; never raises.
_sse_subscriber_count_provider: Callable[[], int] | None = None


def register_sse_subscriber_count_provider(provider: Callable[[], int]) -> None:
    """Register the adapter-owned SSE subscriber-count callback.

    Host adapters (the HTTP API) call this once at startup so the service
    health surface (:meth:`MemplexService._sync_health`) can report the SSE
    subscriber count without a reverse domain→adapter import. *provider*
    must return an ``int``; the health surface fails closed to ``0`` if it
    raises. Replaces any previously registered provider.
    """
    global _sse_subscriber_count_provider
    _sse_subscriber_count_provider = provider


# ── Helper ─────────────────────────────────────────────────────────────


def _package_version() -> str:
    """Resolve Memplex version, preferring source-tree pyproject metadata."""
    try:
        import tomllib

        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        if pyproject.exists():
            project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
            if project.get("name") == "memplex" and project.get("version"):
                return str(project["version"])
    except Exception as exc:  # noqa: BLE001 - logged degradation path
        logger.debug("pyproject version resolution failed, falling back to importlib: %s", exc)

    from importlib.metadata import version as pkg_version

    return pkg_version("memplex")


# ``_detect_memory_type`` is imported from ``memplex.intent`` (see import
# block above) and re-exported here under its original underscored name so
# that ``from memplex.service import _detect_memory_type`` keeps working.
# ``MemplexService._detect_memory_type`` (the bound staticmethod at the
# bottom of this file) forwards to the same implementation.
# ``_TypedNodeLookup`` and the authorization/ACL visibility logic are
# imported from ``memplex.authorization`` above and re-exported here so
# existing ``from memplex.service import _TypedNodeLookup`` imports keep
# working.


class _CommittedContextLookup:
    """One request's committed snapshot plus bounded lazy source lineage.

    The initial batch preserves the storage backend's error semantics. A
    lineage lookup failure withholds the dependent candidate, and remembers
    that failure for every other candidate sharing the same source.
    """

    def __init__(
        self, reader: Callable[[Sequence[str]], Mapping[str, Any]], ids: Sequence[str],
    ) -> None:
        self._reader = reader
        self._nodes = dict(reader(ids))
        self._read_ids = set(ids)
        self._errors: set[str] = set()
        self._lineage_reads = 0
        self.failure_reason = ""

    def get(self, memory_id: str) -> Any:
        if memory_id not in self._read_ids:
            if self._lineage_reads >= MAX_CONTEXT_CANDIDATES:
                self.failure_reason = "lineage_limit"
                return None
            self._lineage_reads += 1
            self._read_ids.add(memory_id)
            try:
                self._nodes[memory_id] = self._reader((memory_id,)).get(memory_id)
            except Exception:  # noqa: BLE001 - failed lineage cannot authorize a candidate
                self._errors.add(memory_id)
        if memory_id in self._errors:
            self.failure_reason = "lookup_error"
            return None
        try:
            node = self._nodes.get(memory_id)
            if isinstance(node, dict):
                node = _RawParagraphView(node)
                self._nodes[memory_id] = node
            if (not memory_id or not isinstance(node, (MemoryNode, _RawParagraphView))
                    or node.id != memory_id):
                self.failure_reason = "missing"
                return None
            return node
        except Exception:  # noqa: BLE001 - malformed current source fails closed
            self._errors.add(memory_id)
            self.failure_reason = "lookup_error"
            return None


# ── Persistent async loop runner for sync-to-async LLM calls ────────────


class _AsyncLoopRunner:
    """Lazily-started daemon thread running one persistent asyncio event loop.

    Persistent async HTTP clients (``httpx.AsyncClient`` inside ``AsyncOpenAI`` /
    ``AsyncAnthropic``) bind keep-alive sockets to the event loop that opened
    them. Running ``asyncio.run()`` per query closes the loop after each call
    and causes ``RuntimeError: Event loop is closed`` on subsequent calls.
    Reusing one dedicated loop across the service's lifetime keeps pooled
    connections healthy and works identically from sync threads or active loops.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._thread_ident: int | None = None

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if (
                self._loop is not None
                and not self._loop.is_closed()
                and self._thread is not None
                and self._thread.is_alive()
            ):
                return self._loop
            ready = threading.Event()
            holder: list[asyncio.AbstractEventLoop] = []

            def _worker() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._thread_ident = threading.get_ident()
                holder.append(loop)
                ready.set()
                try:
                    loop.run_forever()
                finally:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(
                            asyncio.gather(*pending, return_exceptions=True)
                        )
                    loop.run_until_complete(loop.shutdown_asyncgens())
                    loop.close()

            thread = threading.Thread(
                target=_worker, name="memplex-async-llm", daemon=True
            )
            thread.start()
            ready.wait()
            self._loop = holder[0]
            self._thread = thread
            return self._loop

    def run(self, coro_factory: Callable[[], Any], *, timeout: float) -> Any:
        """Execute *coro_factory()* on the persistent loop with a hard timeout."""

        async def _bounded() -> Any:
            return await asyncio.wait_for(coro_factory(), timeout=timeout)

        # Avoid self-deadlock if invoked reentrantly from the loop thread itself.
        if self._thread_ident is not None and threading.get_ident() == self._thread_ident:
            return MemplexService._run_coro_sync(coro_factory, timeout=timeout)

        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(_bounded(), loop)
        try:
            return future.result(timeout=timeout + 1.0)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise TimeoutError("async LLM call timed out") from exc

    def close(self) -> None:
        """Stop the loop and join the daemon thread cleanly (idempotent)."""
        with self._lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
            self._thread_ident = None
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive() and threading.get_ident() != thread.ident:
            thread.join(timeout=2.0)


# ── MemplexService ──────────────────────────────────────────────────────


class MemplexService:
    """Unified user-facing entry point for Memplex.

    Responsibilities:
        Intent detection -> multi-path retrieval -> Rerank -> return.

    Does **not** hold data; delegates to ``MemoryStore``,
    ``EmbeddingService``, ``Reranker``, ``LLMEnhancer``,
    ``BackgroundWorker``, and ``CompactionPipeline``.

    Parameters
    ----------
    config:
        Full :class:`MemplexConfig`.  When ``None``, loaded via
        :func:`load_config`.
    """

    def __init__(self, config: MemplexConfig | None = None) -> None:
        from memplex.operations import RuntimeLifecycle

        self._config = config or load_config()
        cfg = self._config
        self._context_prefetch_cache = ContextCandidateCache()
        # Authorization gate is constructed early because store construction
        # (below) already needs the production-profile check. Stores are
        # resolved lazily via providers so the gate always reads the service's
        # current ``store`` / ``_feedback_store`` (never a stale snapshot).
        from memplex.sleep_time import SleepTimeAgent
        from memplex.working_memory import WorkingMemory

        self._sleep_time = SleepTimeAgent(
            self,
            interval_seconds=cfg.sleep_time.interval_seconds,
            idle_grace_seconds=cfg.sleep_time.idle_grace_seconds,
            precompute_top_k=cfg.sleep_time.precompute_top_k,
        )
        self._working_memory = (
            WorkingMemory(
                max_entries=cfg.working_memory.max_entries,
                default_ttl_seconds=cfg.working_memory.default_ttl_seconds,
            )
            if cfg.working_memory.enabled
            else None
        )

        self._auth = AuthorizationGate(
            cfg, lambda: self.store, lambda: self._feedback_store
        )
        validate_deployment_contract(cfg)
        self._lifecycle_condition = Condition(RLock())
        self._async_runner = _AsyncLoopRunner()
        weakref.finalize(self, self._async_runner.close)
        self._postgres_resource_close_state = "open"
        self._postgres_resource_close_error: BaseException | None = None
        self._service_stop_state = "open"
        self._service_stop_error: BaseException | None = None
        self._service_stop_result: dict[str, object] | None = None
        self._sync_dispatcher: Any | None = None
        self._runtime_lifecycle = RuntimeLifecycle()

        # ── Resolve backend ("lite" and "postgres" are implemented;
        #    "standard"/"enterprise" map to lite inside create_store) ──
        _implemented_backends = {"lite", "postgres"}
        backend = cfg.storage.backend
        if backend not in _implemented_backends:
            logger.warning(
                "Storage backend %r not available, falling back to 'lite'",
                backend,
            )
            backend = "lite"

        # ── Storage ─────────────────────────────────────────────
        self._postgres_resources: (
            PostgresStorageResources | PostgresSyncStorageResources | None
        ) = None
        storage_kwargs: dict[str, Any] = {}
        if backend == "postgres":
            vector_dim = int(os.environ.get("MEMPLEX_PGVECTOR_DIM", "0") or 0)
            vector_policy: Literal["required", "best_effort", "disabled"] = (
                "disabled" if vector_dim == 0 else
                ("required" if self._is_production_profile() else "best_effort")
            )
            storage_path = str(cfg.storage.path)
            if cfg.sync.enabled:
                migration_dsn = cfg.storage.migration_dsn
                inbound_dsn = cfg.storage.inbound_dsn
                if type(migration_dsn) is not str or not migration_dsn.strip():
                    raise ValueError("sync-enabled storage requires a non-empty migration DSN")
                if type(inbound_dsn) is not str or not inbound_dsn.strip():
                    raise ValueError("sync-enabled inbound DSN is required")
                self._postgres_resources = PostgresSyncStorageResources(
                    app_dsn=storage_path,
                    migration_dsn=migration_dsn,
                    inbound_dsn=inbound_dsn,
                )
            else:
                self._postgres_resources = PostgresStorageResources(
                    dsn=storage_path,
                    migration_dsn=cfg.storage.migration_dsn,
                )
            self._postgres_resources.ensure_ready(
                request=VectorCapabilityRequest(dim=vector_dim, policy=vector_policy),
                deployment_profile=str(cfg.deployment.profile),
            )
            storage_kwargs["ready_pool"] = self._postgres_resources.ready_pool
            if cfg.sync.enabled:
                # Constructed as PostgresSyncStorageResources above under the
                # same condition; the intervening ensure_ready() call clears
                # mypy's assignment narrowing. cast is a runtime no-op.
                storage_kwargs["inbound_executor"] = cast(
                    PostgresSyncStorageResources, self._postgres_resources
                ).executor
                storage_kwargs["sync_capture_policy"] = SyncCapturePolicy(
                    "required",
                    local_node_id=cfg.sync.node_id,
                )
                storage_kwargs["sync_max_attempts"] = cfg.sync.max_attempts
                storage_kwargs["sync_snapshot_ttl_seconds"] = (
                    cfg.sync.cursor_ttl_seconds
                )
                storage_kwargs["sync_max_snapshot_items"] = (
                    cfg.sync.max_snapshot_items
                )
                storage_kwargs["sync_max_active_snapshots_per_tenant"] = (
                    cfg.sync.max_active_snapshots_per_tenant
                )
                storage_kwargs["sync_max_active_snapshots_per_remote"] = (
                    cfg.sync.max_active_snapshots_per_remote
                )
                storage_kwargs["sync_snapshot_create_timeout_seconds"] = (
                    cfg.sync.snapshot_create_timeout_seconds
                )
                storage_kwargs["sync_consumer_ttl_seconds"] = (
                    cfg.sync.consumer_ttl_seconds
                )
                storage_kwargs["sync_retention_min_seconds"] = (
                    cfg.sync.retention_min_seconds
                )
        elif cfg.sync.enabled:
            storage_kwargs["sync_capture_policy"] = SyncCapturePolicy(
                "required",
                local_node_id=cfg.sync.node_id,
            )
            storage_kwargs["sync_max_pending_events"] = cfg.sync.max_pending_events
            storage_kwargs["sync_max_attempts"] = cfg.sync.max_attempts
            storage_kwargs["sync_snapshot_ttl_seconds"] = cfg.sync.cursor_ttl_seconds
            storage_kwargs["sync_max_snapshot_items"] = cfg.sync.max_snapshot_items
            storage_kwargs["sync_max_active_snapshots_per_tenant"] = (
                cfg.sync.max_active_snapshots_per_tenant
            )
            storage_kwargs["sync_max_active_snapshots_per_remote"] = (
                cfg.sync.max_active_snapshots_per_remote
            )
            storage_kwargs["sync_consumer_ttl_seconds"] = (
                cfg.sync.consumer_ttl_seconds
            )
            storage_kwargs["sync_retention_min_seconds"] = (
                cfg.sync.retention_min_seconds
            )
        try:
            self._initialize_runtime(cfg, backend, storage_kwargs)
        except BaseException:
            try:
                self._close_postgres_resources_once()
            except BaseException as exc:  # noqa: BLE001 - shutdown/cleanup semantics; primary error stays authoritative
                # Construction failure is the caller-visible cause.  Resource
                # shutdown is still attempted exactly once and its state is
                # retained for diagnostic inspection.
                logger.debug("suppressed BaseException: %s", exc)
            raise

    def _initialize_runtime(
        self,
        cfg: MemplexConfig,
        backend: str,
        storage_kwargs: dict[str, Any],
    ) -> None:
        """Construct all runtime collaborators after storage readiness."""
        self.store: MemoryStore = create_store(
            backend=backend,
            path=cfg.storage.path,
            require_authorization=self._is_production_profile(),
            deployment_profile=str(cfg.deployment.profile),
            **storage_kwargs,
        )

        if cfg.sync.enabled and cfg.sync.targets:
            self._initialize_sync_dispatcher(cfg)

        # ── Typed-node lookup facade (Function + Fact/Preference) ──
        self._typed_lookup = _TypedNodeLookup(self.store)

        # ── Embedding ───────────────────────────────────────────
        self._embedding_service = EmbeddingService(
            model=cfg.embedding.model,
            dimension=cfg.embedding.dimension,
            storage=self.store,
            batch_size=cfg.embedding.batch_size,
            contextual_retrieval=cfg.embedding.contextual_retrieval,
            remote_url=cfg.embedding.remote_url,
            remote_model=cfg.embedding.remote_model,
            remote_api_key=cfg.embedding.remote_api_key,
            remote_timeout=cfg.embedding.remote_timeout_seconds,
        )

        # ── pgvector embedder injection ─────────────────────────
        # The postgres backend's hybrid search (tsv + vector RRF) needs
        # an embedder to light up its vector leg; create_store stays
        # embedder-free (the embedding service did not exist yet), so the
        # shared service is injected here. Duck-typed: lite stores and
        # sync-wrapped stores without a setter are unaffected.
        _pg_store = getattr(self.store, "local", self.store)
        _set_embedder = getattr(_pg_store, "set_embedder", None)
        if callable(_set_embedder):
            _set_embedder(self._embedding_service)

        # ── Reranker ────────────────────────────────────────────
        self._reranker = Reranker(
            embedding_service=self._embedding_service,
            weights=cfg.reranker.weights,
            storage=self.store,
            recency_halflife_days=cfg.reranker.recency_halflife_days,
        )

        # ── Cross-encoder (stage 2, optional) ───────────────────
        self._cross_reranker = CrossEncoderReranker(
            model_name=cfg.reranker.cross_encoder_model,
            enabled=cfg.reranker.cross_encoder_enabled,
        )

        # ── LLM Enhancer (optional) ─────────────────────────────
        self._llm: LLMEnhancer | None = None
        self._init_llm(cfg)

        # ── Feedback store ──────────────────────────────────────
        if backend == "postgres":
            # Postgres feedback is synchronous (psycopg2); it receives the
            # same service-owned ready pool as the main store.
            self._feedback_store: FeedbackStore = create_feedback_store(
                backend=backend,
                dsn=str(cfg.storage.path),
                require_authorization=self._is_production_profile(),
                ready_pool=self._postgres_resources.ready_pool if self._postgres_resources else None,
            )
        else:
            feedback_path = Path(cfg.storage.path).expanduser() / "feedback.json"
            self._feedback_store = create_feedback_store(
                backend=backend,
                path=feedback_path,
            )

        # ── Core engine (extraction pipeline) ──────────────────
        self._engine = CoreEngine(store=self.store)

        # ── Authorization / ACL gate ────────────────────────────
        # Owns tenancy/workspace/user/session visibility so the service no
        # longer mixes ACL enforcement with memory orchestration. The gate
        # resolves ``self.store`` / ``self._feedback_store`` lazily.
        # (Constructed early in __init__; nothing to bind here.)

        # ── Compaction pipeline ─────────────────────────────────
        self._compaction = CompactionPipeline(
            store=self.store,
            embedding_service=self._embedding_service,
            config=cfg,
        )

        # ── Background worker ───────────────────────────────────
        # Share the live collaborators so task handlers (index build,
        # wiki compile, vector refresh) operate on the same store /
        # engine / embedding service instead of lazily building private
        # default instances whose results would not be shared.
        worker_storage_path = (
            Path(cfg.storage.path).expanduser() / "tasks.json"
            if backend == "lite"
            else None
        )
        task_repository = None
        if backend == "postgres":
            from memplex.storage.postgres_tasks import PostgresTaskRepository

            if self._postgres_resources is None:  # pragma: no cover - construction invariant
                raise RuntimeError("PostgreSQL task repository requires ready resources")
            task_repository = PostgresTaskRepository(
                ready_pool=self._postgres_resources.ready_pool
            )
        self._worker = BackgroundWorker(
            storage_path=worker_storage_path,
            task_repository=task_repository,
            compaction_pipeline=self._compaction,
            store=self.store,
            engine=self._engine,
            embedding_service=self._embedding_service,
            config=cfg,
        )

        # ── Graph builder ───────────────────────────────────────
        self._graph_builder = GraphBuilder(
            store=self.store,
            config=cfg,
            embedding_service=self._embedding_service,
        )

        # ── Multi-path retrieval ───────────────────────────────
        self._retriever = MultiPathRetriever(
            self.store,
            embedding_service=self._embedding_service,
            wiki_searcher=self._build_wiki_searcher(cfg),
        )

        # ── Injection scan tracking ─────────────────────────────
        self._injection_scans = InjectionScanCounter()
        self._injection_risks = InjectionRiskRegistry()

    def _initialize_sync_dispatcher(self, cfg: MemplexConfig) -> None:
        """Bind configured peer identities to the durable repository."""
        from memplex.sync_dispatcher import SyncDispatcher

        repository: Any = self.store
        if self._is_production_profile():
            context = resolve_environment_authorization(
                agent_id=None,
                provenance={"transport": "sync-dispatcher"},
                require_registry=True,
            )
            if context is None:  # pragma: no cover - require_registry guard
                raise PermissionError("sync dispatcher principal is unavailable")
            if context.agent_id != cfg.sync.node_id:
                raise PermissionError(
                    "sync dispatcher principal does not match local node identity"
                )
            registry = PrincipalRegistry.from_environment()
            if registry is None:  # pragma: no cover - require_registry guard
                raise PermissionError("sync dispatcher principal registry is unavailable")
            tenant_ids = {item.tenant_id for item in registry.credentials}
            if tenant_ids != {context.principal.tenant_id}:
                raise PermissionError(
                    "sync-enabled production requires a single-tenant principal registry"
                )
            authorize = getattr(repository, "authorized", None)
            if not callable(authorize):
                raise TypeError("sync-enabled production store must be authorizable")
            repository = authorize(context)

        targets = {
            target_id: cfg.sync.validate_remote_url(
                url, profile=str(cfg.deployment.profile)
            )
            for target_id, url in cfg.sync.targets.items()
        }
        for target_id in targets:
            repository.sync_register_target(target_id, bootstrap="future")

        headers: dict[str, str] = {}
        principal_token = os.environ.get("MEMPLEX_PRINCIPAL_TOKEN")
        if principal_token:
            headers["X-API-Key"] = principal_token
        self._sync_dispatcher = SyncDispatcher(
            repository,
            targets=targets,
            local_node_id=cfg.sync.node_id,
            headers=headers,
            claim_size=cfg.sync.claim_size,
            max_in_flight=cfg.sync.max_in_flight,
            per_target_in_flight=cfg.sync.per_target_in_flight,
            lease_seconds=cfg.sync.lease_seconds,
            max_response_bytes=cfg.sync.max_batch_bytes,
        )

    def _close_postgres_resources_once(self) -> None:
        """Close the owned resource at most once; concurrent callers agree."""
        resources = self._postgres_resources
        if resources is None:
            return
        with self._lifecycle_condition:
            if self._postgres_resource_close_state == "closed":
                return
            if self._postgres_resource_close_state == "faulted":
                assert self._postgres_resource_close_error is not None
                raise self._postgres_resource_close_error
            if self._postgres_resource_close_state == "closing":
                while self._postgres_resource_close_state == "closing":
                    self._lifecycle_condition.wait()
                if self._postgres_resource_close_state == "faulted":
                    assert self._postgres_resource_close_error is not None
                    raise self._postgres_resource_close_error
                return
            self._postgres_resource_close_state = "closing"
        try:
            resources.close(wait=True)
        except BaseException as exc:
            with self._lifecycle_condition:
                self._postgres_resource_close_error = exc
                self._postgres_resource_close_state = "faulted"
                self._lifecycle_condition.notify_all()
            raise
        with self._lifecycle_condition:
            self._postgres_resource_close_state = "closed"
            self._lifecycle_condition.notify_all()

    # ── Authorization / ACL (delegated to AuthorizationGate) ────────
    # All tenancy/workspace/user/session visibility logic lives in
    # ``self._auth`` (memplex/authorization.py). These thin wrappers keep the
    # service's internal call sites and the public ``service._store_for`` /
    # ``service._require_authorization`` API stable while removing the logic
    # from the service itself.

    def _require_authorization(
        self, context: AuthorizationContext | None
    ) -> AuthorizationContext:
        """Require adapter-bound identity outside the local development profile."""
        return self._auth.require_authorization(context)

    def _is_production_profile(self) -> bool:
        """Whether this service is running under the production contract."""
        return self._auth.is_production()

    def _store_for(self, context: AuthorizationContext) -> Any:
        """Return an immutable request-scoped storage facade when supported."""
        return self._auth.store_for(context)

    def _feedback_store_for(self, context: AuthorizationContext) -> FeedbackStore:
        """Return the request-scoped feedback facade for production calls."""
        return self._auth.feedback_store_for(context)

    def _typed_lookup_for(self, context: AuthorizationContext) -> _TypedNodeLookup:
        """Build a typed lookup over the same request-scoped storage facade."""
        return self._auth.typed_lookup_for(context)

    @staticmethod
    def _identity_value(node: Any, field_name: str, namespace_key: str) -> str | None:
        """Resolve a node identity field, accepting the stable namespace copy."""
        return AuthorizationGate.identity_value(node, field_name, namespace_key)

    @staticmethod
    def _is_local_development_context(context: AuthorizationContext) -> bool:
        """Whether *context* is the explicit compatibility trust boundary."""
        return AuthorizationGate.is_local_development_context(context)

    def _is_node_visible(self, node: Any, context: AuthorizationContext) -> bool:
        """Return whether *node* is in the authenticated caller's ACL scope."""
        return self._auth.is_node_visible(node, context)

    def _visible_node(self, memory_id: str, context: AuthorizationContext) -> Any:
        """Load one node and hide inaccessible identifiers from callers."""
        return self._auth.visible_node(memory_id, context)

    def _require_visible_node(self, memory_id: str, context: AuthorizationContext) -> Any:
        """Return a visible node or raise the uniform opaque mutation error."""
        return self._auth.require_visible_node(memory_id, context)

    def _filter_authorized_results(
        self, results: list[SearchResult], context: AuthorizationContext
    ) -> list[SearchResult]:
        """Drop inaccessible search candidates before any ranking side effect."""
        return self._auth.filter_authorized_results(results, context)

    @staticmethod
    def _bind_extracted_identity(
        extracted: ExtractedData,
        context: AuthorizationContext,
        *,
        visibility: str = "workspace",
    ) -> None:
        """Stamp every extraction product before any store operation begins."""
        AuthorizationGate.bind_extracted_identity(extracted, context, visibility=visibility)

    @staticmethod
    def _bind_trust_tiers(extracted: ExtractedData, source: SourceDocument) -> int:
        """ADR-013: attribute every extracted node with a provenance tier.

        user_direct (4) for interaction text the user authored (text /
        clipboard), external_web (2) for url-sourced content, and
        session_derived (3) for files and anything untagged - matching
        the legacy default. Consolidation never raises a tier
        (merge-takes-min lives in the deduplicator). Returns the tier so
        the raw-paragraph persistence stamps the same value.
        """
        from memplex.models.memory import (
            TRUST_TIER_DEFAULT,
            TRUST_TIER_EXTERNAL,
            TRUST_TIER_USER,
        )

        kind = getattr(source, "type", "text") or "text"
        if source.author_role == "assistant":
            tier = 1
        elif kind == "url":
            tier = TRUST_TIER_EXTERNAL
        elif kind == "file":
            tier = TRUST_TIER_DEFAULT
        else:  # text | clipboard: user-authored interaction content
            tier = TRUST_TIER_USER
        for node in [
            *extracted.functions,
            *extracted.facts,
            *extracted.preferences,
        ]:
            node.trust_tier = tier
        return tier

    # ── LLM initialisation ──────────────────────────────────────

    def _init_llm(self, cfg: MemplexConfig) -> None:
        """Try to create an LLMEnhancer; silently skip on failure."""
        try:
            provider = create_provider(
                provider=cfg.llm.provider,
                anthropic_api_key=cfg.llm.anthropic_api_key,
                anthropic_model=cfg.llm.anthropic_model,
                local_endpoint=cast(str, cfg.llm.local_endpoint),
                local_model=cast(str, cfg.llm.local_model),
                fallback_chain=cfg.llm.fallback_chain,
            )
            self._llm = LLMEnhancer(llm_provider=provider, config=cfg.llm)
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.info("LLM enhancer not available (%s); using rule-based fallback", exc)
            self._llm = None

    # ── Wiki searcher initialisation ────────────────────────────────

    def _build_wiki_searcher(self, cfg: MemplexConfig) -> object | None:
        """Build a DualIndexSearch over compiled wiki pages when enabled.

        Returns ``None`` when wiki is disabled or construction fails; the
        retriever then passes wiki_search through to ``store.fts_search``.
        """
        wiki_cfg = getattr(cfg, "wiki", None)
        if wiki_cfg is None or not getattr(wiki_cfg, "enabled", False):
            return None
        try:
            from memplex.wiki.search import DualIndexSearch

            return DualIndexSearch(
                wiki_dir=Path(wiki_cfg.dir).expanduser(),
                embedding_service=self._embedding_service,
            )
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("wiki searcher init failed; wiki path falls back to FTS: %s", exc)
            return None

    # ── Injection scan helper ──────────────────────────────────────
    # ``_extract_scan_text`` lives on ``IndirectInjectionGuard`` (llm/
    # injection_guard.py) and is shared by both the write path (here,
    # in ``write()``) and the read path (``filter_and_wrap``). Keeping a
    # single copy prevents the two paths from drifting when a new memory
    # type is added.

    def _mark_injection_suspected(self, nodes: Iterable[object]) -> None:
        """Scan typed nodes before persistence and retain only internal risk state.

        Functions keep their historical serialized marker for compatibility.
        Fact, Preference, and Observation carry no protocol-polluting marker:
        their bounded in-process registry entry is backed by mandatory typed
        content scans at every model-facing read.
        """
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        self._injection_scans.prune(today)
        seen: set[int] = set()
        for node in nodes:
            if id(node) in seen:
                continue
            seen.add(id(node))
            if not IndirectInjectionGuard.is_suspected(node):
                continue
            node_id = str(getattr(node, "id", "") or "")
            self._injection_risks.mark(node_id)
            attrs = getattr(node, "attributes", None)
            if isinstance(attrs, dict):
                attrs["memplex_injection_suspected"] = "true"
            self._injection_scans.increment(today)
            logger.warning(
                "Indirect injection suspected in memory %s (type=%s); retained but withheld from model reads.",
                node_id or "?",
                getattr(node, "memory_type", "unknown"),
            )

    def scan_nodes_before_persistence(self, nodes: Iterable[object]) -> None:
        """Run the shared model-visible scan before any caller persists nodes."""
        self._mark_injection_suspected(nodes)

    def scan_sync_events_before_persistence(self, events: Iterable[object]) -> None:
        """Decode typed sync upserts and register their risk before apply.

        Repository implementations retain authority over canonical protocol
        and LWW validation.  This service boundary only ensures that every
        model-visible typed payload is assessed before the repository can
        publish it.
        """
        from memplex.models import Fact, Function, MemoryNode, Observation, Preference
        from memplex.sync_protocol import SyncNodeType, SyncOperation

        model_by_type: dict[SyncNodeType, type[MemoryNode]] = {
            SyncNodeType.FUNCTION: Function,
            SyncNodeType.FACT: Fact,
            SyncNodeType.PREFERENCE: Preference,
            SyncNodeType.OBSERVATION: Observation,
        }
        nodes: list[object] = []
        for event in events:
            if getattr(event, "operation", None) is not SyncOperation.UPSERT:
                continue
            node_type = getattr(event, "node_type", None)
            if not isinstance(node_type, SyncNodeType):
                continue
            model = model_by_type.get(node_type)
            if model is None:
                continue
            to_dict = getattr(event, "to_dict", None)
            if not callable(to_dict):
                raise TypeError("typed sync event must expose to_dict")
            raw = to_dict().get("payload")
            if type(raw) is not dict:
                raise TypeError("typed sync upsert payload must be an object")
            nodes.append(model.from_dict(raw))
        self._mark_injection_suspected(nodes)

    def is_safe_for_model(self, node: object) -> bool:
        """Return whether a loaded typed node may be serialized to a model."""
        try:
            node_id = str(getattr(node, "id", "") or "")
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.warning("injection node id inspection failed closed: %s", exc)
            return False
        if self._injection_risks.contains(node_id):
            return False
        suspected = IndirectInjectionGuard.is_suspected(node)
        if suspected:
            self._injection_risks.mark(node_id)
        return not suspected

    # ════════════════════════════════════════════════════════════════
    #  Core query
    # ════════════════════════════════════════════════════════════════


    def query(
        self,
        text: str,
        top_k: int = 10,
        owner: str | None = None,
        max_tokens: int = 4000,
        namespace_filter: dict[str, str | None] | list[dict[str, str | None]] | None = None,
        explain: bool = False,
        *,
        authorization: AuthorizationContext | None = None,
        orchestrated: bool | None = None,
    ) -> QueryResult:
        """Unified query entry point.

        Pipeline:
        1. Intent detection (LLM first, keyword fallback).
        2. Parallel multi-path retrieval (ThreadPoolExecutor, 3 workers).
        3. Merge + deduplicate by ``func_id`` (keep highest score).
        4. Rerank (6-dim bi-encoder + optional cross-encoder).
        5. Update ``access_count`` (persisted).
        6. Token budget truncation (greedy by ``relevance_score``).

        Parameters
        ----------
        text:
            User query string.
        top_k:
            Maximum results to return.
        owner:
            Optional owner filter.
        max_tokens:
            Token budget for the result set (0 = unlimited).
            Estimated as ``len(summary) // 4``.
        namespace_filter:
            Optional exact-match metadata filter applied before rerank and
            ``access_count`` updates. A list expresses OR alternatives. Used
            by agent adapters to enforce visibility before touching results.
        explain:
            Include a product-facing retrieval trace that explains the stages,
            filters, budgets, and final injected candidates.
        orchestrated:
            Decompose the query into sub-queries (LLM, fail-closed) and fan
            each out through multi-path retrieval before the shared
            merge/rerank -- the retrieval-orchestration recipe validated on
            LongMemEval (see docs/research/public-baseline-2026-09.md).
            ``None`` falls back to ``retrieval.orchestrated`` (default off).

        The stage-by-stage machinery lives in
        :class:`memplex.query_pipeline.QueryPipeline`; this method resolves
        authorization, binds the current collaborators, and delegates.
        """
        context = self._require_authorization(authorization)
        (
            detect_scope,
            compute_hyde_vector,
            sub_queries,
            orchestration_trigger,
            adaptive_expander,
        ) = self._prepare_query_orchestration(text, orchestrated=orchestrated)
        # The pipeline is built per call from the service's current
        # attributes so monkeypatched instance attributes (reranker /
        # retriever / _detect_scope in tests) stay live.
        pipeline = QueryPipeline(
            config=self._config,
            store=self._store_for(context),
            base_store=self.store,
            retriever=self._retriever,
            embedding_service=self._embedding_service,
            llm=self._llm,
            reranker=self._reranker,
            cross_reranker=self._cross_reranker,
            injection_risks=self._injection_risks,
            auth=self._auth,
            detect_scope=detect_scope,
            compute_hyde_vector=compute_hyde_vector,
        )
        return pipeline.run(
            text,
            top_k=top_k,
            owner=owner,
            max_tokens=max_tokens,
            namespace_filter=namespace_filter,
            explain=explain,
            context=context,
            sub_queries=sub_queries,
            orchestration_trigger=orchestration_trigger,
            adaptive_expander=adaptive_expander,
        )

    async def query_async(
        self,
        text: str,
        top_k: int = 10,
        owner: str | None = None,
        max_tokens: int = 4000,
        namespace_filter: dict[str, str | None] | list[dict[str, str | None]] | None = None,
        explain: bool = False,
        *,
        authorization: AuthorizationContext | None = None,
        orchestrated: bool | None = None,
    ) -> QueryResult:
        """Async version of :meth:`query`.

        Runs the synchronous ``query`` in a thread pool so it does not
        block the event loop (for FastAPI / MCP Server use).
        """
        context = self._require_authorization(authorization)
        self._store_for(context)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.query(
                text,
                top_k=top_k,
                owner=owner,
                max_tokens=max_tokens,
                namespace_filter=namespace_filter,
                explain=explain,
                authorization=context,
                orchestrated=orchestrated,
            ),
        )

    # ════════════════════════════════════════════════════════════════
    #  Intent detection
    # ════════════════════════════════════════════════════════════════

    @staticmethod
    def _run_coro_sync(coro_factory: Callable[[], Any], *, timeout: float) -> Any:
        """Execute a coroutine safely from sync or already-running event loops."""

        async def _bounded() -> Any:
            return await asyncio.wait_for(coro_factory(), timeout=timeout)

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_bounded())
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(asyncio.run, _bounded())
        try:
            return future.result(timeout=timeout + 1.0)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _run_async(self, coro_factory: Callable[[], Any], *, timeout: float) -> Any:
        """Execute a coroutine on the service's persistent event loop."""
        runner = getattr(self, "_async_runner", None)
        if runner is not None:
            return runner.run(coro_factory, timeout=timeout)
        return self._run_coro_sync(coro_factory, timeout=timeout)

    def _has_real_expansion_llm(self) -> bool:
        """True when a real (non-rule-based) LLM provider or test hook can expand queries."""
        cls = type(self)
        if (
            "_enhanced_query_once" in self.__dict__
            or cls._enhanced_query_once is not MemplexService._enhanced_query_once
            or "_pseudo_answer_sub_query" in self.__dict__
            or cls._pseudo_answer_sub_query is not MemplexService._pseudo_answer_sub_query
        ):
            return True
        enhancer = self._llm
        if enhancer is None or not bool(enhancer.config.query_enhancement):
            return False
        provider = getattr(enhancer, "llm", None)
        if provider is None or isinstance(provider, RuleBasedProvider):
            return False
        sub_providers = getattr(provider, "_providers", None)
        return not (
            isinstance(sub_providers, (list, tuple))
            and all(isinstance(p, RuleBasedProvider) for p in sub_providers)
        )

    def _combine_orchestrated_sub_queries(
        self,
        text: str,
        enhanced: EnhancedQuery | None,
        pseudo: str | None,
    ) -> list[str] | None:
        sub_queries = (
            self._orchestration_sub_queries(text, enhanced)
            if enhanced is not None
            else None
        )
        if pseudo is not None:
            if sub_queries:
                return sub_queries[:2] + [pseudo]
            return [pseudo]
        return sub_queries

    def _prepare_query_orchestration(
        self,
        text: str,
        *,
        orchestrated: bool | None,
    ) -> tuple[
        Callable[[str], QueryScope],
        Callable[[str], Vector | None],
        list[str] | None,
        str | None,
        Callable[[str], list[str] | None] | None,
    ]:
        """Resolve upfront or adaptive Stage-B orchestrated query expansion."""
        detect_scope: Callable[[str], QueryScope] = self._detect_scope
        compute_hyde_vector: Callable[[str], Vector | None] = self._compute_hyde_vector
        if orchestrated is False:
            return detect_scope, compute_hyde_vector, None, None, None

        always_on = bool(orchestrated) or (
            orchestrated is None and bool(self._config.retrieval.orchestrated)
        )
        trigger: str | None = "explicit" if always_on else None
        adaptive_expander: Callable[[str], list[str] | None] | None = None

        if not always_on:
            adaptive_enabled = bool(
                getattr(self._config.retrieval, "adaptive_orchestrated", True)
            )
            if not adaptive_enabled or not self._has_real_expansion_llm():
                return detect_scope, compute_hyde_vector, None, None, None
            trigger = classify_orchestration_trigger(text)
            if trigger is None:
                # Stage B: defer expansion unless fast first-pass local hits
                # come back empty or low-confidence.
                def _lazy_expand(query_text: str) -> list[str] | None:
                    enh, par, _, _ = self._orchestrate_query_expansion(query_text)
                    return self._combine_orchestrated_sub_queries(query_text, enh, par)

                return detect_scope, compute_hyde_vector, None, None, _lazy_expand

        enhanced, pseudo, hyde_vector, hyde_attempted = self._orchestrate_query_expansion(text)
        sub_queries = self._combine_orchestrated_sub_queries(text, enhanced, pseudo)
        if enhanced is not None:
            detect_scope = self._scope_from_enhanced(enhanced)
        elif (
            self._llm is not None
            and bool(self._llm.config.query_enhancement)
            and "_detect_scope" not in self.__dict__
            and type(self)._detect_scope is MemplexService._detect_scope
        ):
            # Avoid re-calling the same failing/timed-out LLM inside _detect_scope.
            detect_scope = detect_scope_by_keywords
        if hyde_attempted:
            def _precomputed_hyde(_t: str, _vec: Vector | None = hyde_vector) -> Vector | None:
                return _vec

            compute_hyde_vector = _precomputed_hyde
        return detect_scope, compute_hyde_vector, sub_queries, trigger, adaptive_expander

    def _orchestrate_query_expansion(
        self, text: str
    ) -> tuple[EnhancedQuery | None, str | None, Vector | None, bool]:
        """Run query enhancement, PAR, and optional HyDE text generation concurrently."""
        cls = type(self)
        enhanced_overridden = (
            "_enhanced_query_once" in self.__dict__
            or cls._enhanced_query_once is not MemplexService._enhanced_query_once
        )
        par_overridden = (
            "_pseudo_answer_sub_query" in self.__dict__
            or cls._pseudo_answer_sub_query is not MemplexService._pseudo_answer_sub_query
        )
        hyde_overridden = (
            "_compute_hyde_vector" in self.__dict__
            or cls._compute_hyde_vector is not MemplexService._compute_hyde_vector
        )
        want_enhance = enhanced_overridden or (
            self._llm is not None and bool(self._llm.config.query_enhancement)
        )
        llm_provider = getattr(self._llm, "llm", None)
        want_par = par_overridden or (
            os.environ.get("MEMPLEX_ORCHESTRATED_PAR", "1") == "1"
            and callable(getattr(llm_provider, "generate_hypothetical", None))
        )
        want_hyde = (
            not hyde_overridden
            and self._embedding_service is not None
            and self._llm is not None
            and bool(self._config.embedding.hyde_enabled)
            and bool(self._llm.config.query_enhancement)
        )
        if not want_enhance and not want_par and not want_hyde:
            return None, None, None, False
        if enhanced_overridden or par_overridden:
            if want_enhance and not want_par:
                return self._enhanced_query_once(text), None, None, False
            if want_par and not want_enhance:
                return None, self._pseudo_answer_sub_query(text), None, False
            enh, par = self._orchestrate_expansion_in_threads(text)
            return enh, par, None, False
        active_legs = int(want_enhance) + int(want_par) + int(want_hyde)
        if active_legs == 1:
            if want_enhance:
                return self._enhanced_query_once(text), None, None, False
            if want_par:
                return None, self._pseudo_answer_sub_query(text), None, False
            return None, None, self._compute_hyde_vector(text), True
        enh, par, hyde_text = self._orchestrate_expansion_async(
            text,
            llm_provider,
            want_enhance=want_enhance,
            want_par=want_par,
            want_hyde=want_hyde,
        )
        hyde_vec: Vector | None = None
        if want_hyde and hyde_text and self._embedding_service is not None:
            try:
                hyde_vec = self._embedding_service.embed_query(hyde_text)
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.warning("HyDE embedding failed, falling back to raw query vector: %s", exc)
        return enh, par, hyde_vec, want_hyde

    def _orchestrate_expansion_in_threads(
        self, text: str
    ) -> tuple[EnhancedQuery | None, str | None]:
        """Run overridden sync expansion hooks concurrently in a bounded pool."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            enh_future = pool.submit(self._enhanced_query_once, text)
            par_future = pool.submit(self._pseudo_answer_sub_query, text)
            try:
                enhanced = enh_future.result()
            except Exception as exc:  # noqa: BLE001 - orchestrated retrieval degrades to single-query
                logger.debug("orchestrated enhance_query failed, degrading: %s", exc)
                enhanced = None
            try:
                pseudo = par_future.result()
            except Exception as exc:  # noqa: BLE001 - PAR leg is best-effort
                logger.debug("orchestrated PAR leg failed, dropping: %s", exc)
                pseudo = None
        return enhanced, pseudo

    def _orchestrate_expansion_async(
        self,
        text: str,
        llm_provider: Any,
        *,
        want_enhance: bool = True,
        want_par: bool = True,
        want_hyde: bool = False,
    ) -> tuple[EnhancedQuery | None, str | None, str | None]:
        """Overlap async enhance_query, PAR, and optional HyDE on one persistent loop."""
        enhancer = self._llm
        if enhancer is None:
            return None, None, None
        raw_timeout = float(self._config.llm.enhancement_timeout_seconds)
        timeout = raw_timeout if raw_timeout > 0.0 else 5.0
        original = text.strip()

        async def _safe_enhance() -> EnhancedQuery | None:
            try:
                return await asyncio.wait_for(enhancer.enhance_query(text), timeout=timeout)
            except Exception as exc:  # noqa: BLE001 - orchestrated retrieval degrades to single-query
                logger.debug("orchestrated enhance_query failed, degrading: %s", exc)
                return None

        async def _safe_par() -> str | None:
            if llm_provider is None:
                return None
            try:
                raw = await asyncio.wait_for(
                    llm_provider.generate_hypothetical(text), timeout=timeout
                )
            except Exception as exc:  # noqa: BLE001 - PAR leg is best-effort
                logger.debug("orchestrated PAR leg failed, dropping: %s", exc)
                return None
            answer = str(raw or "").strip()
            return answer if len(answer) > 10 and answer != original else None

        async def _safe_hyde() -> str | None:
            try:
                raw = await asyncio.wait_for(
                    enhancer.enhance_query_hyde_text(text), timeout=timeout
                )
            except Exception as exc:  # noqa: BLE001 - HyDE leg is best-effort
                logger.warning("HyDE failed, falling back to raw query vector: %s", exc)
                return None
            return str(raw) if raw else None

        async def _run_all() -> tuple[EnhancedQuery | None, str | None, str | None]:
            tasks: dict[str, asyncio.Task[Any]] = {}
            if want_enhance:
                tasks["enhance"] = asyncio.create_task(_safe_enhance())
            if want_par and llm_provider is not None:
                tasks["par"] = asyncio.create_task(_safe_par())
            if want_hyde:
                tasks["hyde"] = asyncio.create_task(_safe_hyde())
            if not tasks:
                return None, None, None
            done, pending = await asyncio.wait(tasks.values(), timeout=timeout + 0.25)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.wait(pending, timeout=0.1)

            def _extract(name: str) -> Any:
                task = tasks.get(name)
                if task is None or task not in done or task.cancelled():
                    return None
                try:
                    return task.result()
                except Exception:  # noqa: BLE001 - isolated leg failure
                    return None

            return _extract("enhance"), _extract("par"), _extract("hyde")

        try:
            return cast(
                tuple[EnhancedQuery | None, str | None, str | None],
                self._run_async(_run_all, timeout=timeout + 0.75),
            )
        except Exception as exc:  # noqa: BLE001 - orchestrated retrieval degrades fail-closed
            logger.debug("orchestrated concurrent expansion failed, degrading: %s", exc)
            return None, None, None

    def _enhanced_query_once(self, text: str) -> EnhancedQuery | None:
        """One fail-closed ``enhance_query`` round-trip (thread-pool safe).

        Mirrors the LLM leg of :meth:`_detect_scope`; any failure or a
        disabled enhancement config returns ``None`` so callers degrade to
        the historical single-query behaviour.
        """
        enhancer = self._llm
        if enhancer is None or not enhancer.config.query_enhancement:
            return None
        raw_timeout = float(self._config.llm.enhancement_timeout_seconds)
        timeout = raw_timeout if raw_timeout > 0.0 else 5.0
        try:
            return cast(
                EnhancedQuery | None,
                self._run_async(lambda: enhancer.enhance_query(text), timeout=timeout),
            )
        except Exception as exc:  # noqa: BLE001 - orchestrated retrieval degrades to single-query
            logger.debug("orchestrated enhance_query failed, degrading: %s", exc)
            return None

    @staticmethod
    def _orchestration_sub_queries(
        text: str, enhanced: EnhancedQuery
    ) -> list[str] | None:
        """Sanitize the LLM's expanded queries into fan-out sub-queries."""
        original = text.strip()
        subs = [
            q.strip()
            for q in enhanced.expanded
            if isinstance(q, str) and q.strip() and q.strip() != original
        ]
        return subs[:3] or None

    def _pseudo_answer_sub_query(self, text: str) -> str | None:
        """PAR leg for orchestrated retrieval (fail-closed, opt-out env).

        Retrieves with a plausible ANSWER text in addition to question
        rewrites: answer phrasing sits closer to evidence phrasing than
        question phrasing does (validated on LongMemEval: +1.5pp multi /
        +2.3pp temporal probes, v12 full). One short LLM call, thinking
        disabled by provider semantics; any failure drops the leg.
        ``MEMPLEX_ORCHESTRATED_PAR=0`` turns it off.
        """
        if os.environ.get("MEMPLEX_ORCHESTRATED_PAR", "1") != "1":
            return None
        llm = getattr(self._llm, "llm", None)
        if llm is None or not callable(getattr(llm, "generate_hypothetical", None)):
            return None
        raw_timeout = float(self._config.llm.enhancement_timeout_seconds)
        timeout = raw_timeout if raw_timeout > 0.0 else 5.0
        try:
            answer = self._run_async(
                lambda: llm.generate_hypothetical(text), timeout=timeout
            )
        except Exception as exc:  # noqa: BLE001 - PAR leg is best-effort
            logger.debug("orchestrated PAR leg failed, dropping: %s", exc)
            return None
        answer = str(answer or "").strip()
        return answer if len(answer) > 10 and answer != text.strip() else None

    @staticmethod
    def _scope_from_enhanced(enhanced: EnhancedQuery) -> Callable[[str], QueryScope]:
        """Scope detector closure reusing one enhancement round-trip."""
        intent_map = {
            "search": QueryScope.IMMEDIATE,
            "understand": QueryScope.SYNTHESIS,
            "compare": QueryScope.ALL,
            "relation": QueryScope.RELATION,
        }
        scope = intent_map.get(enhanced.intent, QueryScope.IMMEDIATE)
        return lambda _text: scope

    def _detect_scope(self, text: str) -> QueryScope:
        """Intent detection: LLM path (priority) then keyword fallback.

        LLM path: calls ``enhance_query()`` and maps the returned intent
        to a :class:`QueryScope`.

        Keyword path: multi-label scoring; highest score wins.  Ties
        resolve to ``ALL`` (multi-path merge).
        """
        # LLM path (priority)
        enhancer = self._llm
        if enhancer is not None and enhancer.config.query_enhancement:
            raw_timeout = float(self._config.llm.enhancement_timeout_seconds)
            timeout = raw_timeout if raw_timeout > 0.0 else 5.0
            try:
                enhanced = cast(
                    EnhancedQuery,
                    self._run_async(lambda: enhancer.enhance_query(text), timeout=timeout),
                )

                intent_map = {
                    "search": QueryScope.IMMEDIATE,
                    "understand": QueryScope.SYNTHESIS,
                    "compare": QueryScope.ALL,
                    "relation": QueryScope.RELATION,
                }
                return intent_map.get(enhanced.intent, QueryScope.IMMEDIATE)
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                # LLM intent detection failed; fall through to keyword
                # scoring but keep a debug trace for diagnosis.
                logger.debug("LLM intent detection failed, using keyword fallback: %s", exc)

        # Keyword fallback (delegated to memplex.intent so the keyword
        # table and negation handling live in one testable place).
        return detect_scope_by_keywords(text)

    def annotate_memories(
        self,
        memory_ids: Iterable[str],
        *,
        attributes: dict[str, Any] | None = None,
        needs_review: bool | None = None,
        authorization: AuthorizationContext | None = None,
    ) -> list[Function]:
        """Annotate stored memories through the service boundary.

        This keeps product workflows from mutating store internals directly.
        Backends that return live objects can persist via their native save
        hook; other backends fall back to re-adding the updated function through
        the public store contract.

        Security contract: ``attributes`` is operator/system metadata
        (namespace tags, corpus markers, review flags) -- NOT LLM-facing
        content. It bypasses the injection scanner by design because it
        never reaches an LLM context window. Never pass untrusted
        user/document text as an attribute value; route such text through
        :meth:`write` / :meth:`write_text` instead, where it is scanned.

        Typed nodes (Fact / Preference, resolvable via the optional
        ``get_fact`` / ``get_preference`` store APIs) carry no free-form
        ``attributes`` map. For them, only ``memplex_*`` keys are projected
        into the base ``namespace`` field; ``needs_review`` is persisted for
        every memory type.
        """

        context = self._require_authorization(authorization)
        store = self._store_for(context)
        memory_ids = list(memory_ids)
        visible_nodes = [self._require_visible_node(memory_id, context) for memory_id in memory_ids]
        controlled_annotate = getattr(store, "annotate_nodes", None)
        if callable(controlled_annotate):
            # One COW pair commit for a mixed Function/Fact/Preference batch.
            # Visibility is resolved for every ID before this call, so a bad
            # ID cannot leave an earlier sibling partially published.
            result = controlled_annotate(
                memory_ids,
                attributes=attributes,
                needs_review=needs_review,
            )
            self._invalidate_hot_references(memory_ids, context=context)
            return result
        updated: list[Function] = []
        typed_updated: list = []
        for node in visible_nodes:
            if isinstance(node, Function):
                func = node
                if attributes:
                    func.attributes.update(attributes)
                if needs_review is not None:
                    func.needs_review = needs_review
                updated.append(func)
                continue
            if attributes:
                # Typed nodes have no free-form ``attributes`` field, but
                # Memplex namespace keys are part of their MemoryNode base
                # projection.  Applying them here makes annotate_memories a
                # real persistence boundary even for stores whose getters do
                # not return live objects (for example PostgreSQL adapters).
                node.namespace.update(
                    {
                        str(key): str(value)
                        for key, value in attributes.items()
                        if str(key).startswith("memplex_") and value is not None
                    }
                )
            if needs_review is not None:
                node.needs_review = needs_review
            typed_updated.append(node)

        if not updated and not typed_updated:
            return []

        source = SourceDocument(type="metadata_update", source_type=SourceType.WIKI)
        for func in updated:
            replace = getattr(store, "replace_function", None)
            if callable(replace):
                replace(func)
            else:
                store.add(func, source)
            self._invalidate_hot_references((func.id,), context=context)
        for node in typed_updated:
            add = getattr(
                store,
                "add_fact" if getattr(node, "memory_type", "") == "fact" else "add_preference",
                None,
            )
            if callable(add):
                add(node)
                self._invalidate_hot_references((node.id,), context=context)

        return updated + typed_updated

    # ════════════════════════════════════════════════════════════════
    #  HyDE
    # ════════════════════════════════════════════════════════════════

    def _augment_with_facts(
        self, extracted: ExtractedData, source: SourceDocument,
        context: AuthorizationContext, *, store: Any, visibility: str,
    ) -> tuple[str, ...]:
        """Persist independent low-trust candidates after original evidence commits."""
        from memplex.factual_capture import capture_derived_facts

        derived, receipt = capture_derived_facts(
            extracted, source, context, store=store, authorization=self._auth,
            enhancer=self._llm, config=self._config.llm, visibility=visibility,
        )
        extracted.factual_capture = receipt
        self.scan_nodes_before_persistence(derived)
        ids = self._persist_typed_nodes(ExtractedData(facts=derived), store=store, supersede=False)
        extracted.facts.extend(derived)
        receipt["accepted"] = len(ids)
        if len(ids) != len(derived):
            receipt["status"] = "persistence_failure"
        return ids

    def _compute_hyde_vector(self, text: str) -> Vector | None:
        """Generate a HyDE (Hypothetical Document Embedding) vector.

        Uses ThreadPoolExecutor to isolate ``asyncio.run`` so it works
        in all environments (with or without a running event loop).

        Returns ``None`` on failure; the caller falls back to a raw
        query vector.
        """
        enhancer = self._llm
        if enhancer is None:
            return None
        raw_timeout = float(self._config.llm.enhancement_timeout_seconds)
        timeout = raw_timeout if raw_timeout > 0.0 else 5.0
        try:
            hyde_text = self._run_async(
                lambda: enhancer.enhance_query_hyde_text(text), timeout=timeout
            )
            return self._embedding_service.embed_query(hyde_text)
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.warning("HyDE failed, falling back to raw query vector: %s", exc)
            return None

    # ════════════════════════════════════════════════════════════════
    #  Write operations
    # ════════════════════════════════════════════════════════════════

    def write(
        self,
        source: SourceDocument,
        *,
        visibility: str = "workspace",
        authorization: AuthorizationContext | None = None,
    ) -> ExtractedData:
        """Write new content: extract Functions -> build graph edges
        -> ``store.merge()``.

        Parameters
        ----------
        source:
            The source document to ingest.

        Returns
        -------
        ExtractedData
            The extracted Functions and graph data (including any
            merge results).
        """
        context = self._require_authorization(authorization)
        store = self._store_for(context)

        # 0. Strip <private>...</private> blocks before extraction so
        #    operator-marked secrets never reach storage. Applies to every
        #    write caller (CLI/HTTP/MCP/corpus/agent_runtime), not only the
        #    Claude Code hook runner which already stripped these.
        from memplex.privacy import strip_private_tags

        # SourceDocument belongs to the caller. Privacy stripping and source
        # namespacing operate on a copy, and model output never enters it.
        source = replace(source, content=strip_private_tags(source.content) if source.content else source.content)
        factual_capture = self._config.llm.factual_capture
        original_source = source
        # An explicitly authenticated host can also import a complete text
        # transcript. Scope repeated headings and verbatim rows to its actual
        # writer just as the live capture path does. Labels select the format;
        # only the caller's authenticated context supplies identity.
        capture = source.type == "observation" or (
            source.type == "text" and authorization is not None
            and not self._is_local_development_context(context) and bool(context.agent_id and context.session_id)
            and has_dialogue_texts((source.content or "",))
        )
        # A separate assistant assertion must never upsert the user's row,
        # even if both speakers used the exact same words. Retain the
        # original user keys so pre-upgrade assertions stay correctable.
        separate_evidence = factual_capture or (capture and source.author_role == "assistant")
        if capture and not separate_evidence:
            source = replace(source, type=capture_source_hint(context))

        # 1. CoreEngine: full extraction pipeline.  PostgreSQL graph-edge
        # detection reads existing memories, so it receives the same scoped
        # facade as persistence instead of consulting the shared base store.
        engine = self._engine if store is self.store else CoreEngine(store=store)
        extracted = engine.extract(source)
        if separate_evidence:
            from memplex.factual_capture import scope_evidence

            source = scope_evidence(extracted, source, context, visibility=visibility)
        tier = self._bind_trust_tiers(extracted, original_source)

        # Identity must be bound before any typed-node store write, graph
        # merge, or background work observes an extracted memory.
        self._bind_extracted_identity(extracted, context, visibility=visibility)
        if factual_capture or source.reference_datetime is not None or source.author_role:
            for node in [*extracted.functions, *extracted.facts, *extracted.preferences]:
                # Identity binding replaces provenance. Preserve explicit
                # source time separately from ingestion time for backfills.
                if source.reference_datetime is not None:
                    node.provenance["reference_datetime"] = source.reference_datetime.isoformat()
                if source.author_role or factual_capture:
                    node.provenance["author_role"] = source.author_role or "unknown"
                if factual_capture:
                    node.provenance["capture_input"] = "factual_capture_v1"
        if capture or factual_capture:
            scope_captured_data(extracted)

        # 1b. Scan all extracted typed nodes before any persistence path.
        self.scan_nodes_before_persistence(
            [*extracted.functions, *extracted.facts, *extracted.preferences]
        )

        # 1b2. Hot tier: the reference-based design publishes id-only hot
        # references AFTER persistence (see _publish_hot_references below);
        # no content is mirrored into the tier, so there is no capture-time
        # hot write here. Visibility is enforced at resolution time by the
        # store ACL - the single enforcement point.

        # 1c. Persist Fact / Preference nodes. Previously only Functions
        #     were stored, so fact/preference-intent paragraphs (e.g.
        #     "I prefer ...") were extracted and then silently dropped,
        #     making them unrecallable. Duck-typed: backends without the
        #     optional typed APIs skip with a debug trace.
        persisted_ids = list(self._persist_typed_nodes(
            extracted, store=store, supersede=source.author_role != "assistant",
        ))

        # 1c2. ADR-013 Stage 2: persist the verbatim raw-text layer so
        #      source_paragraphs references resolve and retrieval has the
        #      answer-bearing unit. Duck-typed: backends without the raw
        #      layer skip it (PG lands with the Phase-B migration window).
        #      MEMPLEX_RAW_PARAGRAPH_LAYER=0 disables it (A/B probes).
        if extracted.paragraphs and os.environ.get(
            "MEMPLEX_RAW_PARAGRAPH_LAYER", "1"
        ) not in {"0", "false", "False"}:
            persist_paragraphs = getattr(store, "persist_paragraphs", None)
            if callable(persist_paragraphs):
                identity_options: dict[str, Any] = (
                    {"authorization": context, "visibility": visibility}
                    if factual_capture
                    else {}
                )
                # Identity note (post-merge semantics, per the factual
                # lifecycle contract): paragraphs gain write-bound identity
                # ONLY through the authorized factual-capture path. Plain
                # writes stay identity-less (local-development-readable,
                # never adopted or widened by a later authorized replay) -
                # runtime recall of paragraphs flows through the store ACL
                # reference resolution either way.
                persist_paragraphs(
                    extracted.paragraphs,
                    trust_tier=tier,
                    source_hint=getattr(source, "type", "text") or "text",
                    **identity_options,
                )
                from memplex.models.paragraph import persisted_paragraph_id

                for paragraph in extracted.paragraphs:
                    raw_text = (paragraph.raw_text or "").strip()
                    if raw_text:
                        self._context_prefetch_cache.invalidate(persisted_paragraph_id(
                            getattr(source, "type", "text") or "text", paragraph.id, raw_text,
                        ))

        # 2. Persist Functions and graph edges after the unified typed scan.
        #    Functions retain the historical marker; other node types are
        #    guarded by their typed content and bounded internal risk cache.
        if extracted.functions:
            merge_result = store.merge(extracted.graph)
            if getattr(merge_result, "merged", False):
                # Existing merge contracts expose no canonical-ID mapping.
                # Re-read only final input IDs; never guess a name-matched alias.
                persisted_ids.extend(func.id for func in extracted.functions)
                for func in extracted.functions:
                    self._context_prefetch_cache.invalidate(func.id)

            # Invalidate graph builder cache so next write sees new data
            self._graph_builder.invalidate_cache()
            if self._config.graph.openie_enabled or os.environ.get(
                "MEMPLEX_OPENIE_WRITE", ""
            ).strip().lower() in {"1", "true", "yes"}:
                try:
                    self._run_openie_for_functions(store, extracted.functions)
                except Exception as exc:  # noqa: BLE001 - optional OpenIE never blocks write
                    logger.debug("write-time openie skipped: %s", exc)

        if factual_capture:
            persisted_ids.extend(self._augment_with_facts(
                extracted, source, context, store=store, visibility=visibility,
            ))

        # Hot candidates follow every foreground persistence phase. A scoped
        # committed read excludes failed nodes, unresolved merge aliases and
        # deferred batches. Raw paragraphs have no typed ACL identity and are
        # not promoted into this candidate tier.
        self._publish_hot_references(persisted_ids, context=context)

        # 3. Index maintenance: no background task is submitted here. The
        # historical BUILD_INDEX submission never executed - it read
        # ``source.id`` on a SourceDocument that has no ``id``, raised
        # AttributeError on every attempt, and the surrounding except
        # swallowed it. Enqueuing it for real is also unnecessary: the
        # lite FTS sidecar rebuilds lazily (generation-signature
        # invalidation on the next search), and the worker's
        # BUILD_INDEX handler remains available for explicit ops runs.

        # 4. Threshold-triggered background compaction.
        # Previously compaction was manual-only (or Claude Code's Stop hook).
        # Now when the corpus crosses warn_threshold, schedule a compaction
        # in the background worker so the store does not grow unbounded on
        # the non-Claude paths (CLI/HTTP/MCP/Codex). Hard limit forces it
        # even if a previous run is still pending.
        if not self._is_production_profile():
            self._maybe_schedule_compaction(store=store)

        return extracted

    def _persist_typed_nodes(
        self, extracted: ExtractedData, *, store: Any = None, supersede: bool = True,
    ) -> tuple[str, ...]:
        """Persist extracted Fact / Preference nodes through the store's
        optional typed APIs.

        Duck-typed: when the backend does not implement ``add_fact`` /
        ``add_preference`` the nodes are skipped with a debug log instead
        of failing the write. Individual persistence failures are also
        best-effort (debug-logged) so one bad node cannot lose the rest
        of the extraction. Returned IDs acknowledge successful individual
        store calls; hot publication separately verifies committed sources.
        """
        store = self.store if store is None else store
        persisted_ids: list[str] = []
        for kind, nodes, method_name in (
            ("fact", extracted.facts, "add_fact"),
            ("preference", extracted.preferences, "add_preference"),
        ):
            if not nodes:
                continue
            add = getattr(store, method_name, None)
            if not callable(add):
                logger.debug(
                    "store %s has no %s; skipping %d extracted %s node(s)",
                    type(store).__name__,
                    method_name,
                    len(nodes),
                    kind,
                )
                continue
            if kind == "fact" and supersede:
                self._supersede_contradicted_facts_batch(nodes, store)
            persisted_ids.extend(self._upsert_typed_nodes(store, nodes, add))

        return tuple(dict.fromkeys(persisted_ids))

    def _upsert_typed_nodes(
        self, store: Any, nodes: Sequence[Fact | Preference], add: Callable[..., Any],
    ) -> list[str]:
        batch = getattr(type(store), "add_typed_batch", None)
        if len(nodes) > 1 and callable(batch) and store.add_typed_batch(nodes):
            written = [node.id for node in nodes if node.id]
        else:
            written = []
            for node in nodes:
                try:
                    add(node)
                    if node.id:
                        written.append(node.id)
                except Exception as exc:  # noqa: BLE001 - one failed typed write must not lose its siblings
                    logger.debug("typed persistence failed for %s: %s", getattr(node, "id", "?"), exc)
        for memory_id in written:
            self._context_prefetch_cache.invalidate(memory_id)
        return written

    def _publish_hot_references(
        self, memory_ids: Sequence[str], *, context: AuthorizationContext,
    ) -> None:
        """Register IDs only after current committed, request-scoped proof."""
        if self._working_memory is None or not memory_ids:
            return
        try:
            reader = getattr(self._store_for(context), "read_context_nodes", None)
            if not callable(reader):
                return
            memory_ids = tuple(dict.fromkeys(memory_ids))
            nodes = reader(memory_ids)
            for memory_id in memory_ids:
                node = nodes.get(memory_id)
                # Raw dictionaries do not carry the typed authorization
                # contract. Never manufacture that identity from the writer.
                if not isinstance(node, MemoryNode) or node.id != memory_id:
                    continue
                if not self._is_node_visible(node, context):
                    continue
                self._working_memory.add_reference(
                    memory_id,
                    storage_namespace=self.storage_namespace(),
                    tenant_id=context.principal.tenant_id,
                )
        except Exception as exc:  # noqa: BLE001 - hot publication is best-effort, fail closed
            logger.debug("hot reference publication failed: %s", exc)

    def _invalidate_hot_references(
        self, memory_ids: Sequence[str], *, context: AuthorizationContext,
    ) -> None:
        """Best-effort local cleanup; current-source reads own correctness."""
        for memory_id in memory_ids:
            self._context_prefetch_cache.invalidate(memory_id)
        if self._working_memory is None:
            return
        for memory_id in memory_ids:
            try:
                self._working_memory.remove_reference(
                    memory_id,
                    storage_namespace=self.storage_namespace(),
                    tenant_id=context.principal.tenant_id,
                )
            except Exception as exc:  # noqa: BLE001 - cleanup cannot undo a successful mutation
                logger.debug("hot reference invalidation failed: %s", exc)

    def _supersede_contradicted_facts_batch(
        self, facts: Iterable[Fact], store: Any
    ) -> None:
        """Bi-temporal supersede (Zep-style) for a batch of new facts.

        Loads the existing-fact list once (not per-fact), then stamps
        ``invalid_at`` on stored facts occupying the same
        (subject, predicate) slot so contradicted claims are retained for
        point-in-time queries instead of being silently overwritten.
        Best-effort: a listing failure skips supersession (the write
        itself proceeds).
        """
        from memplex import temporal

        list_facts = getattr(store, "list_facts", None)
        if not callable(list_facts):
            return
        try:
            existing = list_facts()
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("fact supersession listing failed: %s", exc)
            return

        updates: list[Fact] = []
        for new_fact in facts:
            if not getattr(new_fact, "valid_from", None):
                new_fact.valid_from = temporal.now_iso()
            if IndirectInjectionGuard.is_suspected(new_fact):
                continue
            new_tier = int(getattr(new_fact, "trust_tier", 3) or 3)
            superseded = temporal.supersede_contradicted(
                new_fact,
                (
                    old_fact
                    for old_fact in existing
                    if capture_scopes_match(new_fact, old_fact)
                    and new_tier >= int(getattr(old_fact, "trust_tier", 3) or 3)
                    and not (
                        new_fact.provenance.get("capture_input") == "factual_capture_v1"
                        and new_fact.object_ == old_fact.object_
                    )
                ),
            )
            updates.extend(superseded)
            if superseded:
                logger.debug("superseded %d contradicted fact(s)", len(superseded))
        if updates:
            self._upsert_typed_nodes(store, updates, store.add_fact)

    def _maybe_schedule_compaction(self, *, store: Any = None) -> None:
        """Submit a background compaction when the corpus crosses thresholds.

        Reads ``compaction.warn_threshold`` (soft trigger) and
        ``compaction.hard_limit`` (force trigger) from config. Best-effort:
        a full worker queue or a counting failure never blocks the write.
        """
        try:
            store = self.store if store is None else store
            total = self._count_functions_exact(store)
            warn = self._config.compaction.warn_threshold
            hard = self._config.compaction.hard_limit
            if total >= hard or (total >= warn and self._worker.queue_depth == 0):
                self._worker.submit(
                    BackgroundTask.COMPACTION,
                    {"scope": "project", "triggered_by": "threshold", "total": total},
                )
                logger.debug(
                    "scheduled background compaction (total=%d, warn=%d, hard=%d)",
                    total,
                    warn,
                    hard,
                )
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("compaction scheduling check failed: %s", exc)

    @staticmethod
    def _count_functions_exact(store: Any) -> int:
        """Count Functions via the lightweight contract, falling back to pagination."""
        count = getattr(store, "count_functions", None)
        if callable(count):
            return int(count())
        total = 0
        while True:
            page = store.list_functions(offset=total, limit=10_000)
            count = len(page)
            total += count
            if count < 10_000:
                return total

    def write_text(
        self,
        text: str,
        source_type: str = "text",
        *,
        visibility: str = "workspace",
        authorization: AuthorizationContext | None = None,
        reference_datetime: datetime | None = None,
        author_role: str | None = None,
    ) -> ExtractedData:
        """Convenience: write raw text content.

        Parameters
        ----------
        text:
            Raw text to ingest.
        source_type:
            Source type string (``"text"`` | ``"file"`` | ``"url"`` |
            ``"clipboard"``).

        Returns
        -------
        ExtractedData
        """
        context = self._require_authorization(authorization)
        source = SourceDocument(
            type=source_type,
            content=text,
            source_type=SourceType.WIKI,
            reference_datetime=reference_datetime,
            author_role=author_role,
        )
        return self.write(source, visibility=visibility, authorization=context)

    # ════════════════════════════════════════════════════════════════
    #  Memory operations
    # ════════════════════════════════════════════════════════════════

    def get(
        self,
        memory_id: str,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> Function | None:
        """Retrieve a single memory node by ID, or ``None``.

        Functions resolve through ``store.get``; Fact/Preference nodes
        resolve through the optional typed store APIs (``get_fact`` /
        ``get_preference``) so capture/recall flows treat every memory
        type uniformly (previously a typed id always returned ``None``).
        """
        context = self._require_authorization(authorization)
        # The unbound development API is intentionally a compatibility
        # surface for local tooling. Production never reaches this branch
        # because ``_require_authorization`` rejects absent credentials.
        if authorization is None and self._is_local_development_context(context):
            node = self._typed_lookup_for(context).get(memory_id)
            if ((getattr(node, "provenance", {}) or {}).get("extraction") == "factual_capture_v1"
                    and not self._is_node_visible(node, context)):
                return None
        else:
            node = self._visible_node(memory_id, context)
        return node if node is None or self.is_safe_for_model(node) else None

    def get_timeline(
        self,
        memory_id: str,
        limit: int = 20,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> list:
        """Return a visible memory's changelog, hiding cross-scope IDs."""
        context = self._require_authorization(authorization)
        if self._visible_node(memory_id, context) is None:
            return []
        try:
            return list(self._store_for(context).get_timeline(memory_id, limit=limit))
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("get_timeline failed for %s: %s", memory_id, exc)
            return []

    def list_facts(
        self,
        as_of: str | None = None,
        limit: int = 1000,
        *,
        include_invalidated: bool = False,
        authorization: AuthorizationContext | None = None,
    ) -> list[Fact]:
        """List Fact nodes through the store's optional API, temporally scoped.

        Bi-temporal read surface: by default only facts whose
        (``valid_from``, ``invalid_at``) business-time interval covers *now*
        are returned. ``as_of`` (ISO datetime string) selects any point in
        time — the auditable history of superseded claims. Pass
        ``include_invalidated=True`` to bypass temporal filtering entirely.
        Visibility and injection safety follow the same rules as the other
        list surfaces.
        """
        from datetime import datetime as _dt

        from memplex import temporal

        context = self._require_authorization(authorization)
        store = self._store_for(context)
        list_fn = getattr(store, "list_facts", None)
        if not callable(list_fn):
            logger.debug(
                "store %s has no list_facts; returning empty list",
                type(store).__name__,
            )
            return []
        try:
            facts = list(list_fn(limit=limit))
            compatibility = authorization is None and self._is_local_development_context(context)
            visible = [fact for fact in facts if (
                compatibility and fact.provenance.get("extraction") != "factual_capture_v1"
            ) or self._is_node_visible(fact, context)]
            safe = [fact for fact in visible if self.is_safe_for_model(fact)]
            if include_invalidated:
                return safe
            point = None
            if as_of is not None:
                try:
                    point = _dt.fromisoformat(as_of)
                except ValueError:
                    point = None  # malformed as_of degrades to "now", never 500s
            return temporal.facts_valid_at(safe, as_of=point)
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("list_facts failed: %s", exc)
            return []

    def list_observations(
        self,
        category: str | None = None,
        owner: str | None = None,
        limit: int = 1000,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> list[Observation]:
        """List captured Observation nodes through the store's optional API.

        Thin pass-through to ``store.list_observations`` with *category*
        (see ``OBSERVATION_CATEGORIES``) and *owner* (namespace) filters.
        Duck-typed: backends without Observation listing support return
        ``[]`` with a debug trace instead of failing the caller.
        """
        context = self._require_authorization(authorization)
        store = self._store_for(context)
        list_fn = getattr(store, "list_observations", None)
        if not callable(list_fn):
            logger.debug(
                "store %s has no list_observations; returning empty list",
                type(store).__name__,
            )
            return []
        try:
            observations = list(list_fn(limit=limit, category=category, owner=owner))
            visible = observations if (
                authorization is None and self._is_local_development_context(context)
            ) else [
                observation
                for observation in observations
                if self._is_node_visible(observation, context)
            ]
            return [observation for observation in visible if self.is_safe_for_model(observation)]
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("list_observations failed: %s", exc)
            return []

    def add_observation(
        self,
        observation: Observation,
        *,
        visibility: str = "workspace",
        authorization: AuthorizationContext | None = None,
    ) -> Observation:
        """Bind and persist an Observation through the authorized store."""

        context = self._require_authorization(authorization)
        bind_node_identity(observation, context, visibility=visibility)
        self.scan_nodes_before_persistence([observation])
        add = getattr(self._store_for(context), "add_observation", None)
        if not callable(add):
            raise NotImplementedError(
                f"store {type(self.store).__name__} has no add_observation API"
            )
        add(observation)
        self._invalidate_hot_references((observation.id,), context=context)
        return observation

    def update_memory(
        self,
        memory_id: str,
        role: str,
        new_value: str,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> UpdateResult:
        """Update a Function's field value.

        Parameters
        ----------
        memory_id:
            Function ID to update.
        role:
            Which role field to modify (``"trigger"`` | ``"condition"`` |
            ``"action"`` | ``"benefit"``).
        new_value:
            New description text for the FieldValue.

        Returns
        -------
        UpdateResult
        """
        context = self._require_authorization(authorization)
        func = self._require_visible_node(memory_id, context)
        if not isinstance(func, Function):
            raise MemoryNotFoundError("Memory not found")

        old_value = None
        if (
            type(role) is not str
            or type(new_value) is not str
            or role not in {"trigger", "condition", "action", "benefit"}
        ):
            return UpdateResult(
                memory_id=memory_id,
                role="",
                new_value="",
                success=False,
                error="Unknown role",
            )
        def prepare(current: Function) -> None:
            # Recheck the locked row. A speculative failed edit must not
            # publish a process-wide risk marker for the unchanged memory.
            if not self._is_node_visible(current, context):
                raise MemoryNotFoundError("Memory not found")
            if IndirectInjectionGuard.is_suspected(current):
                current.attributes["memplex_injection_suspected"] = "true"

        store = self._store_for(context)
        update = getattr(store, "update_function_role", None)
        if callable(update):
            func, old_value = update(memory_id, role, new_value, before_persist=prepare)
        else:
            # Compatibility for third-party stores without atomic role edits.
            old_value = func.update_role(role, new_value)
            prepare(func)
            replace_function = getattr(store, "replace_function", None)
            if callable(replace_function):
                replace_function(func)
            else:
                store.add(func, SourceDocument(type="manual_update", source_type=SourceType.WIKI))
        self.scan_nodes_before_persistence([func])
        # Hot-tier invalidation: the stale hot reference must not outlive
        # the store update (reference resolution would re-read the node,
        # but dropping the reference keeps recall of the edited memory
        # from re-serving the pre-edit role through a cached resolution).
        self._invalidate_hot_references((memory_id,), context=context)

        return UpdateResult(
            memory_id=memory_id,
            role=role,
            old_value=old_value,
            new_value=new_value,
            version=func.version,
            success=True,
        )

    def delete(
        self,
        memory_id: str,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> None:
        """Delete a visible memory through its typed store boundary.

        ADR-013 Stage 3: the delete cascades to the node's verbatim
        paragraph rows once no remaining typed node references them
        (previously the typed node vanished while its raw text persisted
        forever). Paragraphs still referenced by other nodes are kept;
        backends without resident-collection scanning (the PostgreSQL
        request facade) skip the cascade - their ``delete_paragraph``
        remains the explicit path.
        """
        context = self._require_authorization(authorization)
        node = self._require_visible_node(memory_id, context)
        delete_method = {
            "fact": "delete_fact",
            "preference": "delete_preference",
            "observation": "delete_observation",
        }.get(getattr(node, "memory_type", ""), "delete")
        store = self._store_for(context)
        delete = getattr(store, delete_method, None)
        if not callable(delete):
            raise MemoryNotFoundError("Memory not found")
        delete(memory_id)
        # Hot-tier invalidation: the deleted node's hot reference must
        # not keep surfacing in recall (consistency boundary); the
        # reference design drops the id outright.
        self._invalidate_hot_references((memory_id,), context=context)
        self._cascade_orphaned_paragraphs(store, node)

    @staticmethod
    def _cascade_orphaned_paragraphs(store: Any, deleted_node: Any) -> None:
        """Delete the deleted node's paragraphs that no other typed node
        still references. Shared rows (multiple referencing nodes, or the
        content-addressed dedup of identical text observed elsewhere) stay
        resident - deleting them would sever another node's verbatim
        source."""
        candidates = [
            str(ref)
            for ref in (getattr(deleted_node, "source_paragraphs", None) or [])
            if ref
        ]
        if not candidates:
            return
        delete_paragraph = getattr(store, "delete_paragraph", None)
        if not callable(delete_paragraph):
            return
        collections: list[Any] = []
        for attr in ("_functions", "_facts", "_preferences"):
            resident = getattr(store, attr, None)
            if isinstance(resident, dict):
                collections.append(resident.values())
        if not collections:
            # No resident-collection scan surface (e.g. the PostgreSQL
            # request facade): references cannot be resolved here, so the
            # cascade is skipped rather than over-deleting shared rows.
            logger.debug(
                "paragraph cascade skipped: store exposes no resident collections"
            )
            return
        referenced: set[str] = set()
        for nodes in collections:
            for other in nodes:
                referenced.update(
                    str(ref)
                    for ref in (getattr(other, "source_paragraphs", None) or [])
                    if ref
                )
        for para_id in candidates:
            if para_id in referenced:
                continue
            try:
                delete_paragraph(para_id)
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("paragraph cascade delete failed for %s: %s", para_id, exc)

    # ════════════════════════════════════════════════════════════════
    #  Feedback
    # ════════════════════════════════════════════════════════════════

    def submit_feedback(
        self,
        memory_id: str,
        field_role: str,
        value_index: int,
        verdict: str,
        reason: str | None = None,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> None:
        """Submit user feedback on a memory field value.

        Parameters
        ----------
        memory_id:
            Function ID.
        field_role:
            Role of the field (``"trigger"`` | ``"action"`` | ...).
        value_index:
            Index within the FieldValue list.
        verdict:
            ``"correct"`` | ``"wrong"`` | ``"alternative"``.
        reason:
            Optional free-text explanation.
        """
        context = self._require_authorization(authorization)
        node = self._require_visible_node(memory_id, context)
        visibility = str(getattr(node, "visibility", None) or "workspace").strip().lower()
        fb = MemoryFeedback(
            memory_id=memory_id,
            field_role=field_role,
            value_index=value_index,
            verdict=FeedbackVerdict(verdict),
            reason=reason,
            source=context.principal.subject_id,
            owner=context.principal.subject_id,
            tenant_id=context.principal.tenant_id,
            owner_subject_id=context.principal.subject_id,
            workspace_id=context.workspace_id,
            visibility=visibility,
            provenance={
                **context.provenance,
                "agent_id": context.agent_id,
                "authentication_id": context.principal.authentication_id or "",
                "request_id": context.request_id,
                "session_id": context.session_id,
            },
        )
        self._feedback_store_for(context).record(fb)

    def apply_resolution(
        self,
        memory_id: str,
        field_role: str,
        action: str,
        new_value: str | None = None,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> dict:
        """Apply a resolution to a pending feedback review.

        Parameters
        ----------
        memory_id:
            Function ID.
        field_role:
            Field role under review.
        action:
            ``"accept"`` | ``"reject"`` | ``"merge"``.
        new_value:
            Replacement value when action is ``"merge"``.

        Returns
        -------
        dict
            ``{"status": "resolved", "action": action}``
        """
        context = self._require_authorization(authorization)
        self._require_visible_node(memory_id, context)
        self._feedback_store_for(context).resolve(memory_id, field_role, action)

        if action == "merge" and new_value:
            self.update_memory(
                memory_id,
                field_role,
                new_value,
                authorization=context,
            )

        return {"status": "resolved", "action": action}

    def get_pending_reviews(
        self,
        owner: str | None = None,
        limit: int = 100,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> list:
        """Return pending feedback reviews, optionally filtered by owner.

        Returns
        -------
        list[PendingReview]
        """
        context = self._require_authorization(authorization)
        pending = []
        for review in self._feedback_store_for(context).get_pending():
            node = self._visible_node(review.memory_id, context)
            if node is None:
                continue
            # ``owner`` remains a compatibility narrowing filter, but is
            # evaluated against the related memory rather than feedback
            # metadata supplied by a caller.
            if owner is not None and getattr(node, "owner", None) != owner:
                continue
            pending.append(review)
            if len(pending) >= limit:
                break
        return pending

    # ════════════════════════════════════════════════════════════════
    #  Management
    # ════════════════════════════════════════════════════════════════

    def health(self) -> dict:
        """Return health / readiness status.

        Status semantics are component-based: ``"healthy"`` when storage
        responds and the embedding service is present, ``"warning"`` when
        the embedding service is missing (retrieval degrades to FTS-only),
        ``"degraded"`` when storage errors. Whether the background worker
        has been started is reported separately via ``worker_running`` --
        not calling :meth:`start` is a lifecycle choice, not a component
        failure, so pre-start health no longer reports a spurious warning.

        Returns
        -------
        dict
            Keys: ``status``, ``backend``, ``functions_total``, ``edges_total``,
            ``queue_depth``, ``last_compaction``, ``injection_scans_detected_24h``,
            ``dead_letters_pending``, ``worker_running``, ``version``.
        """
        # Determine overall status
        try:
            self.store.list_functions(limit=1)
            storage_status = "ok"
        except Exception as exc:  # noqa: BLE001 - broad catch with explicit fallback handling
            storage_status = f"error: {exc}"

        worker_running = self._worker._running
        if storage_status != "ok":
            status = "degraded"
        elif self._embedding_service is None:
            status = "warning"
        else:
            status = "healthy"

        # Count functions
        try:
            functions_total = self._count_functions_exact(self.store)
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("health: list_functions failed, reporting 0: %s", exc)
            functions_total = 0

        # Count edges
        try:
            graph = self.store.get_graph()
            edges_total = len(graph.edges)
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("health: get_graph failed, reporting 0 edges: %s", exc)
            edges_total = 0

        # Queue depth
        queue_depth = self._worker.queue_depth

        # Last compaction
        last_compaction = self._worker.last_compaction
        last_compaction_iso: str | None = None
        if last_compaction is not None:
            last_compaction_iso = last_compaction.isoformat()

        # Injection scans detected in last 24h (prune stale date keys so
        # the map cannot grow one entry per day forever).
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        self._injection_scans.prune(today)
        injection_scans_detected_24h = self._injection_scans.count(today)

        # Dead letters (failed tasks)
        dead_letters_pending = self._worker.dead_letters_pending()

        # Version
        version = _package_version()

        payload: dict[str, Any] = {
            "status": status,
            "backend": self._config.storage.backend,
            "functions_total": functions_total,
            "edges_total": edges_total,
            "queue_depth": queue_depth,
            "last_compaction": last_compaction_iso,
            "injection_scans_detected_24h": injection_scans_detected_24h,
            "dead_letters_pending": dead_letters_pending,
            "worker_running": worker_running,
            "version": version,
            # Scalability/load indicators (for auto-adaptive decisions
            # and operator visibility into congestion).
            "sync": self._sync_health(),
        }
        authority_status_fn = getattr(self.store, "sqlite_authority_status", None)
        if callable(authority_status_fn):
            try:
                auth_status = authority_status_fn(quick_check=False)
                if isinstance(auth_status, dict) and auth_status.get("mode") != "json":
                    payload["sqlite_authority"] = auth_status
            except Exception as exc:  # noqa: BLE001 - diagnostics never break health
                logger.debug("health: sqlite_authority_status failed: %s", exc)
        return payload

    def runtime_status(self) -> dict[str, object]:
        """Return a fixed, low-information runtime status for operators."""
        return {
            "schema_version": 1,
            "lifecycle": self._runtime_lifecycle.state,
            "worker_running": bool(self._worker._running),
            "sync_enabled": self._sync_dispatcher is not None,
        }

    def operations_metrics_status(self) -> dict[str, object]:
        """Return only bounded counters consumed by the metrics endpoint."""
        try:
            from memplex.worker import TaskStatus

            worker_counts = self._worker._task_store.status_counts()
            worker_pending = worker_counts.get(TaskStatus.PENDING, 0)
            worker_leased = worker_counts.get(TaskStatus.RUNNING, 0)
            worker_dead_letters = worker_counts.get(TaskStatus.FAILED, 0)
        except Exception:  # noqa: BLE001 - broad catch with explicit fallback handling
            worker_pending = 0
            worker_leased = 0
            worker_dead_letters = 0
        sync = self.sync_status()
        # ``_postgres_resources`` is a PostgresSyncStorageResources when sync
        # ingress is enabled, and that wrapper deliberately exposes no pool
        # counters.  Degrade the three gauges to 0 in that case (same as the
        # no-resources case) instead of raising AttributeError.
        resources = self._postgres_resources
        return {
            "runtime_state": self._runtime_lifecycle.state,
            "worker_pending": worker_pending,
            "worker_leased": worker_leased,
            "worker_dead_letters": worker_dead_letters,
            "sync_pending": sync["pending"],
            "sync_leased": sync["leased"],
            "sync_dead_letters": sync["dead_letters"],
            "pool_business_leases": getattr(resources, "business_lease_count", 0),
            "pool_high_watermark": getattr(resources, "pool_high_watermark", 0),
            "pool_max_connections": getattr(resources, "pool_max_connections", 0),
            "shutdown_deadline_exceeded_total": 0,
        }

    def readiness_status(self) -> dict[str, object]:
        """Return fail-closed orchestration readiness without secret detail."""
        lifecycle = self._runtime_lifecycle.state
        storage_ready = True
        resources = self._postgres_resources
        if resources is not None:
            storage_ready = resources.state == "READY"
        elif lifecycle == "ready":
            try:
                self.store.list_functions(limit=1)
            except Exception:  # noqa: BLE001 - broad catch with explicit fallback handling
                storage_ready = False
        if lifecycle == "ready" and not storage_ready:
            try:
                self._runtime_lifecycle.mark_faulted()
            except RuntimeError as exc:
                logger.debug("suppressed RuntimeError in cleanup/degradation path: %s", exc)
            lifecycle = self._runtime_lifecycle.state
        ready = lifecycle == "ready" and storage_ready
        return {
            "schema_version": 1,
            "status": "ready" if ready else "not_ready",
            "lifecycle": lifecycle,
            "storage": "ready" if storage_ready else "unavailable",
        }

    def begin_draining(self) -> None:
        """Close readiness before any shutdown work begins."""
        if self._runtime_lifecycle.state in {"starting", "ready"}:
            self._runtime_lifecycle.start_draining()

    def _resolve_store_path(self) -> str:
        """Safely resolve the underlying storage path for display.

        Handles both bare stores (LiteMemoryStore) and wrapped stores
        (SyncableStore wrapping a local store) without raising.
        """
        # Try the store directly first.
        p = getattr(self.store, "_path", None)
        if p is not None:
            return str(p)
        # SyncableStore wraps a local store -- access it safely.
        local = getattr(self.store, "local", None)
        if local is not None:
            p = getattr(local, "_path", None)
            if p is not None:
                return str(p)
        return "unknown"

    def _sync_health(self) -> dict:
        """Return sync-layer congestion indicators.

        Operators and adaptive logic read these to decide whether to scale
        (add read-replicas, enable Redis, increase pull interval) or
        degrade (drop SSE connections to polling).
        """
        from memplex.sync import SyncableStore

        info: dict = {"enabled": False}
        if not isinstance(self.store, SyncableStore):
            return info
        store = self.store
        cfg = store._config
        info["enabled"] = cfg.active
        info["sse_enabled"] = cfg.sse_enabled
        info["sse_active"] = store._sse_thread is not None and store._sse_thread.is_alive()
        info["auto_pull_active"] = (
            store._auto_pull_thread is not None and store._auto_pull_thread.is_alive()
        )
        info["push_failures"] = store._push_failures
        info["pending_push_tasks"] = store.pending_push_tasks
        info["last_pull_at"] = store.last_pull_at
        # SSE subscriber count via the domain-owned registration point
        # (adapters register a provider at startup; no reverse import).
        try:
            info["sse_subscribers"] = _sse_subscriber_count_provider() if _sse_subscriber_count_provider else 0
        except Exception:  # noqa: BLE001 - broad catch with explicit fallback handling
            info["sse_subscribers"] = 0
        return info

    def stats(self) -> dict:
        """Return storage and usage statistics."""
        try:
            total = self._count_functions_exact(self.store)
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("stats: list_functions failed, reporting 0: %s", exc)
            total = 0

        graph = self.store.get_graph()
        total_edges = len(graph.edges)

        return {
            "total_functions": total,
            "total_edges": total_edges,
            "storage_backend": self._config.storage.backend,
            "embedding_model": self._config.embedding.model,
        }

    def policy(self, *, agent: str = "codex") -> dict:
        """Return the recall/capture policy this service will use by default.

        Wraps :func:`memplex.product.policy_show` so adapters do not need
        to reach into ``self._config`` (a private attribute) to render the
        policy surface. The returned dict matches the product schema.
        """
        from memplex.product import policy_show

        return policy_show(self._config, agent=agent)

    def storage_namespace(self) -> str:
        """Return the storage namespace tag for this service instance.

        Used by adapters to stamp/recall memories by storage boundary
        without reading ``store._path`` (a storage-internal attribute).
        Falls back to ``"service:{id}"`` when the store exposes no path.
        """
        store_path = getattr(self.store, "_path", None)
        if store_path is None:
            return f"service:{id(self)}"
        return str(store_path)

    def _resolve_context_snapshot(
        self, memory_ids: Sequence[str], *, authorization: AuthorizationContext,
    ) -> tuple[dict[str, Any], Counter[str]]:
        """Resolve committed sources with internal, aggregate-only diagnostics."""
        context = self._require_authorization(authorization)
        ids: list[str] = []
        seen: set[str] = set()
        for memory_id in memory_ids:
            if memory_id not in seen:
                seen.add(memory_id)
                ids.append(memory_id)
            if len(ids) >= MAX_CONTEXT_CANDIDATES:
                break
        dropped: Counter[str] = Counter()
        reader = getattr(self._store_for(context), "read_context_nodes", None)
        if not callable(reader):
            dropped["missing"] = len(ids)
            return {}, dropped
        if not ids:
            return {}, dropped
        lookup = _CommittedContextLookup(reader, ids)
        visibility = _SnapshotAuthorization(
            self._auth, context, lookup.get, lambda: lookup.failure_reason,
        )
        nodes: dict[str, Any] = {}
        for memory_id in ids:
            lookup.failure_reason = ""
            node = lookup.get(memory_id)
            if node is None:
                dropped[lookup.failure_reason or "missing"] += 1
                continue
            try:
                allowed, reason = visibility.check(node)
                if not allowed:
                    dropped[reason] += 1
                elif not self.is_safe_for_model(node):
                    dropped["unsafe"] += 1
                else:
                    nodes[memory_id] = node
            except Exception:  # noqa: BLE001 - one uncertain candidate fails closed
                dropped["lookup_error"] += 1
        return nodes, dropped

    def resolve_context_nodes(
        self, memory_ids: Sequence[str], *, authorization: AuthorizationContext,
    ) -> dict[str, Any]:
        """Return only current committed, authorized and safe source nodes."""
        nodes, _dropped = self._resolve_context_snapshot(memory_ids, authorization=authorization)
        return nodes

    def assemble_context(
        self, candidates: Sequence[ContextCandidate], *,
        authorization: AuthorizationContext,
        runtime_filter: Callable[[Any], bool],
        max_tokens: int,
    ) -> ContextAssembly:
        """Apply a host's pure predicate and the single final context renderer."""
        context = self._require_authorization(authorization)
        resolution_drops: Counter[str] = Counter()

        def resolve(ids: Sequence[str]) -> Mapping[str, Any]:
            nodes, dropped = self._resolve_context_snapshot(ids, authorization=context)
            resolution_drops.update(dropped)
            return nodes

        assembled = _assemble_context(
            candidates, resolve=resolve, allow=runtime_filter, max_tokens=max_tokens,
            now=datetime.now(UTC), risk_registry=self._injection_risks,
        )
        # The plain Mapping resolver intentionally omits inaccessible nodes.
        # Replace those generic leaf misses with their one precise reason;
        # no rejected IDs, identities or bodies enter diagnostic output.
        dropped = Counter(assembled.dropped)
        dropped["missing"] -= sum(resolution_drops.values())
        dropped.update(resolution_drops)
        return replace(
            assembled, dropped=MappingProxyType(dict(+dropped)),
            truncated=assembled.truncated or bool(dropped["lineage_limit"]),
        )

    def filter_and_wrap_for_context(
        self,
        results: list[SearchResult],
        *,
        max_tokens: int | None = None,
        authorization: AuthorizationContext | None = None,
    ) -> str | None:
        """Compatibility entry: current sources replace every result summary."""
        context = self._require_authorization(authorization)
        budget = self._config.retrieval.default_max_tokens if max_tokens is None else max_tokens
        return self.assemble_context(
            [ContextCandidate(result.func_id, "retrieval") for result in results],
            authorization=context, runtime_filter=lambda _node: True, max_tokens=budget,
        ).context

    # ── Knowledge tiering: promotion + cross-agent sharing ───────────

    _KNOWLEDGE_TIERS = frozenset({"personal", "domain", "team"})

    def promote(
        self,
        memory_id: str,
        tier: str,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> dict[str, object]:
        """Promote one memory into a curated knowledge tier.

        The memory→knowledge lifecycle: a captured node (tier ``None``)
        gains ``knowledge_tier`` ∈ {personal, domain, team} and the read
        scope implied by that tier — ``team`` widens visibility to the
        workspace so every member agent recalls it. Promotion is
        provenance-stamped (who promoted, when) and idempotent.

        Authorization: only the memory owner (or local development) may
        promote — a cross-agent **grant holder can read but never widen**
        (V1 fix: promoting someone else's private memory to team would
        leak it workspace-wide through a read-only grant).
        """
        if tier not in self._KNOWLEDGE_TIERS:
            raise ValueError(f"tier must be one of {sorted(self._KNOWLEDGE_TIERS)}")
        context = self._require_authorization(authorization)
        node = self._require_visible_node(memory_id, context)

        owner_subject = self._identity_value(node, "owner_subject_id", "memplex_subject_id")
        is_owner = owner_subject == context.principal.subject_id
        if not (is_owner or self._is_local_development_context(context)):
            raise PermissionError(
                "only the memory owner can promote to a knowledge tier"
            )

        node.knowledge_tier = tier
        if tier == "team":
            # Team knowledge is workspace-shared by definition.
            node.visibility = "workspace"
        node.version = getattr(node, "version", 1) + 1
        provenance = dict(getattr(node, "provenance", {}) or {})
        provenance["promoted_by"] = context.principal.subject_id
        provenance["promoted_at"] = datetime.now(UTC).isoformat()
        provenance["promoted_to_tier"] = tier
        node.provenance = provenance

        store = self._store_for(context)
        add = getattr(store, "add_fact", None)
        if callable(add) and getattr(node, "memory_type", "") == "fact":
            add(node)
            self._invalidate_hot_references((memory_id,), context=context)
        else:
            add_fn = getattr(store, "add", None)
            if callable(add_fn):
                from memplex.models import SourceDocument

                add_fn(node, SourceDocument(
                    type="promotion", content="", source_type=node.source_type
                ))
                self._invalidate_hot_references((memory_id,), context=context)
        return {
            "memory_id": memory_id,
            "tier": tier,
            "visibility": node.visibility,
            "version": node.version,
        }

    def share_with(
        self,
        memory_id: str,
        agent_id: str,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> dict[str, object]:
        """Grant one named agent read access to a user-private memory.

        Cross-agent directed sharing for the multi-agent team model: the
        grant lands in the node namespace (``memplex_grants``) and the
        authorization gate honours it for ``visibility="user"`` nodes.
        Only the owner (or local development) may share; grants are
        additive and idempotent.
        """
        if not agent_id or not str(agent_id).strip():
            raise ValueError("agent_id must be a non-empty string")
        agent_id = str(agent_id).strip()
        # V2 fix: the grant store is a comma-joined list in the node
        # namespace; a comma/whitespace-bearing id would silently split
        # into multiple grants at read time.
        if any(ch in agent_id for ch in ",\t\n\r"):
            raise ValueError("agent_id must not contain commas or whitespace")
        context = self._require_authorization(authorization)
        node = self._require_visible_node(memory_id, context)

        owner_subject = self._identity_value(node, "owner_subject_id", "memplex_subject_id")
        is_owner = owner_subject == context.principal.subject_id
        if not (is_owner or self._is_local_development_context(context)):
            raise PermissionError("only the memory owner can share a private memory")

        namespace = dict(getattr(node, "namespace", {}) or {})
        grants = [
            part.strip()
            for part in str(namespace.get("memplex_grants", "")).split(",")
            if part.strip()
        ]
        if agent_id not in grants:
            grants.append(agent_id)
        namespace["memplex_grants"] = ",".join(sorted(set(grants)))
        node.namespace = namespace

        store = self._store_for(context)
        add = getattr(store, "add_fact", None)
        if callable(add) and getattr(node, "memory_type", "") == "fact":
            add(node)
            self._invalidate_hot_references((memory_id,), context=context)
        return {"memory_id": memory_id, "granted_agents": grants}

    def improve(
        self,
        *,
        authorization: AuthorizationContext | None = None,
    ) -> dict[str, object]:
        """Run the proactive maintenance pass (Cognee ``improve``-style).

        Dedupes contradicting facts into bi-temporal history, expires
        shelf-lapsed facts, and rebuilds the search index. Read-only with
        respect to Functions/Preferences — this is the fact-layer
        counterpart to :meth:`compact`. See ``memplex/improve.py``.
        """
        from memplex.improve import improve_facts

        context = self._require_authorization(authorization)
        store = self._store_for(context)
        report = improve_facts(store)
        # Graph-builder cache must not serve pre-maintenance adjacency.
        self._graph_builder.invalidate_cache()
        return report

    def _resolve_sync_complete_fn(self) -> Callable[[str], str] | None:
        provider = getattr(self._llm, "llm", None) if self._llm is not None else None
        sub_providers = getattr(provider, "_providers", None)
        is_rule_only = provider is None or isinstance(provider, RuleBasedProvider) or (
            isinstance(sub_providers, (list, tuple))
            and all(isinstance(p, RuleBasedProvider) for p in sub_providers)
        )
        raw_complete = None if is_rule_only else getattr(provider, "complete", None)
        if not callable(raw_complete):
            return None
        raw_timeout = float(self._config.llm.enhancement_timeout_seconds)
        timeout = raw_timeout if raw_timeout > 0.0 else 5.0

        def _sync_complete(prompt: str) -> str:
            return str(self._run_async(lambda: raw_complete(prompt), timeout=timeout))

        return _sync_complete

    def _run_openie_for_functions(self, store: Any, functions: list[Function]) -> None:
        from memplex.processing.openie import build_openie_graph

        report = build_openie_graph(
            store,
            self._resolve_sync_complete_fn(),
            allow_deterministic=True,
            persist_facts=True,
            target_functions=functions,
        )
        if report.edges_created:
            self._graph_builder.invalidate_cache()

    def build_openie_graph(
        self,
        *,
        authorization: AuthorizationContext | None = None,
        complete_fn: Callable[[str], str] | None = None,
        allow_deterministic: bool = True,
        persist_facts: bool = True,
        max_nodes: int = 200,
    ) -> dict[str, Any]:
        """Extract OpenIE entity-relation triples and materialize multi-hop graph bridges."""
        from memplex.processing.openie import build_openie_graph as _build_openie_graph

        context = self._require_authorization(authorization)
        store = self._store_for(context)
        fn = complete_fn if complete_fn is not None else self._resolve_sync_complete_fn()
        report = _build_openie_graph(
            store,
            fn,
            allow_deterministic=allow_deterministic,
            persist_facts=persist_facts,
            max_nodes=max_nodes,
        )
        if report.edges_created:
            self._graph_builder.invalidate_cache()
        return report.to_dict()

    def reflect_trajectories(
        self,
        *,
        authorization: AuthorizationContext | None = None,
        complete_fn: Callable[[str], str] | None = None,
        allow_deterministic: bool = True,
        max_trajectories: int = 500,
    ) -> dict[str, Any]:
        """Run AgentRunbook-style cross-trajectory reflection & env-state reconciliation."""
        from memplex.processing.runbook_reflection import (
            reflect_trajectories as _reflect_trajectories,
        )

        context = self._require_authorization(authorization)
        store = self._store_for(context)
        fn = complete_fn if complete_fn is not None else self._resolve_sync_complete_fn()
        report = _reflect_trajectories(
            store,
            fn,
            allow_deterministic=allow_deterministic,
            max_trajectories=max_trajectories,
        )
        if report.runbooks_created or report.env_superseded:
            self._graph_builder.invalidate_cache()
        return report.to_dict()

    @staticmethod
    def resolve_visual_attachments(
        results: Sequence[SearchResult],
        *,
        max_images: int = 6,
        screenshot_root: str | Path | None = None,
        include_base64: bool = False,
    ) -> list[dict[str, Any]]:
        """Resolve ranked multimodal screenshot attachments from query results."""
        from memplex.processing.multimodal import (
            resolve_visual_attachments as _resolve_visual_attachments,
        )

        return _resolve_visual_attachments(
            list(results),
            max_images=max_images,
            screenshot_root=screenshot_root,
            include_base64=include_base64,
        )

    def build_entity_hubs(
        self,
        *,
        authorization: AuthorizationContext | None = None,
        complete_fn: Callable[[str], str] | None = None,
        force: bool = False,
        allow_deterministic: bool = False,
    ) -> dict[str, Any]:
        """Materialize cross-session entity hubs for the authorized scope."""
        from memplex.entity_hubs import HubReport, _deterministic_mode_enabled
        from memplex.entity_hubs import build_entity_hubs as _build_entity_hubs

        context = self._require_authorization(authorization)
        store = self._store_for(context)
        fn = complete_fn
        if fn is None:
            provider = getattr(self._llm, "llm", None) if self._llm is not None else None
            sub_providers = getattr(provider, "_providers", None)
            is_rule_only = provider is None or isinstance(provider, RuleBasedProvider) or (
                isinstance(sub_providers, (list, tuple))
                and all(isinstance(p, RuleBasedProvider) for p in sub_providers)
            )
            raw_complete = None if is_rule_only else getattr(provider, "complete", None)
            if callable(raw_complete):
                raw_timeout = float(self._config.llm.enhancement_timeout_seconds)
                timeout = raw_timeout if raw_timeout > 0.0 else 5.0

                def _sync_complete(prompt: str) -> str:
                    return str(self._run_async(lambda: raw_complete(prompt), timeout=timeout))

                fn = _sync_complete
            elif not _deterministic_mode_enabled(allow_deterministic):
                return HubReport(enabled=force, note="no real LLM provider available").to_dict()

        report = _build_entity_hubs(
            store, fn, force=force, allow_deterministic=allow_deterministic
        )
        if report.created:
            self._graph_builder.invalidate_cache()
        return report.to_dict()

    def backfill_embeddings(
        self,
        *,
        limit: int = 100,
        authorization: AuthorizationContext | None = None,
    ) -> dict[str, int]:
        """Re-embed ACL-visible rows missing stored vectors (e.g., after inbound PG sync)."""
        context = self._require_authorization(authorization)
        store = self._store_for(context)
        backfill = getattr(store, "backfill_missing_embeddings", None)
        if not callable(backfill):
            return {
                "scanned": 0,
                "updated": 0,
                "functions": 0,
                "facts": 0,
                "preferences": 0,
                "failed": 0,
            }
        return dict(backfill(limit=limit))

    def compact(self, scope: str = "project") -> CompactionResult:
        """Run the compaction pipeline synchronously.

        Parameters
        ----------
        scope:
            ``"session"`` | ``"project"`` | ``"global"``.
        """
        compaction_scope = CompactionScope(scope)
        # CompactionPipeline.run is async; run it in a thread
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(asyncio.run, self._compaction.run(compaction_scope)).result()
        # Record last compaction timestamp
        self._worker._last_compaction = datetime.now(UTC)
        return result

    def start(self) -> None:
        """Start the background worker thread (+ auto-pull/SSE if configured)."""
        if self._runtime_lifecycle.state == "ready":
            return
        try:
            self._worker.start()
            if self._sync_dispatcher is not None:
                self._sync_dispatcher.start()
            # If the store is sync-enabled, start the periodic pull thread and
            # the SSE push-notification listener so this node stays current with
            # the central server without manual 'sync sync pull'.
            from memplex.sync import SyncableStore

            if isinstance(self.store, SyncableStore):
                self.store.start_auto_pull()
                self.store.start_sse_listener()
            if self._config.sleep_time.enabled:
                self._sleep_time.start()
            self._runtime_lifecycle.mark_ready()
        except BaseException:
            if self._runtime_lifecycle.state == "starting":
                self._runtime_lifecycle.mark_faulted()
            raise

    def stop(self, *, drain_sync: bool = True) -> dict[str, object]:
        """Stop the background worker thread (+ auto-pull/SSE if running).

        Pending async sync pushes are flushed first so writes accepted
        before shutdown reach the remote instead of dying with the
        process.
        """
        with self._lifecycle_condition:
            if self._service_stop_state == "stopped":
                assert self._service_stop_result is not None
                return self._service_stop_result
            if self._service_stop_state == "faulted":
                assert self._service_stop_error is not None
                raise self._service_stop_error
            if self._service_stop_state == "stopping":
                while self._service_stop_state == "stopping":
                    self._lifecycle_condition.wait()
                if self._service_stop_state == "faulted":
                    assert self._service_stop_error is not None
                    raise self._service_stop_error
                assert self._service_stop_result is not None
                return self._service_stop_result
            self._service_stop_state = "stopping"
            self.begin_draining()
        try:
            self._sleep_time.stop()
            result = self._stop_runtime(drain_sync=drain_sync)
        except BaseException as exc:
            if self._runtime_lifecycle.state == "draining":
                self._runtime_lifecycle.mark_faulted()
            with self._lifecycle_condition:
                self._service_stop_error = exc
                self._service_stop_state = "faulted"
                self._lifecycle_condition.notify_all()
            raise
        with self._lifecycle_condition:
            if self._runtime_lifecycle.state == "draining":
                self._runtime_lifecycle.mark_stopped()
            self._service_stop_result = result
            self._service_stop_state = "stopped"
            self._lifecycle_condition.notify_all()
            return result

    def _stop_runtime(self, *, drain_sync: bool) -> dict[str, object]:
        """Perform the single-owner shutdown sequence used by :meth:`stop`."""
        from memplex.sync import SyncableStore

        primary_error: BaseException | None = None
        sync_result = None
        worker_result = None
        try:
            if (
                self._sync_dispatcher is not None
                and not drain_sync
                and self._sync_dispatcher.running
            ):
                raise RuntimeError(
                    "cannot skip sync drain after dispatcher start"
                )
            if self._sync_dispatcher is not None and drain_sync:
                sync_result = self._sync_dispatcher.stop(
                    self._config.sync.drain_timeout_seconds
                )
            if isinstance(self.store, SyncableStore):
                self.store.flush_push()
                self.store.stop_sse_listener()
                self.store.stop_auto_pull()
            worker_result = self._worker.stop(
                timeout=self._config.worker.drain_timeout_seconds
            )
            # Flush any coalesced read-path access_count increments before
            # draining the single-writer queue so graceful shutdown persists
            # frequency signals cleanly.
            try:
                flush_access = getattr(self.store, "flush_pending_access", None)
                if callable(flush_access):
                    flush_access()
            except Exception as exc:  # noqa: BLE001 - best-effort shutdown flush
                logger.debug("pending access flush on stop skipped: %s", exc)
            # B4 single-writer queue: drain queued mutations after the
            # worker stopped. The queue itself stays restartable: the CLI
            # command pattern reuses one service across stop() cycles
            # (make service -> command -> stop -> next command), so a
            # hard queue close here would break the next mutation. SQLite
            # handles can be released and opened again on demand. Scoped
            # facades (HTTP ACL wrappers) may reject the attribute probe
            # entirely - they own no queue, nothing to drain.
            try:
                _durability = getattr(self.store, "_durability", None)
                _single_writer = getattr(_durability, "_single_writer", None)
                if _single_writer is not None:
                    _single_writer.drain()
                close_writers = getattr(self.store, "close_sqlite_writers", None)
                if callable(close_writers):
                    close_writers()
            except Exception as exc:  # noqa: BLE001 - probe-only, no queue to drain
                logger.debug("Lite writer cleanup skipped: %s", exc)
        except BaseException as exc:  # noqa: BLE001 - shutdown/cleanup semantics; primary error stays authoritative
            primary_error = exc
        try:
            self._async_runner.close()
        except Exception as exc:  # noqa: BLE001 - best-effort async runner cleanup
            logger.debug("async LLM runner close skipped: %s", exc)
        try:
            self._close_postgres_resources_once()
        except BaseException:
            if primary_error is None:
                raise
        if primary_error is not None:
            raise primary_error
        return {
            "sync": None if sync_result is None else sync_result.to_dict(),
            "worker": None if worker_result is None else worker_result.to_dict(),
        }

    def sync_status(self) -> dict[str, int]:
        """Return durable sync counters without exposing peer transport data."""
        if self._sync_dispatcher is None:
            return {
                "pending": 0,
                "leased": 0,
                "delivered": 0,
                "disabled_targets": 0,
                "dead_letters": 0,
            }
        return self._sync_dispatcher.status().to_dict()

    def drain_sync(self, deadline: float | None = None) -> SyncDrainResult:
        """Synchronously drain local-origin durable deliveries."""
        if self._sync_dispatcher is None:
            from memplex.sync_protocol import SyncDrainResult

            return SyncDrainResult(True, 0, 0, 0, 0, False)
        timeout = (
            self._config.sync.drain_timeout_seconds
            if deadline is None
            else deadline
        )
        return self._sync_dispatcher.drain(timeout)

    def replay_sync_dead_letter(self, target_id: str, event_id: str) -> bool:
        """Replay one durable terminal delivery by stable peer identity."""
        if self._sync_dispatcher is None:
            return False
        return self._sync_dispatcher.replay(target_id, event_id)

    def list_sync_dead_letters(self, *, limit: int = 100) -> list[dict[str, object]]:
        """List fixed-code DLQ entries without peer URLs or exceptions."""
        if self._sync_dispatcher is None:
            return []
        return [
            item.to_dict()
            for item in self._sync_dispatcher.list_dead_letters(limit=limit)
        ]

    def pull_sync(
        self,
        target_id: str,
        *,
        max_pages: int = 100,
    ) -> PullResult:
        """Pull bounded signed pages from one configured peer."""
        if self._sync_dispatcher is None:
            raise RuntimeError("sync dispatcher is not configured")
        return self._sync_dispatcher.pull(
            target_id,
            max_pages=max_pages,
            page_size=self._config.sync.page_size,
        )

    # ── Memory type detection ─────────────────────────────────────
    # Exposed as a bound staticmethod for backward-compatible callers
    # (e.g. ``MemplexService._detect_memory_type(text)``); the real
    # implementation lives at module scope above.
    _detect_memory_type = staticmethod(_detect_memory_type)
