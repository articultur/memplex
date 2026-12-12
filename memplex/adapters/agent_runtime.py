"""Portable agent memory runtime.

This module gives Codex, Claude Code, OpenClaw, Hermes, Antigravity, and similar
agents a shared production-to-consumption loop:

1. recall relevant memories before a prompt;
2. capture a completed turn in the background path;
3. optionally prefetch context for the next turn.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import logging
import re
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import Any

from memplex.adapters._shared import (
    MAX_MODEL_SEARCH_CANDIDATES,
    MAX_MODEL_SEARCH_RESULTS,
    MAX_MODEL_TOKEN_BUDGET,
)
from memplex.auth import (
    AuthorizationContext,
    Principal,
    resolve_environment_authorization,
)
from memplex.context import (
    MAX_CONTEXT_CANDIDATES,
    ContextCacheKey,
    ContextCandidate,
    ContextCandidateCache,
    project_context_results,
    redact_context_explanation,
    retrieval_candidates,
)
from memplex.core.hooks.policy import hash_event_payload
from memplex.intent import classify_observation, detect_memory_type
from memplex.models import ExtractedData, Function, Observation, QueryResult, SearchResult
from memplex.service import MemplexService

logger = logging.getLogger(__name__)

MEMORY_VISIBILITIES = frozenset({"session", "workspace", "user"})
AGENT_MANIFEST_SCHEMA_VERSION = 1
DEFAULT_MEMORY_VISIBILITY = "workspace"


_REQUEST = re.compile(
    r"^(?:what|when|where|which|who|whose|why|how|is|are|can|could|please|would|should|"
    r"check|verify|confirm|find|save|test|tell|show|review|ensure|explain|list|look up)\b"
    r"|^(?:请|帮我|检查|确认|核验|验证|查询|查找|是否|什么|为什么|如何|怎么)|是否|[?？]",
    re.IGNORECASE,
)


def _has_typed_assertion(message: str) -> bool:
    """Keep declarative facts and preferences independently correctable.

    A request such as 'Which build is ready?' also contains a copula.
    It still needs its answer in the same passage for later handoff.
    """
    return any(
        line and not _REQUEST.search(line) and detect_memory_type(line) in {"fact", "preference"}
        for line in (part.strip() for part in message.splitlines())
    )


@dataclass(frozen=True)
class AgentProfile:
    """Installation and behavior contract for one agent family."""

    name: str
    display_name: str
    integration_modes: list[str]
    hook_events: list[str]
    tools: list[str]
    capabilities: dict[str, bool]
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class RecalledContext:
    """Context returned to an adapter before a model turn."""

    agent: str
    context: str
    source: str
    query: str
    total: int
    tokens_used: int = 0
    est_tokens: int = 0
    max_tokens: int = 0
    truncated: bool = False


AGENT_PROFILES: dict[str, AgentProfile] = {
    "codex": AgentProfile(
        name="codex",
        display_name="Codex",
        integration_modes=["mcp", "cli", "hooks"],
        hook_events=["session_start", "user_prompt_submit", "post_tool_use", "stop"],
        tools=[
            "memory_search",
            "memory_add",
            "memory_get",
            "memory_update",
            "memory_delete",
            "memory_observations",
            "memory_turn_end",
        ],
        capabilities={
            "auto_capture": True,
            "auto_recall": True,
            "background_consolidation": True,
            "zero_latency_prefetch": False,
        },
        config={
            "mcp": {"command": "python -m memplex.adapters.mcp_server"},
            "hooks": {"user_prompt_submit": "memplex agent recall --agent codex"},
        },
    ),
    "claude-code": AgentProfile(
        name="claude-code",
        display_name="Claude Code",
        integration_modes=["plugin", "mcp", "lifecycle-hooks", "cli"],
        hook_events=[
            "SessionStart",
            "UserPromptSubmit",
            "PreToolUse",
            "PostToolUse",
            "PreCompact",
            "Stop",
        ],
        tools=[
            "memory_search",
            "memory_add",
            "memory_get",
            "memory_update",
            "memory_delete",
            "memory_feedback",
            "memory_pending_reviews",
            "memory_resolve",
            "memory_health",
            "memory_observations",
        ],
        capabilities={
            "auto_capture": True,
            "auto_recall": True,
            "background_consolidation": True,
            "zero_latency_prefetch": False,
        },
        config={
            "plugin": "plugin/hooks/hooks.json",
            "mcp": {"command": "python -m memplex.adapters.mcp_server"},
        },
    ),
    "openclaw": AgentProfile(
        name="openclaw",
        display_name="OpenClaw",
        integration_modes=["native-plugin", "plugin-slot", "cli", "mcp"],
        hook_events=["before_prompt_build", "agent_end", "session_end"],
        tools=["memory_recall", "memory_store"],
        capabilities={
            "auto_capture": True,
            "auto_recall": True,
            "background_consolidation": True,
            "zero_latency_prefetch": False,
        },
        config={
            "plugins": {
                "slots": {"memory": "memplex"},
                "entries": {
                    "memplex": {
                        "enabled": True,
                        "hooks": {"allowConversationAccess": True},
                        "config": {
                            "autoRecall": True,
                            "autoCapture": True,
                            "tokenBudget": 1500,
                            "visibility": "workspace",
                        },
                    }
                },
            }
        },
    ),
    "hermes": AgentProfile(
        name="hermes",
        display_name="Hermes Agent",
        integration_modes=["memory-provider", "cli", "mcp"],
        hook_events=[
            "prefetch",
            "queue_prefetch",
            "sync_turn",
            "on_pre_compress",
            "on_session_end",
            "on_session_switch",
        ],
        tools=["memplex_search", "memplex_conclude"],
        capabilities={
            "auto_capture": True,
            "auto_recall": True,
            "background_consolidation": True,
            "zero_latency_prefetch": True,
        },
        config={
            "memory": {"provider": "memplex"},
            "host_contract": {
                "kind": "bridge-backed-memory-provider",
                "upstream_repository": "https://github.com/NousResearch/hermes-agent",
                "upstream_version": "v2026.8.3",
                "upstream_tag_commit": "7de39e700d2c329e15d32eb0b96e2f7cdd9fbdb2",
                "source_revision": "3c27eb6234bf91b8ceee9e9071591b31e9b148cb",
                "source_path": "agent/memory_provider.py",
                "source_url": (
                    "https://github.com/NousResearch/hermes-agent/blob/"
                    "3c27eb6234bf91b8ceee9e9071591b31e9b148cb/agent/memory_provider.py"
                ),
                "source_sha256": (
                    "678c9150852f2018182e08622ae25b495"
                    "360fd5099747f823c35e00cce08d8dd"
                ),
            },
            "memplex": {
                "user_id": "${MEMPLEX_USER_ID}",
                "agent_id": "hermes",
                "prefetch": True,
                "rerank": True,
            },
        },
    ),
    "antigravity": AgentProfile(
        name="antigravity",
        display_name="Antigravity",
        integration_modes=["native-plugin", "mcp", "lifecycle-hooks", "skills", "rules", "cli"],
        hook_events=["SessionStart", "PreInvocation", "PostToolUse", "Stop"],
        tools=[
            "memory_search",
            "memory_add",
            "memory_get",
            "memory_update",
            "memory_delete",
            "memory_feedback",
            "memory_pending_reviews",
            "memory_resolve",
            "memory_health",
            "memory_observations",
            "memory_turn_begin",
            "memory_turn_end",
        ],
        capabilities={
            "auto_capture": True,
            "auto_recall": True,
            "background_consolidation": True,
            "zero_latency_prefetch": False,
        },
        config={
            "plugin": "plugins/memplex-antigravity/plugin.json",
            "mcp": {"command": "python -m memplex.adapters.antigravity_plugin mcp"},
            "hooks": {
                "config": "plugins/memplex-antigravity/hooks.json",
                "pre_invocation": "bash ./scripts/antigravity-plugin.sh hook",
            },
            "rules": "plugins/memplex-antigravity/rules/AGENTS.md",
            "skills": "plugins/memplex-antigravity/skills/",
        },
    ),
}

def _normalise_agent(agent: str) -> str:
    key = (agent or "codex").strip().lower().replace("_", "-")
    aliases = {
        "claude": "claude-code",
        "claudecode": "claude-code",
        "claude_code": "claude-code",
        "open-claw": "openclaw",
        "agy": "antigravity",
        "anti-gravity": "antigravity",
        "antigravity-cli": "antigravity",
        "antigravity-ide": "antigravity",
    }
    return aliases.get(key, key)


def list_agent_profiles() -> dict[str, dict[str, Any]]:
    """Return all supported agent profiles as JSON-serialisable dicts."""

    return {name: _manifest_from_profile(profile) for name, profile in AGENT_PROFILES.items()}


def _manifest_from_profile(profile: AgentProfile) -> dict[str, Any]:
    manifest = asdict(profile)
    manifest.update(
        {
            "schema_version": AGENT_MANIFEST_SCHEMA_VERSION,
            "memory_contract": {
                "default_visibility": DEFAULT_MEMORY_VISIBILITY,
                "supported_visibilities": sorted(MEMORY_VISIBILITIES),
                "workspace_identity": "canonical_project_path",
                "shared_store": True,
                "cross_host_recall": True,
                "provenance_fields": [
                    "memplex_source_agent",
                    "memplex_source_session_id",
                ],
            },
        }
    )
    return manifest


def get_agent_manifest(agent: str) -> dict[str, Any]:
    """Return install/runtime hints for an agent family."""

    key = _normalise_agent(agent)
    try:
        profile = AGENT_PROFILES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(AGENT_PROFILES))
        raise ValueError(f"Unsupported agent {agent!r}. Supported: {supported}") from exc
    return _manifest_from_profile(profile)


def describe_memory_scope(
    *,
    agent: str,
    user_id: str | None,
    session_id: str,
    project_path: str | Path | None,
    storage_namespace: str,
    visibility: str = DEFAULT_MEMORY_VISIBILITY,
    workspace_id: str | None = None,
) -> dict[str, Any]:
    """Describe the exact namespace contract used by agent runtimes.

    The returned read filters are OR branches.  The final two branches are
    compatibility reads for memories captured before explicit visibility and
    workspace provenance were introduced.
    """

    selected_agent = _normalise_agent(agent)
    get_agent_manifest(selected_agent)
    selected_visibility = str(visibility or DEFAULT_MEMORY_VISIBILITY).lower()
    if selected_visibility not in MEMORY_VISIBILITIES:
        supported = ", ".join(sorted(MEMORY_VISIBILITIES))
        raise ValueError(
            f"Unsupported memory visibility {selected_visibility!r}. Supported: {supported}"
        )
    user = user_id or "default"
    session = session_id or "default"
    if workspace_id is None:
        project = str(Path(project_path or Path.cwd()).expanduser().resolve(strict=False))
        workspace = project
    else:
        project = str(project_path or workspace_id)
        workspace = str(workspace_id)
    namespace = str(storage_namespace)
    # ``memplex_storage_namespace`` identifies the physical local cache, not
    # the authenticated principal.  Explicit visibility records are allowed
    # to cross cache boundaries through remote sync; tenant / subject /
    # workspace authorization is enforced by the service.  Keep the storage
    # namespace only on the legacy branch, whose older records have no
    # principal-scoped visibility metadata to authorize against.
    common = {"memplex_user_id": user}
    read_filters: list[dict[str, str | None]] = [
        # Team-tier knowledge: promoted via service.promote(id, "team"),
        # workspace-shared by definition — any member agent reads it
        # regardless of which user captured it (S4 fix: previously every
        # branch pinned memplex_user_id to the reader, so cross-user team
        # recall returned zero at the runtime layer).
        {
            "memplex_visibility": "workspace",
            "memplex_workspace_id": workspace,
            "knowledge_tier": "team",
        },
        {
            **common,
            "memplex_visibility": "session",
            "memplex_workspace_id": workspace,
            "memplex_source_agent": selected_agent,
            "memplex_source_session_id": session,
        },
        {
            **common,
            "memplex_visibility": "workspace",
            "memplex_workspace_id": workspace,
        },
        {
            **common,
            "memplex_visibility": "user",
        },
        # Remote sync re-binds the payload to the server-authenticated
        # principal and is allowed to retain only this canonical projection.
        # The service ACL has already enforced tenant + base visibility before
        # this metadata filter runs; the subject check preserves the runtime's
        # per-user workspace semantics without coupling it to one local cache.
        {"memplex_subject_id": user},
        {
            **common,
            "memplex_storage_namespace": namespace,
            "memplex_visibility": None,
            "memplex_agent": selected_agent,
            "memplex_session_id": session,
            "memplex_project_path": project,
        },
        {
            "memplex_user_id": user,
            "memplex_session_id": session,
            "memplex_visibility": None,
            "memplex_legacy_typed": "true",
        },
    ]
    write_namespace = {
        "memplex_agent": selected_agent,
        "memplex_user_id": user,
        "memplex_session_id": session,
        "memplex_project_path": project,
        "memplex_storage_namespace": namespace,
        "memplex_visibility": selected_visibility,
        "memplex_workspace_id": workspace,
        "memplex_source_agent": selected_agent,
        "memplex_source_session_id": session,
    }
    return {
        "schema_version": AGENT_MANIFEST_SCHEMA_VERSION,
        "agent": selected_agent,
        "identity": {
            "user_id": user,
            "session_id": session,
            "project_path": project,
            "workspace_id": workspace,
            "storage_namespace": namespace,
        },
        "visibility": {
            "default": DEFAULT_MEMORY_VISIBILITY,
            "write": selected_visibility,
            "supported": sorted(MEMORY_VISIBILITIES),
            "read_order": [
                "session",
                "workspace",
                "user",
                "canonical-principal",
                "legacy",
            ],
        },
        "write_namespace": write_namespace,
        "read_namespace_filters": read_filters,
        "provenance": {
            "source_agent": selected_agent,
            "source_session_id": session,
        },
    }


class AgentMemoryRuntime:
    """Shared auto-recall / auto-capture / prefetch loop for agent adapters."""

    def __init__(
        self,
        service: MemplexService | None = None,
        agent: str = "codex",
        user_id: str | None = None,
        session_id: str = "default",
        project_path: str | Path | None = None,
        top_k: int = 5,
        token_budget: int = 1500,
        auto_capture: bool = True,
        auto_recall: bool = True,
        prefetch: bool | None = None,
        authorization: AuthorizationContext | None = None,
    ) -> None:
        if service is None:
            # Self-created services must be started so the background
            # worker (consolidation, dead-letter retry) actually runs;
            # caller-provided services are owned -- and started -- by
            # the caller.
            service = MemplexService()
            service.start()
        self.service = service
        if authorization is not None and not isinstance(authorization, AuthorizationContext):
            raise TypeError("authorization must be an AuthorizationContext")
        requested_agent = _normalise_agent(agent)
        profile = str(
            getattr(
                getattr(getattr(service, "_config", None), "deployment", None),
                "profile",
                "development",
            )
        ).strip().lower()
        sync_config = getattr(getattr(service, "store", None), "_config", None)
        remote_active = bool(getattr(sync_config, "active", False))

        # Explicit compatibility identity is retained only in development.
        # Never replace an explicit caller context with adapter parameters.
        if authorization is not None:
            principal = authorization.principal
            compatibility_context = (
                principal.tenant_id == "local"
                and principal.subject_id == "local-development"
                and "local-development" in principal.roles
                and authorization.workspace_id == "local-development"
                and authorization.provenance.get("trust_boundary") == "local-development"
            )
            if compatibility_context and (profile == "production" or remote_active):
                raise PermissionError(
                    "local-development authorization is not valid for production or remote sync"
                )

        # A trusted host-bound context selects the host. A generic explicit
        # context remains generic: selecting a host cannot grant its identity.
        context_agent = ""
        if authorization is not None and authorization.agent_id:
            candidate = _normalise_agent(authorization.agent_id)
            if candidate in AGENT_PROFILES:
                context_agent = candidate
        self.agent = context_agent or requested_agent
        if self.agent not in AGENT_PROFILES:
            get_agent_manifest(self.agent)
        requested_user = str(user_id or "default").strip() or "default"
        requested_session = str(session_id or "default").strip() or "default"
        requested_project = str(
            Path(project_path or Path.cwd()).expanduser().resolve(strict=False)
        )
        if authorization is None:
            authorization = resolve_environment_authorization(
                agent_id=self.agent,
                session_id=requested_session,
                provenance={"transport": "agent-runtime"},
                require_registry=profile == "production" or remote_active,
            )
        if authorization is not None:
            self.authorization_context = authorization
            self.user_id = authorization.principal.subject_id
            # A trusted context with no session deliberately does not fall
            # back to a caller-supplied session identifier.
            self.session_id = authorization.session_id or "default"
            self.project_path = authorization.workspace_id
        else:
            self.user_id = requested_user
            self.session_id = requested_session
            self.project_path = requested_project
            self.authorization_context = self._local_process_authorization()
        self.workspace_id = self.project_path
        self.top_k = top_k
        self.token_budget = token_budget
        self.auto_capture = auto_capture
        self.auto_recall = auto_recall
        capabilities = AGENT_PROFILES[self.agent].capabilities
        # Historical capability key: candidate prefetch enablement, not a
        # zero-latency or no-validation guarantee. Preserve host defaults.
        self.prefetch_enabled = (
            capabilities.get("zero_latency_prefetch", False) if prefetch is None else prefetch
        )
        # Older duck-typed service integrations receive a service-owned cache
        # as well. Real MemplexService instances initialize it at construction.
        if not isinstance(getattr(service, "_context_prefetch_cache", None), ContextCandidateCache):
            service._context_prefetch_cache = ContextCandidateCache()
        self._prefetch_cache = service._context_prefetch_cache
        # Deduplication key of the most recent captured turn; consecutive
        # identical captures (e.g. PostToolUse + Stop hooks both firing for
        # the same turn) are dropped. Shared policy: core.hooks.policy.
        self._last_capture_key: str | None = None

    def _local_process_authorization(self) -> AuthorizationContext:
        """Project local adapter parameters into an explicit trust boundary.

        This is intentionally not an operating-system adversary proof.  It
        makes local CLI/MCP adapter identity auditable while keeping a user's
        tenant stable across agent hosts on the same machine.
        """

        tenant_digest = hashlib.sha256(self.user_id.encode("utf-8")).hexdigest()[:24]
        return AuthorizationContext(
            principal=Principal(
                tenant_id=f"local-process-{tenant_digest}",
                subject_id=self.user_id,
                roles=frozenset({"local-process"}),
                authentication_id="local-process",
            ),
            workspace_id=self.project_path,
            agent_id=self.agent,
            session_id=self.session_id,
            provenance={
                "trust_boundary": "local-process",
                "identity_source": "adapter-parameters",
                "security_note": "not-os-adversary-safe",
            },
        )

    def before_prompt(self, prompt: str) -> RecalledContext:
        """Return prompt-ready memory context for the next model call."""

        query = self._query_from_prompt(prompt)
        if not self.auto_recall:
            return RecalledContext(
                agent=self.agent,
                context="",
                source="disabled",
                query=query,
                total=0,
            )
        cached = self._prefetch_cache.pop(self._cache_key(query))
        if cached is not None:
            return self._assemble_recalled(
                query, self._revalidate_prefetched_candidates(cached), source="prefetch",
            )
        return self._recall(query, source="live")

    def after_response(
        self,
        user_message: str,
        assistant_message: str,
        next_prompt_hint: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Capture a completed turn and prefetch next-turn context."""

        if self.auto_capture:
            self.capture_turn(user_message, assistant_message, metadata=metadata, completed_turn=True)
        if self.prefetch_enabled and next_prompt_hint:
            self.prefetch(next_prompt_hint)

    def capture_turn(
        self,
        user_message: str,
        assistant_message: str,
        metadata: dict[str, Any] | None = None,
        *,
        completed_turn: bool = False,
    ) -> None:
        """Persist a turn as observation input without requiring manual writes."""

        payload: dict[str, Any] = {
            "agent": self.agent,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "project_path": self.project_path,
            "observed_at": datetime.now(UTC).isoformat(),
            "user": user_message.strip(),
            "assistant": assistant_message.strip(),
            "metadata": metadata or {},
        }
        visibility = str(payload["metadata"].get("memplex_visibility") or "workspace").lower()
        self._validate_visibility(visibility)
        event = payload["metadata"].get("hook_event_name")
        # SDK/CLI calls need no hook. Tool observations and explicit memory
        # writes carry a synthetic acknowledgement, not an assistant answer.
        dialogue = event in ("Stop", "agent_end", "sync_turn", "on_pre_compress", "on_session_end") or (
            completed_turn and not event and not payload["metadata"].get("tool_name")
            and bool(payload["user"] and payload["assistant"])
        )
        capture_key = hash_event_payload(
            {
                "user": payload["user"],
                "assistant": payload["assistant"],
                "metadata": payload["metadata"],
                "dialogue": dialogue,
            }
        )
        if capture_key == self._last_capture_key:
            logger.debug("capture_turn: consecutive identical turn dropped")
            return
        if self.service._config.llm.factual_capture or (dialogue and _has_typed_assertion(payload["user"])):
            # Trusted role/time stay outside natural-language evidence. A model
            # cannot promote assistant speculation to a user-authored assertion.
            for role in ("user", "assistant"):
                if payload[role]:
                    self.write_text(
                        payload[role], source_type="observation", visibility=visibility,
                        reference_datetime=datetime.fromisoformat(payload["observed_at"]),
                        author_role=role,
                    )
        else:
            # Completed host turns carry short replies such as IDs or amounts.
            # Keep the question and its reply in the same searchable passage.
            if dialogue:
                body = f"User: {payload['user']}\nAssistant: {payload['assistant']}"
            else:
                body = f"{payload['user']}\n\n{payload['assistant']}"
            self.write_text(body, source_type="observation", visibility=visibility)
        # A failed primary write must remain retryable.
        self._last_capture_key = capture_key
        self._capture_observation(payload)

    def write_text(
        self,
        text: str,
        *,
        source_type: str = "text",
        visibility: str = DEFAULT_MEMORY_VISIBILITY,
        reference_datetime: datetime | None = None,
        author_role: str | None = None,
    ) -> ExtractedData:
        """Write text through the runtime's identity and visibility boundary."""

        selected_visibility = str(visibility or DEFAULT_MEMORY_VISIBILITY).lower()
        self._validate_visibility(selected_visibility)
        result = self.service.write_text(
            text=text,
            source_type=source_type,
            visibility=selected_visibility,
            authorization=self.authorization_context,
            reference_datetime=reference_datetime,
            author_role=author_role,
        )
        self._stamp_captured_memories(
            result.functions + result.facts + result.preferences,
            visibility=selected_visibility,
        )
        return result

    def _capture_observation(self, payload: dict[str, Any]) -> None:
        """Persist one structured Observation node for the captured turn.

        Complements the extraction pipeline (which never emits Observation
        nodes) with a claude-mem-style event record: a compressed context
        plus a structured ``category`` (see ``OBSERVATION_CATEGORIES``).

        Best-effort: any failure (store without ``add_observation``,
        compression error, classification hiccup) is debug-logged and
        never interrupts the ``after_response`` hook contract.
        """
        try:
            metadata = payload.get("metadata") or {}
            visibility = str(metadata.get("memplex_visibility") or "workspace").lower()
            tool_name = str(metadata.get("tool_name") or "")
            category = classify_observation(
                f"{payload['user']}\n{payload['assistant']}", tool_name=tool_name
            )
            context = self._compress_observation_context(
                f"User: {payload['user']}\nAssistant: {payload['assistant']}"
            )
            observation = Observation(
                id=f"obs_{uuid.uuid4().hex[:12]}",
                name=f"{self.agent} turn",
                event="agent_turn",
                context=context,
                observed_at=payload["observed_at"],
                actor=self.agent,
                category=category,
                owner=self.user_id,
                origin_session=self.session_id,
                namespace=self._namespace_metadata(visibility=visibility),
            )
            self.service.add_observation(
                observation,
                visibility=visibility,
                authorization=self.authorization_context,
            )
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.warning("observation capture skipped: %s", exc)

    def _compress_observation_context(self, content: str, max_length: int = 500) -> str:
        """Compress long observation text for storage; never raises.

        Uses the service's LLM enhancer when available, with the same
        event-loop juggling as ``MemplexService._detect_scope`` (thread
        pool inside a running loop, plain ``asyncio.run`` otherwise).
        Without an enhancer -- or when it fails -- falls back to the
        enhancer's rule-based head/tail truncation so capture never
        blocks on the LLM path.
        """
        if len(content) <= max_length:
            return content
        from memplex.llm.enhancer import LLMEnhancer

        llm = getattr(self.service, "_llm", None)
        if llm is None:
            return LLMEnhancer._rule_truncate(content, max_length)
        try:
            coro = llm.compress_observation(content, max_length=max_length)
            try:
                asyncio.get_running_loop()
                # Inside an existing event loop -- use a thread to avoid
                # nested loop issues.
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    return pool.submit(asyncio.run, coro).result(timeout=5.0)
            except RuntimeError:
                # No running loop (CLI / sync hook path)
                return asyncio.run(coro)
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.warning("observation compression failed, using rule truncation: %s", exc)
            return LLMEnhancer._rule_truncate(content, max_length)

    def prefetch(self, prompt: str) -> RecalledContext:
        """Cache candidate references and return immediately assembled context."""

        query = self._query_from_prompt(prompt)
        candidates = self._collect_context_candidates(query)
        recalled = self._assemble_recalled(query, candidates, source="prefetch")
        self._prefetch_cache.put(self._cache_key(query), candidates)
        return recalled

    def _revalidate_prefetched_candidates(
        self, candidates: Sequence[ContextCandidate],
    ) -> tuple[ContextCandidate, ...]:
        """A cached hot origin is not proof its current scoped reference lives."""
        live_hot: set[str] = set()
        working_memory = getattr(self.service, "_working_memory", None)
        if working_memory is not None and any(c.origin == "hot" for c in candidates):
            live_hot.update(working_memory.recall_references(
                storage_namespace=self._storage_namespace(),
                tenant_id=self.authorization_context.principal.tenant_id,
                limit=min(MAX_CONTEXT_CANDIDATES, max(0, int(
                    self.service._config.working_memory.inject_limit,
                ))),
            ))
        # Filter provenance before final assembly dedupes IDs. A legitimate
        # retrieval candidate survives expiry of the same ID's hot reference.
        return tuple(
            c for c in candidates if c.origin in {"retrieval", "source_date"} or c.memory_id in live_hot
        )

    def _recall(self, query: str, source: str) -> RecalledContext:
        return self._assemble_recalled(
            query, self._collect_context_candidates(query), source=source,
        )

    def _collect_context_candidates(self, query: str) -> tuple[ContextCandidate, ...]:
        """Collect live scoped references before ranked retrieval, never text."""
        candidates: list[ContextCandidate] = []
        working_memory = getattr(self.service, "_working_memory", None)
        if working_memory is not None:
            limit = min(
                MAX_CONTEXT_CANDIDATES,
                max(0, int(self.service._config.working_memory.inject_limit)),
            )
            refs = working_memory.recall_references(
                storage_namespace=self._storage_namespace(),
                tenant_id=self.authorization_context.principal.tenant_id,
                limit=limit,
            )
            # Legacy namespace migration stays in its controlled read path,
            # before final committed resolution and the pure callback.
            candidates.extend(
                ContextCandidate(memory_id, "hot")
                for memory_id in refs if self._result_in_namespace(memory_id)
            )
        result = self._search_memory_candidates(
            query, top_k=self.top_k, max_tokens=self.token_budget,
        )
        # Keep duplicate provenance: a retrieval candidate remains usable
        # after its same-ID hot reference expires (prefetch revalidation).
        candidates.extend(retrieval_candidates(result.results))
        return tuple(candidates[:MAX_CONTEXT_CANDIDATES])

    def _assemble_recalled(
        self, query: str, candidates: Sequence[ContextCandidate], *, source: str,
    ) -> RecalledContext:
        """One current-source boundary owns the complete context and counts."""
        budget = min(MAX_MODEL_TOKEN_BUDGET, max(1, int(self.token_budget)))
        assembled = self.service.assemble_context(
            candidates,
            authorization=self.authorization_context,
            runtime_filter=self._context_node_allowed,
            max_tokens=budget,
        ).for_question(query, budget, reference_date=datetime.now().astimezone().date())
        return RecalledContext(
            agent=self.agent, context=assembled.context, source=source, query=query,
            total=len(assembled.memory_ids), tokens_used=assembled.tokens_used,
            est_tokens=assembled.tokens_used, max_tokens=budget, truncated=assembled.truncated,
        )

    def _search_memory_candidates(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_tokens: int | None = None,
        explain: bool = False,
    ) -> QueryResult:
        """Private ranked candidates; their summaries are never authoritative."""

        requested_top_k = int(self.top_k if top_k is None else top_k)
        requested_max_tokens = int(self.token_budget if max_tokens is None else max_tokens)
        selected_top_k = min(MAX_MODEL_SEARCH_RESULTS, max(1, requested_top_k))
        # Collect ranked candidates without budgeting stale summaries. Only
        # final current fragments spend this bounded budget; zero means empty.
        selected_max_tokens = min(MAX_MODEL_TOKEN_BUDGET, max(0, requested_max_tokens))
        query_top_k = min(
            MAX_MODEL_SEARCH_CANDIDATES,
            max(selected_top_k * 5, selected_top_k + 20),
        )
        result = self.service.query(
            text=query,
            top_k=query_top_k,
            max_tokens=0,
            namespace_filter=self._domain_scoped_filters(),
            explain=explain,
            authorization=self.authorization_context,
        )
        visible = [item for item in result.results if self._result_in_namespace(item.func_id)]
        public_top_k_truncated = len(visible) > selected_top_k
        result.results = visible[:selected_top_k]
        result.tokens_used = sum(
            max(item.token_estimate, len(item.summary) // 4 + 1) for item in result.results
        )
        result.truncated = bool(result.truncated or public_top_k_truncated)
        result.max_tokens = selected_max_tokens
        return result

    def search_memories(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_tokens: int | None = None,
        explain: bool = False,
    ) -> QueryResult:
        """Return only current, accepted wrapped fragments to public consumers.

        Retrieval supplies ordering and scores only. Every emitted body and
        source metadata field comes from the same final assembly snapshot.
        """
        result = self._search_memory_candidates(
            query, top_k=top_k, max_tokens=max_tokens, explain=explain,
        )
        assembled = self.service.assemble_context(
            retrieval_candidates(result.results),
            authorization=self.authorization_context,
            runtime_filter=self._context_node_allowed,
            max_tokens=result.max_tokens,
        )
        selected_top_k = min(MAX_MODEL_SEARCH_RESULTS, max(1, int(self.top_k if top_k is None else top_k)))
        return project_context_results(result, assembled, selected_top_k=selected_top_k, query=query)

    @staticmethod
    def _redact_explanation_to_visible_results(
        result: QueryResult, *, selected_top_k: int,
    ) -> None:
        """Compatibility entry for the shared current-result trace projection."""
        redact_context_explanation(result, selected_top_k=selected_top_k)

    def _format_context(self, result: QueryResult) -> str:
        """Compatibility formatter; retrieval summaries are not context bodies."""
        return self._assemble_recalled(
            "", tuple(ContextCandidate(item.func_id, "retrieval") for item in result.results),
            source="live",
        ).context

    @staticmethod
    def _query_from_prompt(prompt: str) -> str:
        return " ".join(str(prompt or "").strip().split())

    def _cache_key(self, query: str) -> ContextCacheKey:
        context = self.authorization_context
        return ContextCacheKey(
            storage_namespace=self._storage_namespace(),
            tenant_id=context.principal.tenant_id,
            subject_id=context.principal.subject_id,
            workspace_id=context.workspace_id,
            agent_id=context.agent_id,
            session_id=context.session_id,
            normalized_query=self._query_from_prompt(query),
        )

    def _storage_namespace(self) -> str:
        return self.service.storage_namespace()

    def _namespace_metadata(self, *, visibility: str = "workspace") -> dict[str, str]:
        return describe_memory_scope(
            agent=self.agent,
            user_id=self.user_id,
            session_id=self.session_id,
            project_path=self.project_path,
            storage_namespace=self._storage_namespace(),
            visibility=visibility,
            workspace_id=self.workspace_id,
        )["write_namespace"]

    @staticmethod
    def _validate_visibility(visibility: str) -> None:
        if visibility not in MEMORY_VISIBILITIES:
            supported = ", ".join(sorted(MEMORY_VISIBILITIES))
            raise ValueError(
                f"Unsupported memory visibility {visibility!r}. Supported: {supported}"
            )

    def _domain_scoped_filters(self) -> list[dict[str, str | None]]:
        """Read filters ANDed with the agent's bound knowledge domains.

        Agent→domain binding (``agent_domains.agent_domains`` config): when
        the current agent has bound domains, every visibility branch is
        exploded into one branch per domain with ``domain`` pinned — a
        domain agent sees only its domain's knowledge. Unbound agents get
        the plain visibility boundaries.
        """
        branches = self._read_namespace_filters()
        try:
            bound = list(
                self.service._config.agent_domains.agent_domains.get(self.agent, [])
            )
        except Exception:  # noqa: BLE001 - broad catch with explicit fallback handling
            bound = []
        bound = [domain for domain in bound if domain]
        if not bound:
            return branches
        scoped: list[dict[str, str | None]] = []
        for branch in branches:
            for domain in bound:
                expanded = dict(branch)
                expanded["domain"] = domain
                scoped.append(expanded)
        return scoped

    def _read_namespace_filters(self) -> list[dict[str, str | None]]:
        """Return OR-ed visibility boundaries for the current runtime."""

        return describe_memory_scope(
            agent=self.agent,
            user_id=self.user_id,
            session_id=self.session_id,
            project_path=self.project_path,
            storage_namespace=self._storage_namespace(),
            workspace_id=self.workspace_id,
        )["read_namespace_filters"]

    def read_namespace_filters(self) -> list[dict[str, str | None]]:
        """Expose a copy of the runtime's effective read boundaries."""

        return [dict(branch) for branch in self._read_namespace_filters()]

    def _stamp_captured_memories(self, nodes: list, *, visibility: str) -> None:
        metadata = self._namespace_metadata(visibility=visibility)
        # Stamp owner/origin_session + namespace attributes through the
        # public service boundary so we never reach into store internals
        # (store.get / store._save). For backends that return live objects,
        # mutating the returned node and then calling annotate_memories
        # persists the full record (including owner/origin_session/namespace)
        # via the backend's native save hook. Typed nodes (Fact/Preference)
        # carry no attributes map, so their namespace lives on MemoryNode.
        ids: list[str] = []
        for node in nodes:
            stored = self.service.get(node.id, authorization=self.authorization_context)
            if stored is None:
                continue
            ids.append(node.id)
        if ids:
            working_memory = getattr(self.service, "_working_memory", None)
            # Only restore references already proven by the service write.
            # Extraction return values alone cannot prove typed persistence
            # or map a merged Function alias to a committed identity.
            proven = set(working_memory.recall_references(
                storage_namespace=self._storage_namespace(),
                tenant_id=self.authorization_context.principal.tenant_id,
                limit=MAX_CONTEXT_CANDIDATES,
            )) if working_memory is not None else set()
            stamped = self.service.annotate_memories(
                ids, attributes=metadata, authorization=self.authorization_context,
            )
            confirmed = [node.id for node in stamped if node.id in proven and node.id in ids]
            self.service._publish_hot_references(confirmed, context=self.authorization_context)

    def _result_in_namespace(self, func_id: str) -> bool:
        node = self.service.get(func_id, authorization=self.authorization_context)
        if node is None:
            return False
        return self._node_in_namespace(node) and self._context_node_allowed(node)

    def get_accessible_memory(self, memory_id: str) -> Function | None:
        """Return a memory only when it is visible to this runtime."""

        node = self.service.get(memory_id, authorization=self.authorization_context)
        if node is None or not self._node_in_namespace(node):
            return None
        return node

    def can_access_node(self, node: Any) -> bool:
        """Check a loaded memory-like node against this runtime's boundary."""

        return self._node_in_namespace(node)

    def _node_in_namespace(self, node: Any) -> bool:
        attrs = getattr(node, "attributes", None)
        namespace = dict(getattr(node, "namespace", {}) or {})
        if attrs is None and not namespace:
            # Legacy typed nodes predate the base namespace projection.
            accepted = (
                getattr(node, "memory_type", None) in {"fact", "preference"}
                and bool(getattr(node, "id", None))
                and getattr(node, "owner", None) == self.user_id
                and getattr(node, "origin_session", None) == self.session_id
            )
            if accepted:
                metadata = self._namespace_metadata(visibility="workspace")
                previous_namespace = dict(getattr(node, "namespace", {}) or {})
                node.namespace = dict(metadata)
                try:
                    migrated = self.service.annotate_memories(
                        [node.id],
                        attributes=metadata,
                        authorization=self.authorization_context,
                    )
                except Exception:
                    node.namespace = previous_namespace
                    logger.exception(
                        "legacy typed memory migration failed closed: id=%s user=%s session=%s",
                        node.id,
                        self.user_id,
                        self.session_id,
                    )
                    return False
                if not migrated:
                    node.namespace = previous_namespace
                    logger.error(
                        "legacy typed memory migration returned no record; denying recall: id=%s",
                        node.id,
                    )
                    return False
                logger.warning(
                    "legacy typed memory accepted without workspace provenance and migrated "
                    "to workspace: id=%s user=%s session=%s workspace=%s",
                    node.id,
                    self.user_id,
                    self.session_id,
                    self.workspace_id,
                )
            return accepted
        return self._node_in_namespace_readonly(node)

    def _context_node_allowed(self, node: Any) -> bool:
        """Pure host namespace/domain constraint; service owns canonical ACL."""
        if not self._node_in_namespace_readonly(node):
            return False
        bound = [
            domain for domain in self.service._config.agent_domains.agent_domains.get(self.agent, [])
            if domain
        ]
        if not bound:
            return True
        namespace = getattr(node, "namespace", {}) or {}
        attributes = getattr(node, "attributes", {}) or {}
        domain = getattr(node, "domain", None) or namespace.get("domain") or attributes.get("domain")
        return domain in bound

    def _node_in_namespace_readonly(self, node: Any) -> bool:
        """Existing host policy without migration, annotation or store writes."""
        attrs = getattr(node, "attributes", None)
        namespace = dict(getattr(node, "namespace", {}) or {})
        if attrs is None and not namespace:
            # The controlled legacy path must persist its namespace first.
            return False
        attrs = {**namespace, **(attrs or {})}
        tenant_id = getattr(node, "tenant_id", None) or attrs.get("memplex_tenant_id")
        subject_id = (
            getattr(node, "owner_subject_id", None)
            or attrs.get("memplex_subject_id")
            or attrs.get("memplex_user_id")
            or getattr(node, "owner", None)
        )
        workspace_id = getattr(node, "workspace_id", None) or attrs.get(
            "memplex_workspace_id"
        )
        visibility = getattr(node, "visibility", None) or attrs.get("memplex_visibility")

        # Principal-bound records use canonical base fields.  In particular,
        # an HTTP sync server may discard adapter-local attributes while
        # preserving this authenticated projection.  Re-check every identity
        # component here because ``can_access_node`` can receive a preloaded
        # node without first going through ``service.get``.
        if tenant_id is not None:
            if tenant_id != self.authorization_context.principal.tenant_id:
                return False
            # S4 fix: team-tier knowledge is workspace-shared by definition —
            # the owner's subject check must not gate a different member's
            # recall of promoted team knowledge.
            knowledge_tier = getattr(node, "knowledge_tier", None) or attrs.get(
                "knowledge_tier"
            )
            if (
                knowledge_tier == "team"
                and visibility == "workspace"
                and workspace_id == self.workspace_id
            ):
                return True
            if subject_id != self.user_id:
                return False
            if visibility == "user":
                return True
            if workspace_id != self.workspace_id:
                return False
            if visibility == "workspace":
                return True
            if visibility == "session":
                provenance = getattr(node, "provenance", {}) or {}
                if not isinstance(provenance, dict):
                    provenance = {}
                source_agent = (
                    provenance.get("agent_id")
                    or attrs.get("memplex_source_agent")
                    or attrs.get("memplex_agent")
                )
                source_session = (
                    getattr(node, "origin_session", None)
                    or provenance.get("session_id")
                    or attrs.get("memplex_source_session_id")
                    or attrs.get("memplex_session_id")
                )
                return source_agent == self.agent and source_session == self.session_id
            return False

        if attrs.get("memplex_user_id") != self.user_id:
            return False
        if visibility is None:
            return (
                attrs.get("memplex_storage_namespace") == self._storage_namespace()
                and attrs.get("memplex_agent") == self.agent
                and attrs.get("memplex_session_id") == self.session_id
                and attrs.get("memplex_project_path") == self.project_path
            )
        if visibility == "user":
            return True
        stored_workspace = attrs.get("memplex_workspace_id") or attrs.get("memplex_project_path")
        if stored_workspace != self.workspace_id:
            return False
        if visibility == "workspace":
            return True
        if visibility == "session":
            source_agent = attrs.get("memplex_source_agent") or attrs.get("memplex_agent")
            source_session = attrs.get("memplex_source_session_id") or attrs.get(
                "memplex_session_id"
            )
            return source_agent == self.agent and source_session == self.session_id
        return False
