"""PostgreSQL memory backend (R1 roadmap item).

Stores Functions as JSONB rows in a single ``memplex_functions`` table,
with a generated ``tsvector`` column for native PostgreSQL full-text
search (replacing the SQLite FTS5 sidecar used by the lite backend).
Edges and observations get their own tables.

Synchronous (psycopg2); the MemoryStore protocol is synchronous, so we
avoid asyncpg's async/sync bridging complexity. Connections are leased from
the service-owned ready pool only while a store operation is in progress.

Backend selection: ``create_store("postgres", path="dbname=memplex ...")``
or via config (``storage.backend = "postgres"``, ``storage.path`` = DSN).

Schema::

    CREATE TABLE IF NOT EXISTS memplex_functions (
        id          TEXT PRIMARY KEY,
        data        JSONB NOT NULL,
        updated_at  TIMESTAMPTZ,
        search_tsv  TSVECTOR GENERATED ALWAYS AS (
            to_tsvector('simple', coalesce(data->>'name','') || ' ' ||
                                 coalesce(data->>'domain','') || ' ' ||
                                 coalesce((data->>'trigger_text'),''))
        ) STORED
    );
    CREATE INDEX IF NOT EXISTS fts_functions_idx
        ON memplex_functions USING GIN (search_tsv);

The tsvector is generated from the JSONB so inserts/updates stay in sync
without triggers. For simplicity, trigger/action text is pre-flattened
into ``data->>'trigger_text'`` at write time by this backend.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timezone
from functools import wraps
from hashlib import sha256
from typing import Any, Optional, cast

from memplex.auth import (
    LOCAL_DEVELOPMENT_SUBJECT_ID,
    AuthorizationContext,
    bind_node_identity,
    local_development_context,
)
from memplex.models import (
    BatchResult,
    ChangelogEvent,
    Fact,
    FieldValue,
    Function,
    GraphData,
    GraphEdge,
    MemoryNode,
    MergeResult,
    Observation,
    Preference,
    SearchFilters,
    SearchResult,
    SourceDocument,
    SourceType,
    validate_belongs_to_edges,
    validate_domain,
    validate_func_id,
)
from memplex.retrieval.bm25 import _SEARCH_STOPWORDS, local_bm25_search
from memplex.retrieval.trust_policy import (
    apply_trust_penalty,
    enforce_trust_quota,
    is_premise_superseded_data,
    paragraph_fusion_mode,
    pg_preference_fusion_enabled,
    pg_typed_dense_enabled,
    safe_trust_tier,
    trust_quota,
    trust_tier2_cap,
)
from memplex.storage._messages import (
    _GRAPH_NODES_MUST_BE_FUNCTIONS,
    _ONLY_FUNCTION_NODES,
    _PG_WRITE_NO_AUTHORIZED_ROW,
)
from memplex.storage.inbound import InboundSyncExecutor
from memplex.storage.pool import ReadyPostgresPool, validate_ready_postgres_pool
from memplex.sync_protocol import (
    SyncApplyResult,
    SyncBatch,
    SyncBatchResult,
    SyncCursorClaims,
    SyncDelivery,
    SyncEntityKey,
    SyncPage,
    SyncReceipt,
    SyncSnapshotPage,
    SyncStatus,
    SyncVersion,
)
from memplex.sync_repository import SyncCapturePolicy

logger = logging.getLogger(__name__)


class PostgresWriteRejected(RuntimeError):
    """Opaque failure when an ACL-qualified write affected no durable row."""


class FunctionWriteBusy(RuntimeError):
    """A tenant-scoped Function/edge write lock timed out; retry safely."""


_FUNCTION_WRITE_LOCK_VERSION = "memplex:function-write-lock:v1"
_FUNCTION_WRITE_LOCK_TIMEOUT = "5s"


def _function_write_lock_key(target: object, tenant_id: str) -> int:
    """Derive a stable signed bigint advisory-lock key without Python hashing.

    Length delimiters make the UTF-8 component framing unambiguous, while the
    version component gives future protocol changes a clean namespace.  The
    ready-pool target was verified during resource publication; it prevents
    same-named tenants in different database/schema deployments from sharing
    an advisory lock accidentally.
    """
    database = getattr(target, "database", None)
    schema = getattr(target, "schema", None)
    if (
        type(database) is not str
        or type(schema) is not str
        or type(tenant_id) is not str
    ):
        raise TypeError("function write lock requires a verified PostgreSQL target")
    components = (
        _FUNCTION_WRITE_LOCK_VERSION,
        database,
        schema,
        tenant_id,
    )
    payload = b"".join(
        len(component.encode("utf-8")).to_bytes(4, "big")
        + component.encode("utf-8")
        for component in components
    )
    return int.from_bytes(sha256(payload).digest()[:8], "big", signed=True)


def _acl_scope_sql(alias: str = "") -> str:
    """Return the fail-closed relational visibility predicate.

    This predicate is deliberately embedded in every data statement in
    addition to RLS.  PostgreSQL owners and test superusers may bypass RLS;
    application SQL must still preserve the same tenant and visibility
    boundary in those environments.
    """
    column = f"{alias}." if alias else ""
    tenant = "current_setting('memplex.tenant_id', true)"
    subject = "current_setting('memplex.subject_id', true)"
    workspace = "current_setting('memplex.workspace_id', true)"
    agent = "current_setting('memplex.agent_id', true)"
    session = "current_setting('memplex.session_id', true)"
    return (
        f"{column}tenant_id <> '__memplex_legacy__' "
        f"AND {column}tenant_id = {tenant} "
        "AND ("
        f"({column}visibility = 'user' AND {column}owner_subject = {subject}) "
        f"OR ({column}visibility = 'workspace' AND {column}workspace = {workspace}) "
        f"OR ({column}visibility = 'session' "
        f"AND {column}workspace = {workspace} "
        f"AND {column}owner_subject = {subject} "
        f"AND NULLIF({agent}, '') IS NOT NULL "
        f"AND NULLIF({session}, '') IS NOT NULL "
        f"AND NULLIF({column}source_agent, '') IS NOT NULL "
        f"AND NULLIF({column}source_session, '') IS NOT NULL "
        f"AND {column}source_agent = {agent} "
        f"AND {column}source_session = {session}))"
    )


# The scope is intentionally a ContextVar rather than a store attribute.  A
# PostgreSQL store is shared by services and workers; putting identity on the
# store would let concurrent requests overwrite each other's tenant context.
_POSTGRES_SCOPE: ContextVar[AuthorizationContext | None] = ContextVar(
    "memplex_postgres_scope", default=None
)


def _paragraph_historical_sql() -> str:
    """SQL predicate true when a visible paragraph is demoted to historical evidence."""
    conditions = (
        ("memplex_functions", "current_function", "current_function.data->'attributes'->>'memplex_role_updates'", ""),
        (
            "memplex_facts",
            "old_fact",
            "old_fact.data->>'invalid_at'",
            " AND coalesce(old_fact.data->'namespace'->>'trajectory_kind', '') <> 'env_state'",
        ),
        ("memplex_preferences", "old_preference", "old_preference.data->>'invalid_at'", ""),
    )
    return " OR ".join(
        f"EXISTS (SELECT 1 FROM {table} {alias} WHERE {_acl_scope_sql(alias)} "
        f"AND {alias}.tenant_id = memplex_paragraphs.tenant_id "
        f"AND jsonb_typeof({alias}.data->'source_paragraphs') = 'array' "
        f"AND {alias}.data->'source_paragraphs' ? memplex_paragraphs.id "
        f"AND coalesce({reason}, '') <> ''{extra})"
        for table, alias, reason, extra in conditions
    )


def _context_paragraph_select() -> str:
    """Project SQL identity and visible lineage in the same snapshot as the raw body."""
    historical = _paragraph_historical_sql()
    return ("SELECT id, data, tenant_id, owner_subject, workspace, visibility, source_agent, source_session, "
            f"({historical}) AS context_historical FROM memplex_paragraphs WHERE "
            + _acl_scope_sql("memplex_paragraphs"))


def _context_paragraph_node(row: tuple | None, expected_id: str | None = None) -> dict[str, Any] | None:
    if row is None or len(row) != 9:
        return None
    row_id, payload, tenant, owner, workspace, visibility, agent, session, historical = row
    if type(historical) is not bool or not isinstance(row_id, str) or not row_id:
        return None
    if expected_id is not None and row_id != expected_id:
        return None
    if any(not isinstance(value, str) for value in (tenant, owner, workspace, visibility, agent, session)):
        return None
    if not tenant.strip() or not visibility.strip():
        return None
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            return None
    if not isinstance(payload, dict):
        return None
    node = dict(payload)
    # Identity and history come exclusively from SQL columns in the scoped statement.
    node.update(
        id=row_id, tenant_id=tenant, owner=owner, owner_subject=owner,
        owner_subject_id=owner, workspace_id=workspace, visibility=visibility,
        origin_session=session, provenance={"agent_id": agent} if agent else {},
        namespace={}, source_type=SourceType.WIKI, context_historical=historical,
    )
    document = node.get("capture_document_id")
    if isinstance(document, str) and re.fullmatch(r"[0-9a-f]{64}", document):
        node["provenance"]["source_document_id"] = document
    return node


def _paragraph_sync_payload(row_id: str, data: Mapping[str, Any]) -> dict[str, Any]:
    """Build the portable wire payload for a paragraph sync event.

    Stamps ``id`` and projects PG-internal ``capture_document_id`` into
    ``provenance.source_document_id`` so both PostgreSQL and Lite peers validate
    the event cleanly under ``_validate_raw_paragraph``.
    """
    payload = {key: value for key, value in data.items() if key != "capture_document_id"}
    payload["id"] = row_id
    document = data.get("capture_document_id")
    if isinstance(document, str) and re.fullmatch(r"[0-9a-f]{64}", document):
        prov = dict(payload.get("provenance") or {}) if isinstance(payload.get("provenance"), dict) else {}
        prov.setdefault("source_document_id", document)
        payload["provenance"] = prov
    return payload


class _AuthorizedPostgresStore:
    """Thread-safe, request-scoped facade returned by :meth:`authorized`.

    The facade never mutates the underlying store.  Each method invocation
    installs its immutable authorization context only for that execution
    context, and removes it even if the database operation raises.
    """

    def __init__(self, store: PostgresMemoryStore, context: AuthorizationContext) -> None:
        self._store = store
        self._context = context

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._store, name)
        if not callable(target):
            return target

        @wraps(target)
        def scoped_call(*args: Any, **kwargs: Any) -> Any:
            token = _POSTGRES_SCOPE.set(self._context)
            try:
                return target(*args, **kwargs)
            finally:
                _POSTGRES_SCOPE.reset(token)

        return scoped_call



# ── Serialization helpers (mirror LiteMemoryStore shape, JSONB-safe) ──


def _func_to_json(func: Function) -> dict:
    """Flatten a Function into a JSONB-safe dict via the model's standard
    serializer, plus a pre-built search text field for the generated
    tsvector column (``trigger_text`` / ``action_text`` are PG-only keys,
    ignored by :meth:`Function.from_dict`)."""
    d = func.to_dict()
    # The frozen generated tsvector indexes these two derived JSON keys.
    # Include qualifiers/results alongside their corresponding roles so all
    # current fields remain searchable without rewriting the schema.
    d["trigger_text"] = " ".join(
        fv.desc for fv in (*func.trigger, *func.condition) if fv.status == "active"
    )
    d["action_text"] = " ".join(
        fv.desc for fv in (*func.action, *func.benefit) if fv.status == "active"
    )
    return d


def _fv_to_json(fv: FieldValue) -> dict:
    """Delegate to the model standard serializer (kept as a thin wrapper:
    tests and this module historically import the private name)."""
    return fv.to_dict()


def _fv_from_json(d: dict) -> FieldValue:
    """Inverse of :func:`_fv_to_json` via the model standard deserializer.

    Note: the historical hand-rolled version defaulted a missing
    ``source_method`` to ``"manual"``; the standard (and the dataclass
    default) is ``"rule_based"``. Rows written by :func:`_fv_to_json`
    always carry the key, so the drift only affected legacy partial rows.
    """
    return FieldValue.from_dict(d)


def _iso(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _func_from_json(d: dict) -> Function:
    """Delegate to the model standard deserializer.

    Note: the historical hand-rolled version defaulted missing
    ``confidence`` to 0.5, ``domain`` to "" and derived
    ``name_normalized`` from ``name``; the standard (and the dataclass
    defaults) are 1.0 / None / "". Rows written by :func:`_func_to_json`
    always carry every key, so the drift only affected legacy partial
    rows.
    """
    return Function.from_dict(d)


def _fact_search_result(fid: str, data: dict[str, Any], score: float) -> SearchResult | None:
    """Project one typed Fact candidate without letting corrupt rows poison a leg."""
    if data.get("memory_type", "fact") != "fact":
        return None
    try:
        fact = Fact.from_dict(data)
    except (TypeError, ValueError):
        return None
    parts = (fact.subject, fact.predicate, fact.object_)
    if not all(isinstance(value, str) for value in (fact.name, *parts)):
        return None
    if not all(value is None or isinstance(value, str) for value in (fact.domain, fact.origin_session)):
        return None
    if not all(value is None or isinstance(value, (str, datetime)) for value in (fact.created_at, fact.updated_at)):
        return None
    if not isinstance(fact.source_type, SourceType):
        return None
    body = " ".join(part for part in parts if part).strip()
    return SearchResult(
        func_id=fid,
        name=fact.name,
        domain=fact.domain or "",
        relevance_score=score,
        summary=body or fact.name,
        source_type=fact.source_type,
        trust_tier=fact.trust_tier,
        created_at=fact.created_at,
        updated_at=fact.updated_at,
        origin=fact.origin_session or "",
    )


_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")


def _preference_search_result(
    pid: str, data: dict[str, Any], score: float
) -> SearchResult | None:
    """Decode one ``memplex_preferences`` row into a SearchResult."""
    if not isinstance(data, dict):
        return None
    try:
        pref = Preference.from_dict(data)
    except (TypeError, ValueError):
        return None
    body = _preference_search_text(pref)
    return SearchResult(
        func_id=pid,
        name=pref.name or body[:50],
        domain=pref.domain or "",
        relevance_score=score,
        summary=body or pref.name,
        source_type=pref.source_type,
        trust_tier=safe_trust_tier(data),
        created_at=pref.created_at,
        updated_at=pref.updated_at,
        origin=pref.origin_session or "",
    )


def _cjk_row_body(row_kind: str, data: Mapping[str, Any]) -> str:
    """Extract clean searchable content fields for CJK BM25 scoring (excluding JSON metadata)."""
    if row_kind == "fact":
        return " ".join(
            str(data.get(k) or "") for k in ("name", "subject", "predicate", "object", "object_")
        )
    if row_kind == "preference":
        return " ".join(str(data.get(k) or "") for k in ("name", "aspect", "preference"))
    parts = [str(data.get("name") or ""), str(data.get("domain") or "")]
    for field_name in ("trigger", "action", "benefit"):
        items = data.get(field_name)
        if isinstance(items, list):
            for entry in items:
                if isinstance(entry, dict) and entry.get("desc"):
                    parts.append(str(entry["desc"]))
                elif isinstance(entry, str) and entry:
                    parts.append(entry)
    return " ".join(part for part in parts if part)


def _merge_reobserved_paragraph_payload(
    existing: Mapping[str, Any], fresh: dict[str, Any]
) -> dict[str, Any]:
    """Mirror ``persist_paragraphs`` ON CONFLICT merge so outbox matches DB state."""
    merged = dict(fresh)
    if "capture_document_id" in existing:
        merged["capture_document_id"] = existing["capture_document_id"]
    if existing.get("created_at"):
        merged["created_at"] = existing["created_at"]
    if existing.get("consolidated_into"):
        merged["consolidated_into"] = existing["consolidated_into"]
    raw_count = existing.get("observation_count")
    try:
        prev_count = int(raw_count) if raw_count is not None else 1
    except (TypeError, ValueError):
        prev_count = 1
    merged["observation_count"] = prev_count + 1
    return merged


def _cjk_like_patterns(text: str, *, max_patterns: int = 8) -> list[str]:
    """Extract escaped SQL ILIKE patterns from CJK bigrams/unigrams in *text*."""
    patterns: list[str] = []
    seen: set[str] = set()
    for match in _CJK_RUN_RE.finditer(text):
        run = match.group(0)
        grams = (
            [run[i : i + 2] for i in range(len(run) - 1)]
            if len(run) >= 2
            else [run]
        )
        for gram in grams:
            if gram in seen:
                continue
            seen.add(gram)
            escaped = gram.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            patterns.append(f"%{escaped}%")
            if len(patterns) >= max_patterns:
                return patterns
    return patterns


def _relaxed_tsquery_expr(text: str) -> str | None:
    """Build a stopword-stripped OR ``to_tsquery('simple', ...)`` expression.

    Fires when strict ``plainto_tsquery`` returns zero hits: relaxes both
    natural-language questions (stopwords removed) and multi-keyword queries
    (``>= 2`` content tokens) to OR semantics. Returns ``None`` only for empty
    or single-token keyword queries (already searched verbatim by
    ``plainto_tsquery``).
    """
    cleaned = re.sub(r"(?<=\w)['’]s\b", "", text, flags=re.IGNORECASE)
    raw_words = [w.lower() for w in re.findall(r"[^\W_]+", cleaned)]
    if len(raw_words) < 2:
        return None
    unique_raw = list(dict.fromkeys(raw_words))
    content = [w for w in unique_raw if w not in _SEARCH_STOPWORDS][:64]
    if not content:
        return None
    if len(content) == 1 and len(content) == len(unique_raw):
        return None
    return " | ".join(content)


def _lexical_union_sql(tsquery_fn: str, *, include_preferences: bool = False) -> str:
    """Build the bounded, ACL-scoped Function + Fact (+ Preference) lexical UNION SQL.

    Uses stored generated ``search_tsv`` columns backed by GIN indexes across
    all three tables (Functions from 0001; Facts and Preferences from 0009).
    """
    pref_branch = ""
    if include_preferences:
        pref_branch = f"""
                UNION ALL
                (
                    SELECT pref.id, pref.data,
                           ts_rank(pref.search_tsv, query.terms) AS score,
                           'preference' AS row_kind
                    FROM memplex_preferences pref CROSS JOIN query
                    WHERE {_acl_scope_sql('pref')}
                      AND pref.search_tsv @@ query.terms
                      AND NOT EXISTS (
                          SELECT 1 FROM memplex_functions shadow
                          WHERE shadow.id = pref.id AND {_acl_scope_sql('shadow')}
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM memplex_facts shadow_fact
                          WHERE shadow_fact.id = pref.id AND {_acl_scope_sql('shadow_fact')}
                      )
                    ORDER BY score DESC, pref.id
                    LIMIT %s
                )"""
    return f"""
            WITH query AS (SELECT {tsquery_fn}('simple', %s) AS terms)
            SELECT id, data, score, row_kind FROM (
                (
                    SELECT f.id, f.data, ts_rank(f.search_tsv, query.terms) AS score,
                           'function' AS row_kind
                    FROM memplex_functions f CROSS JOIN query
                    WHERE {_acl_scope_sql('f')}
                      AND f.search_tsv @@ query.terms
                    ORDER BY score DESC, f.id
                    LIMIT %s
                )
                UNION ALL
                (
                    SELECT fact.id, fact.data,
                           ts_rank(fact.search_tsv, query.terms) AS score,
                           'fact' AS row_kind
                    FROM memplex_facts fact CROSS JOIN query
                    WHERE {_acl_scope_sql('fact')}
                      AND fact.search_tsv @@ query.terms
                      AND NOT EXISTS (
                          SELECT 1 FROM memplex_functions shadow
                          WHERE shadow.id = fact.id AND {_acl_scope_sql('shadow')}
                      )
                    ORDER BY score DESC, fact.id
                    LIMIT %s
                ){pref_branch}
            ) lexical_matches
            ORDER BY score DESC, id
            LIMIT %s
            """


def _format_pgvector_literal(vec: Any, expected_dim: int) -> str | None:
    """Safely format a list/sequence/ndarray vector into a pgvector literal string."""
    if vec is None or expected_dim <= 0 or not hasattr(vec, "__len__"):
        return None
    if len(vec) != expected_dim:
        return None
    try:
        vals = [float(x) for x in vec]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in vals):
        return None
    return str(vals)


def _quote_pg_ident(ident: str) -> str:
    """Safely double-quote a PostgreSQL schema or type identifier."""
    return '"' + ident.replace('"', '""') + '"'


def _vector_union_sql(
    *,
    include_preferences: bool = False,
    vector_schema: str | None = None,
    halfvec_schema: str | None = None,
    halfvec_dim: int | None = None,
    fill_filtered: bool = False,
) -> str:
    """Build the bounded, ACL-scoped native pgvector cosine UNION SQL (Migrations 0008/0009)."""
    use_halfvec = (
        bool(halfvec_schema)
        and isinstance(halfvec_dim, int)
        and 2000 < halfvec_dim <= 4000
    )
    if use_halfvec and halfvec_schema is not None and halfvec_dim is not None:
        quoted = _quote_pg_ident(halfvec_schema)
        hv_type = f"{quoted}.halfvec({halfvec_dim})"

        def _dist(alias: str) -> str:
            return f"({alias}.embedding::{hv_type}) OPERATOR({quoted}.<=>) %s::{hv_type}"
    elif vector_schema:
        quoted = _quote_pg_ident(vector_schema)

        def _dist(alias: str) -> str:
            return f"{alias}.embedding OPERATOR({quoted}.<=>) %s::{quoted}.vector"
    else:

        def _dist(alias: str) -> str:
            return f"{alias}.embedding <=> %s::vector"

    def branch(table: str, alias: str, kind: str, exclusions: str = "") -> str:
        dist = _dist(alias)
        scoped = f"""
            SELECT {alias}.id, {alias}.data, 1 - ({dist}) AS score, '{kind}' AS row_kind
            FROM {table} {alias}
            WHERE {_acl_scope_sql(alias)}
              AND {alias}.embedding IS NOT NULL
              {exclusions}
        """
        nearest = f"{scoped} ORDER BY {dist} LIMIT %s"
        if not fill_filtered:
            return f"({nearest})"
        # HNSW filters *after* scanning a finite global candidate list.
        # If the visible branch underfills, re-rank only ACL-visible rows
        # exactly. Ordering by score (with id for ties) avoids a second ANN
        # scan. A one-time filter skips this path when the index filled k.
        # Each branch has its own test so a busy table cannot hide another.
        return f"""(
            WITH nearest AS MATERIALIZED ({nearest}),
                 capacity AS (SELECT count(*) >= %s AS filled FROM nearest)
            SELECT * FROM nearest WHERE (SELECT filled FROM capacity)
            UNION ALL
            SELECT * FROM ({scoped} ORDER BY score DESC, {alias}.id LIMIT %s) AS exact_visible
            WHERE NOT (SELECT filled FROM capacity)
        )"""

    def unshadowed(alias: str) -> str:
        return f"""AND NOT EXISTS (
            SELECT 1 FROM memplex_functions shadow
            WHERE shadow.id = {alias}.id AND {_acl_scope_sql('shadow')}
        )"""

    branches = [
        branch("memplex_functions", "f", "function"),
        branch("memplex_facts", "fact", "fact", unshadowed("fact")),
    ]
    if include_preferences:
        exclusions = unshadowed("pref") + f""" AND NOT EXISTS (
            SELECT 1 FROM memplex_facts shadow_fact
            WHERE shadow_fact.id = pref.id AND {_acl_scope_sql('shadow_fact')}
        )"""
        branches.append(branch("memplex_preferences", "pref", "preference", exclusions))
    return f"""
        SELECT id, data, score, row_kind FROM (
            {" UNION ALL ".join(branches)}
        ) vector_matches
        ORDER BY score DESC, id
        LIMIT %s
    """


def _preference_search_text(pref: Preference) -> str:
    """Flatten a Preference into concise searchable text (mirrors Lite parity)."""
    body = pref.preference or ""
    parts: list[str] = []
    if pref.name and not body.startswith(pref.name):
        parts.append(pref.name)
    if pref.domain:
        parts.append(pref.domain)
    if pref.aspect and pref.aspect != pref.name and not body.startswith(pref.aspect):
        parts.append(pref.aspect)
    if body:
        parts.append(body)
    return " ".join(parts)


def _fact_search_text(fact: Fact) -> str:
    """Flatten a Fact into concise searchable text (mirrors Lite parity)."""
    triple = " ".join(p for p in (fact.subject, fact.predicate, fact.object_) if p)
    parts: list[str] = []
    if fact.name and not triple.startswith(fact.name):
        parts.append(fact.name)
    if fact.domain:
        parts.append(fact.domain)
    if triple:
        parts.append(triple)
    return " ".join(parts)


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


_TYPED_VEC_CACHE_MAX = 2048


def _obs_to_json(obs: Observation) -> dict:
    """Flatten an Observation into a JSONB-safe dict via the model's standard
    serializer (mirrors the lite backend). ``to_dict()`` covers every base
    field -- previously a hand-rolled subset silently dropped ``owner`` (and
    other MemoryNode fields), which broke ``list_observations(owner=...)``
    because the JSONB predicate never matched."""
    return obs.to_dict()


def _merge_field_values(
    existing: list[FieldValue],
    incoming: list[FieldValue],
) -> list[FieldValue]:
    """Merge incoming FieldValues into existing (dedup by desc), mirroring
    the lite backend's merge semantics (including the model-level cap)."""
    seen = {fv.desc for fv in existing}
    merged = list(existing)
    for fv in incoming:
        if fv.desc not in seen:
            merged.append(fv)
            seen.add(fv.desc)
    return merged[: Function.MAX_VALUES_PER_FIELD]


class PostgresMemoryStore:
    """PostgreSQL-backed MemoryStore (JSONB + tsvector + optional pgvector).

    Construction requires a resource-issued ready pool; individual operations
    lease connections from it. Requires the optional ``postgres`` dependency
    (psycopg2).

    Optional semantic search is enabled only when the ready service-owned
    capability gate passes a positive explicit ``vector_dim``.  This store
    never creates extensions or alters tables.  An optional ``embedder``
    (any object with ``.embed(text) -> list[float]``) supplies vectors
    written on ``add``; without it, pgvector columns stay NULL and search
    degrades to tsvector-only.
    """

    def __init__(
        self,
        dsn: str,
        embedder: Any = None,
        inbound_executor: InboundSyncExecutor | None = None,
        *,
        require_authorization: bool = False,
        sync_capture_policy: SyncCapturePolicy = SyncCapturePolicy("off"),  # noqa: B008 - protocol/FastAPI default idiom
        sync_max_attempts: int = 8,
        sync_snapshot_ttl_seconds: int = 900,
        sync_max_snapshot_items: int = 1000000,
        sync_max_active_snapshots_per_tenant: int = 2,
        sync_max_active_snapshots_per_remote: int = 1,
        sync_snapshot_create_timeout_seconds: int = 30,
        sync_consumer_ttl_seconds: int = 86400,
        sync_retention_min_seconds: int = 86400,
        ready_pool: ReadyPostgresPool | None = None,
        **legacy: Any,
    ) -> None:
        if inbound_executor is not None and type(inbound_executor) is not InboundSyncExecutor:
            raise TypeError(
                "PostgresMemoryStore inbound_executor must be an InboundSyncExecutor"
            )
        if type(sync_capture_policy) is not SyncCapturePolicy:
            raise TypeError(
                "PostgresMemoryStore sync_capture_policy must be an exact SyncCapturePolicy"
            )
        if legacy:
            raise TypeError(
                "PostgresMemoryStore requires a resource-issued ReadyPostgresPool"
            )
        ready_pool = validate_ready_postgres_pool(ready_pool)
        self._dsn = dsn
        self._inbound_executor = inbound_executor
        self._ready_pool = ready_pool
        self._pool_manager = ready_pool.manager
        self._vector_dim = ready_pool.effective_dim
        self._embedder = embedder  # optional: object with .embed(text) -> list[float]
        self._vector_schema_cache: str | None = None
        self._halfvec_schema_cache: str | None = None
        self._typed_vec_lock = threading.Lock()
        self._typed_vec_cache: dict[tuple[str, str], list[float]] = {}
        self._require_authorization = require_authorization
        self._sync_capture_policy = sync_capture_policy
        self._sync_repository = None
        if sync_capture_policy.mode == "required":
            from memplex.storage.postgres_sync import PostgresSyncRepository

            self._sync_repository = PostgresSyncRepository(
                self,
                max_attempts=sync_max_attempts,
                snapshot_ttl_seconds=sync_snapshot_ttl_seconds,
                max_snapshot_items=sync_max_snapshot_items,
                max_active_snapshots_per_tenant=sync_max_active_snapshots_per_tenant,
                max_active_snapshots_per_remote=sync_max_active_snapshots_per_remote,
                snapshot_create_timeout_seconds=sync_snapshot_create_timeout_seconds,
                consumer_ttl_seconds=sync_consumer_ttl_seconds,
                retention_min_seconds=sync_retention_min_seconds,
            )

    def authorized(self, context: AuthorizationContext) -> _AuthorizedPostgresStore:
        """Return a request-scoped facade bound to trusted identity.

        The returned object may be retained or used concurrently: scope is
        installed in a :class:`contextvars.ContextVar` for each call, not on
        the shared store or its connection.
        """
        if not isinstance(context, AuthorizationContext):
            raise TypeError("context must be an AuthorizationContext")
        return _AuthorizedPostgresStore(self, context)

    def _require_sync_repository(self) -> Any:
        repository = self._sync_repository
        if repository is None:
            raise RuntimeError("PostgreSQL sync repository is not enabled")
        return repository

    def sync_page(
        self,
        remote_id: str,
        consumer_id: str,
        cursor: SyncCursorClaims | None,
        limit: int,
    ) -> SyncPage:
        return self._require_sync_repository().sync_page(
            remote_id, consumer_id, cursor, limit
        )

    def sync_create_snapshot(
        self,
        remote_id: str,
        consumer_id: str,
        request_id: str,
        limit: int,
    ) -> SyncSnapshotPage:
        return self._require_sync_repository().sync_create_snapshot(
            remote_id, consumer_id, request_id, limit
        )

    def sync_snapshot_page(
        self,
        remote_id: str,
        consumer_id: str,
        cursor: SyncCursorClaims,
        limit: int,
    ) -> SyncSnapshotPage:
        return self._require_sync_repository().sync_snapshot_page(
            remote_id, consumer_id, cursor, limit
        )

    def sync_apply_batch(self, batch: SyncBatch) -> SyncBatchResult:
        return self._require_sync_repository().sync_apply_batch(batch)

    def sync_apply_page(self, remote_id: str, page: SyncPage) -> SyncApplyResult:
        return self._require_sync_repository().sync_apply_page(remote_id, page)

    def sync_register_target(
        self, target_id: str, *, bootstrap: str = "future"
    ) -> None:
        self._require_sync_repository().sync_register_target(
            target_id, bootstrap=bootstrap
        )

    def sync_claim(
        self,
        target_id: str,
        *,
        limit: int,
        lease_seconds: int,
    ) -> list[SyncDelivery]:
        return self._require_sync_repository().sync_claim(
            target_id, limit=limit, lease_seconds=lease_seconds
        )

    def sync_ack(self, delivery: SyncDelivery, receipt: SyncReceipt) -> None:
        self._require_sync_repository().sync_ack(delivery, receipt)

    def sync_ack_batch(self, deliveries: Any, receipts: Any) -> None:
        self._require_sync_repository().sync_ack_batch(deliveries, receipts)

    def sync_fail(
        self,
        delivery: SyncDelivery,
        error_code: str,
        now: datetime,
    ) -> None:
        self._require_sync_repository().sync_fail(delivery, error_code, now)

    def sync_dead_letter(
        self,
        delivery: SyncDelivery,
        error_code: str,
        now: datetime,
    ) -> None:
        self._require_sync_repository().sync_dead_letter(
            delivery, error_code, now
        )

    def sync_replay_dead_letter(self, target_id: str, event_id: str) -> bool:
        return self._require_sync_repository().sync_replay_dead_letter(
            target_id, event_id
        )

    def sync_list_dead_letters(self, *, limit: int) -> Any:
        return self._require_sync_repository().sync_list_dead_letters(
            limit=limit
        )

    def sync_set_target_enabled(self, target_id: str, enabled: bool) -> None:
        self._require_sync_repository().sync_set_target_enabled(target_id, enabled)

    def sync_compact(self, now: datetime, *, limit: int) -> int:
        return self._require_sync_repository().sync_compact(now, limit=limit)

    def sync_status(self) -> SyncStatus:
        return self._require_sync_repository().sync_status()

    def sync_dispatch_status(self) -> SyncStatus:
        return self._require_sync_repository().sync_dispatch_status()

    def _authorization_context(self) -> AuthorizationContext:
        context = _POSTGRES_SCOPE.get()
        if context is not None:
            return context
        if self._require_authorization:
            raise PermissionError(
                "PostgreSQL memory access requires an authorization context; "
                "use store.authorized(context).<operation>(...)"
            )
        # Keep the historic unscoped API usable only as an explicitly named
        # local development principal.  Production construction sets
        # require_authorization=True and never reaches this fallback.
        return local_development_context()

    @staticmethod
    def _context_values(context: AuthorizationContext) -> tuple[str, str, str, str, str]:
        return (
            context.principal.tenant_id,
            context.principal.subject_id,
            context.workspace_id,
            context.agent_id,
            context.session_id,
        )

    def _bind_transaction_scope(self, cur: Any, context: AuthorizationContext) -> None:
        """Bind all RLS settings transaction-locally before application SQL."""
        cur.execute(
            "SELECT "
            "set_config('memplex.tenant_id', %s, true), "
            "set_config('memplex.subject_id', %s, true), "
            "set_config('memplex.workspace_id', %s, true), "
            "set_config('memplex.agent_id', %s, true), "
            "set_config('memplex.session_id', %s, true)",
            self._context_values(context),
        )

    def _bind_local_sync_context(
        self,
        cur: Any,
        node_type: str,
        node_id: str,
        payload: dict,
    ) -> tuple[str, str, str]:
        """Bind the 7 required durable-sync GUC values for local capture.

        Return values are deterministic for this invocation and mirror the
        values that ``memplex_sync_capture_*`` will persist for each DML row.
        """
        if self._sync_capture_policy.mode != "required":
            return ("", "", "")
        if node_type not in {
            "function",
            "edge",
            "observation",
            "fact",
            "preference",
            "paragraph",
        }:
            raise ValueError("unsupported sync node type")
        if node_type == "edge":
            entity_key = str(SyncEntityKey.parse(node_id))
        else:
            entity_key = str(SyncEntityKey.node(node_id))
        event_id = str(uuid.uuid4())
        version_key = str(
            SyncVersion.create(
                datetime.now(UTC),
                self._sync_capture_policy.local_node_id,
                event_id,
            )
        )
        cur.execute(
            "SELECT "
                "set_config('memplex.sync_capture', %s, true), "
                "set_config('memplex.sync_apply_mode', %s, true), "
                "set_config('memplex.sync_origin_node_id', %s, true), "
                "set_config('memplex.sync_event_id', %s, true), "
                "set_config('memplex.sync_version_key', %s, true), "
                "set_config('memplex.sync_entity_key', %s, true), "
                "set_config('memplex.sync_payload', %s, true)",
            (
                "required",
                "local",
                self._sync_capture_policy.local_node_id,
                event_id,
                version_key,
                entity_key,
                json.dumps(payload, sort_keys=True, separators=(",", ":"))
                if payload
                else "",
            ),
        )
        return (event_id, version_key, entity_key)

    @staticmethod
    def _quoted_sql_literal(value: str) -> str:
        """Quote validated context identifiers for the legacy one-call path."""
        return "'" + value.replace("'", "''") + "'"

    def _inline_transaction_scope(self, sql: str, context: AuthorizationContext) -> str:
        """Prefix legacy development SQL without changing its bind positions.

        Historic mock contracts assert positional query parameters.  For
        unscoped local-development calls we therefore put transaction-local
        settings in the same database execute call as literal-safe values.
        Authenticated production calls use :meth:`_bind_transaction_scope`,
        whose separate first command is easier to audit and test.
        """
        tenant, subject, workspace, agent, session = self._context_values(context)
        return (
            "SELECT "
            f"set_config('memplex.tenant_id', {self._quoted_sql_literal(tenant)}, true), "
            f"set_config('memplex.subject_id', {self._quoted_sql_literal(subject)}, true), "
            f"set_config('memplex.workspace_id', {self._quoted_sql_literal(workspace)}, true), "
            f"set_config('memplex.agent_id', {self._quoted_sql_literal(agent)}, true), "
            f"set_config('memplex.session_id', {self._quoted_sql_literal(session)}, true); "
            + sql
        )

    def _write_identity(self, node: Any) -> AuthorizationContext:
        """Return the active scope and project it only for authenticated calls.

        Legacy unscoped development calls retain their historical payload
        semantics, while the relational columns still receive the auditable
        local-development identity.  Authenticated store writes canonicalize
        every identity and authentication field to the trusted context. Capture
        audit metadata survives this second bind without conferring authority. Ingress
        boundaries reject forged payload claims before reaching the store;
        canonicalization here also permits a workspace member to persist an
        update loaded from another member without preserving the prior owner.
        """
        context = self._authorization_context()
        if _POSTGRES_SCOPE.get() is not None:
            visibility = str(getattr(node, "visibility", None) or "workspace").strip().lower()
            # Validate session prerequisites before the first lookup or write;
            # relying on RLS alone is insufficient for bypass-RLS owners.
            self._row_identity_values(context, node, visibility=visibility)
            from memplex.factual_lineage import capture_audit_provenance

            capture_audit = capture_audit_provenance(node)
            bind_node_identity(
                node,
                context,
                visibility=visibility,
                reject_conflicts=False,
            )
            node.provenance.update(capture_audit)
        return context

    @staticmethod
    def _row_identity_values(
        context: AuthorizationContext,
        node: Any | None = None,
        *,
        visibility: str | None = None,
    ) -> tuple[str, str, str, str, str, str]:
        visibility = str(
            visibility or getattr(node, "visibility", None) or "workspace"
        ).strip().lower()
        if visibility not in {"user", "workspace", "session"}:
            raise ValueError(
                "PostgreSQL visibility must be one of: user, workspace, session"
            )
        if visibility == "session" and (not context.agent_id or not context.session_id):
            raise PermissionError(
                "session visibility requires non-empty agent_id and session_id"
            )
        return (
            context.principal.tenant_id,
            context.principal.subject_id,
            context.workspace_id,
            str(visibility),
            context.agent_id,
            context.session_id,
        )

    def set_embedder(self, embedder: Any) -> None:
        """Inject (or replace) the pgvector embedder after construction.

        ``create_store`` stays embedder-free because the embedding service
        does not exist yet when the store is built; the service layer
        injects its shared EmbeddingService through this setter so the
        hybrid (tsv + vector RRF) search leg lights up when the ready
        service-owned capability gate supplied ``vector_dim``. Harmless
        when ``vector_dim`` is 0 -- the embedder simply goes unused.
        """
        self._embedder = embedder
        with self._typed_vec_lock:
            self._typed_vec_cache.clear()

    @staticmethod
    def _is_lock_unavailable(exc: BaseException) -> bool:
        return getattr(exc, "pgcode", None) == "55P03"

    def _acquire_function_write_lock(self, cur: Any, context: AuthorizationContext) -> None:
        """Serialize Function/edge writers for one tenant in this transaction.

        Scope settings have already been installed by the pool transaction
        before this method runs.  The advisory lock is therefore the first
        business statement, before any Function/edge lookup, DML or row lock.
        ``SET LOCAL`` keeps the bounded wait confined to this transaction.
        """
        key = _function_write_lock_key(
            self._ready_pool.target, context.principal.tenant_id
        )
        cur.execute(f"SET LOCAL lock_timeout = '{_FUNCTION_WRITE_LOCK_TIMEOUT}'")
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (key,))

    @contextmanager
    def _function_write_transaction(
        self,
        context: AuthorizationContext,
        operation: str,
    ) -> Any:
        """One locked transaction for a public Function/edge write operation."""
        try:
            with self._pool_manager.transaction(
                self._bind_transaction_scope, context
            ) as (_, cur):
                self._acquire_function_write_lock(cur, context)
                yield cur
        except BaseException as exc:
            if self._is_lock_unavailable(exc):
                # Do not mention tenant, DSN, or a competing row: this is a
                # safe retry signal rather than an authorization disclosure.
                raise FunctionWriteBusy(
                    f"Function write is temporarily busy during {operation}; retry"
                ) from exc
            raise


    def _execute(self, sql: str, params: tuple = (), *, commit: bool = True) -> Any:
        context = self._authorization_context()
        if commit:
            with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
                cur.execute(sql, params)
            return None
        cur = self._pool_manager.read_cursor(self._bind_transaction_scope, context)
        try:
            cur.execute(sql, params)
        except BaseException:
            try:
                cur.close()
            except BaseException as exc:  # noqa: BLE001 - shutdown/cleanup semantics; primary error stays authoritative
                # Application SQL is the primary failure.  The pool manager
                # records cleanup faults and rejects future leases.
                logger.debug("suppressed BaseException: %s", exc)
            raise
        return cur

    # ── Write operations ────────────────────────────────────────────

    def _embed_text(self, func: Function) -> str | None:
        """Return a pgvector-literal string for *func* or None when disabled.

        pgvector accepts the text form ``[1.0, 2.0, ...]``; we pass it as
        a string parameter to avoid adapter complexity.
        """
        if self._vector_dim <= 0 or self._embedder is None:
            return None
        try:
            text = f"{func.name} {func.domain or ''} " + " ".join(
                fv.desc
                for role in (func.trigger, func.condition, func.action, func.benefit)
                for fv in role if fv.status == "active"
            )
            vec = self._embedder.embed(text)
            return _format_pgvector_literal(vec, self._vector_dim)
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("pgvector embed failed for %s, storing NULL: %s", func.id, exc)
        return None

    def _upsert_function(
        self,
        cur: Any,
        func: Function,
        relational_identity: tuple[str, str, str, str, str, str] | None = None,
        *,
        clear_failed_embedding: bool = False,
    ) -> None:
        """Upsert *func* using the caller-owned transaction cursor.

        Public write methods deliberately own the transaction boundary.  This
        helper must therefore never obtain a lease or commit independently:
        a function row and its audit row are one durable decision.
        """
        if not isinstance(func, Function):
            raise ValueError(_ONLY_FUNCTION_NODES.format(backend="PostgreSQL"))  # noqa: TRY004 - exact-type check is deliberate (blocks bool/int equivalence and subclass bypass)
        validate_func_id(func.id)
        validate_domain(func.domain)
        data = _func_to_json(func)
        self._bind_local_sync_context(cur, "function", func.id, data)
        embedding = self._embed_text(func)
        identity = relational_identity or self._row_identity_values(
            self._authorization_context(), func
        )
        conflict_scope = _acl_scope_sql("memplex_functions")
        if embedding is not None:
            cur.execute(
                f"""
                INSERT INTO memplex_functions
                    (id, data, updated_at, embedding, tenant_id, owner_subject,
                     workspace, visibility, source_agent, source_session)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, id) DO UPDATE SET
                    data = EXCLUDED.data,
                    updated_at = EXCLUDED.updated_at,
                    embedding = EXCLUDED.embedding,
                    owner_subject = EXCLUDED.owner_subject,
                    workspace = EXCLUDED.workspace,
                    visibility = EXCLUDED.visibility,
                    source_agent = EXCLUDED.source_agent,
                    source_session = EXCLUDED.source_session
                WHERE {conflict_scope}
                RETURNING id
                """,
                (
                    func.id,
                    json.dumps(data),
                    _iso(func.updated_at) or datetime.now(UTC),
                    embedding,
                    *identity,
                ),
            )
            self._require_returning(cur, (func.id,))
        else:
            # An explicit edit must never keep the previous text's vector
            # when regeneration fails. A disabled writer can still share a
            # vector-enabled schema with another process, so consult the
            # actual column rather than equating disabled policy with no
            # column. Ordinary metadata/merge writes retain their behavior.
            has_embedding_column = self._vector_dim > 0
            if clear_failed_embedding and not has_embedding_column:
                cur.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_attribute "
                    "WHERE attrelid = 'memplex_functions'::regclass "
                    "AND attname = 'embedding' AND attnum > 0 AND NOT attisdropped)"
                )
                column_row = cur.fetchone()
                has_embedding_column = bool(column_row and column_row[0] is True)
            clear_embedding_sql = (
                "embedding = NULL," if clear_failed_embedding and has_embedding_column else ""
            )
            cur.execute(
                f"""
                INSERT INTO memplex_functions
                    (id, data, updated_at, tenant_id, owner_subject, workspace,
                     visibility, source_agent, source_session)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, id) DO UPDATE SET
                    data = EXCLUDED.data,
                    updated_at = EXCLUDED.updated_at,
                    {clear_embedding_sql}
                    owner_subject = EXCLUDED.owner_subject,
                    workspace = EXCLUDED.workspace,
                    visibility = EXCLUDED.visibility,
                    source_agent = EXCLUDED.source_agent,
                    source_session = EXCLUDED.source_session
                WHERE {conflict_scope}
                RETURNING id
                """,
                (
                    func.id,
                    json.dumps(data),
                    _iso(func.updated_at) or datetime.now(UTC),
                    *identity,
                ),
            )
            self._require_returning(cur, (func.id,))

    @staticmethod
    def _require_returning(cur: Any, expected: tuple[object, ...]) -> None:
        """Require an ACL-qualified DML statement to name its durable row.

        PostgreSQL treats ``ON CONFLICT ... DO UPDATE WHERE <ACL>`` that
        fails the ``WHERE`` as a successful command affecting zero rows.  A
        caller must not translate that silence into a changelog, graph count,
        or batch success because it may disclose/act on a foreign record.
        """
        row = cur.fetchone()
        if row is None or tuple(row) != expected:
            raise PostgresWriteRejected(
                _PG_WRITE_NO_AUTHORIZED_ROW
            )

    def _record_changelog(
        self,
        cur: Any,
        func_id: str,
        event_type: str,
        description: str,
        source: SourceDocument | None,
        *,
        node: Any | None = None,
        visibility: str | None = None,
    ) -> None:
        """Append a changelog entry so get_timeline() reflects writes
        (previously the table was read but never written)."""
        src = ""
        if source is not None:
            src = getattr(source, "source_path", None) or getattr(source, "url", "") or ""
        # Changelog rows carry the source memory's visibility.  When a caller
        # has already deleted the node, default to user scope rather than
        # widening an audit event to the workspace.
        identity = self._row_identity_values(
            self._authorization_context(),
            node,
            visibility=visibility or (None if node is not None else "user"),
        )
        cur.execute(
            """
            INSERT INTO memplex_changelog
                (func_id, ts, event_type, description, source, actor, tenant_id,
                 owner_subject, workspace, visibility, source_agent, source_session)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                func_id,
                datetime.now(UTC),
                event_type,
                description,
                src,
                "system",
                *identity,
            ),
        )

    def add(self, func: Function, source: SourceDocument) -> None:
        """Add a Function, merging FieldValues when a Function with the same
        ``name_normalized`` already exists (base contract; lite semantics)."""
        if not isinstance(func, Function):
            raise ValueError(_ONLY_FUNCTION_NODES.format(backend="PostgreSQL"))  # noqa: TRY004 - exact-type check is deliberate (blocks bool/int equivalence and subclass bypass)
        validate_func_id(func.id)
        validate_domain(func.domain)
        context = self._write_identity(func)
        with self._function_write_transaction(context, "add") as cur:
            node, created = self._merge_or_insert_function(cur, func, context)
            event_type = "created" if created else "updated"
            description = (
                f"Created function: {node.name}"
                if created
                else "Merged fields from source"
            )
            self._record_changelog(cur, node.id, event_type, description, source, node=node)

    def update_function_role(
        self,
        memory_id: str,
        role: str,
        new_value: str,
        *,
        before_persist: Callable[[Function], None] | None = None,
    ) -> tuple[Function, str | None]:
        """Edit one role on the locked canonical row, retaining its history.

        Patching the locked row rather than replacing a caller snapshot
        preserves concurrent edits to other roles.  The Function, current
        search projection, embedding and audit entry share one transaction.
        """
        context = self._authorization_context()
        with self._function_write_transaction(context, "update_function_role") as cur:
            locked = self._locked_function_by_id(cur, memory_id, context)
            if locked is None:
                raise PostgresWriteRejected(_PG_WRITE_NO_AUTHORIZED_ROW)
            canonical, identity = locked
            # Keep the existing shared-workspace writer-attribution contract.
            # Private/session records retain the locked identity and grants.
            if canonical.visibility == "workspace":
                self._write_identity(canonical)
                identity = self._row_identity_values(context, canonical)
            old_value = canonical.update_role(role, new_value)
            if before_persist is not None:
                before_persist(canonical)
            self._upsert_function(cur, canonical, identity, clear_failed_embedding=True)
            self._record_changelog(
                cur, canonical.id, "updated", f"Updated {role}", None, node=canonical,
            )
        return canonical, old_value

    @staticmethod
    def _is_unique_violation(exc: BaseException) -> bool:
        """Recognise psycopg2's portable SQLSTATE without importing it.

        Keeping this SQLSTATE test local lets mock/unit environments exercise
        the public logic without an optional psycopg dependency.
        """
        return getattr(exc, "pgcode", None) == "23505"

    @staticmethod
    def _locked_function_row(
        row: tuple,
        context: AuthorizationContext,
    ) -> tuple[Function, tuple[str, str, str, str, str, str]]:
        data = row[1] if isinstance(row[1], dict) else json.loads(row[1])
        function = _func_from_json(data)
        # Unit doubles predate relational identity fields.  Production queries
        # below always select all six and therefore never use this fallback.
        if len(row) < 8:
            identity = PostgresMemoryStore._row_identity_values(context, function)
        else:
            identity = tuple(row[2:8])
        return function, identity

    def _locked_function_by_id(
        self,
        cur: Any,
        func_id: str,
        context: AuthorizationContext,
    ) -> tuple[Function, tuple[str, str, str, str, str, str]] | None:
        """Lock a visible canonical row by tenant/id before name lookup."""
        cur.execute(
            "SELECT id, data, tenant_id, owner_subject, workspace, visibility, "
            "source_agent, source_session FROM memplex_functions "
            f"WHERE {_acl_scope_sql()} AND id = %s FOR UPDATE",
            (func_id,),
        )
        row = cur.fetchone()
        return None if row is None else self._locked_function_row(row, context)

    def _require_visible_function_endpoint(
        self,
        cur: Any,
        func_id: str,
        context: AuthorizationContext,
    ) -> tuple[Function, tuple[str, str, str, str, str, str]]:
        """Require an edge endpoint to be a visible durable canonical node."""
        locked = self._locked_function_by_id(cur, func_id, context)
        if locked is None:
            raise PostgresWriteRejected(
                _PG_WRITE_NO_AUTHORIZED_ROW
            )
        return locked

    @staticmethod
    def _is_graph_builder_domain_endpoint(
        edge: GraphEdge,
        source: Function | None,
        target_id: str,
    ) -> bool:
        """Recognise GraphBuilder's non-memory ``BELONGS_TO`` domain node.

        Domain labels deliberately use human text (including non-ASCII),
        whereas ``Function.id`` intentionally rejects such values.  They are
        graph vocabulary, not persisted memory functions.  Only this exact
        source-derived form remains exempt from the canonical-function
        endpoint rule; arbitrary absent endpoints fail closed.
        """
        if edge.edge_type != "BELONGS_TO" or source is None:
            return False
        try:
            # Graph merge may have mapped an incoming normalized-name alias
            # onto an existing canonical Function. Validate the resolved
            # endpoints, not the caller's stale edge source ID.
            resolved_edge = GraphEdge(
                source=source.id,
                target=target_id,
                edge_type=edge.edge_type,
            )
            validate_belongs_to_edges((source,), (resolved_edge,))
        except ValueError:
            return False
        return True

    def _normalized_function(
        self,
        cur: Any,
        normalized_name: str,
        incoming: Function,
        context: AuthorizationContext,
    ) -> tuple[Function, tuple[str, str, str, str, str, str]] | None:
        """Lock the one partial-unique domain selected by *incoming*.

        ACL visibility is deliberately broader than uniqueness.  For example,
        one subject can read both a workspace row and its private user row,
        but those are distinct records.  Match the migrated partial-index
        key exactly before considering a merge.
        """
        if not normalized_name:
            return None
        tenant, subject, workspace, visibility, agent, session = self._row_identity_values(
            context, incoming
        )
        if visibility == "workspace":
            scope_sql = "tenant_id = %s AND visibility = 'workspace' AND workspace = %s"
            scope_params: tuple[str, ...] = (tenant, workspace)
        elif visibility == "user":
            scope_sql = "tenant_id = %s AND visibility = 'user' AND owner_subject = %s"
            scope_params = (tenant, subject)
        else:
            scope_sql = (
                "tenant_id = %s AND visibility = 'session' AND workspace = %s "
                "AND owner_subject = %s AND source_agent = %s AND source_session = %s"
            )
            scope_params = (tenant, workspace, subject, agent, session)
        cur.execute(
            "SELECT id, data, tenant_id, owner_subject, workspace, visibility, "
            "source_agent, source_session FROM memplex_functions "
            f"WHERE {scope_sql} "
            "AND lower(btrim(coalesce(data->>'name_normalized', data->>'name', ''))) = %s "
            "LIMIT 1 FOR UPDATE",
            (*scope_params, normalized_name),
        )
        row = cur.fetchone()
        return None if row is None else self._locked_function_row(row, context)

    def _merge_or_insert_function(
        self,
        cur: Any,
        incoming: Function,
        context: AuthorizationContext,
    ) -> tuple[Function, bool]:
        """Return the canonical function and whether it was newly inserted.

        The caller must already have bound ``incoming`` to the authenticated
        identity and own the surrounding transaction.  A normalized-name
        canonical function is immutable in identity, visibility, namespace
        and provenance.  The one existing compatibility exception is an
        explicit same-id workspace update, whose authorized current writer
        becomes canonical while its visibility remains workspace.  Both
        ``add`` and graph ``merge`` use this exact primitive so partial-index
        races converge the same way.
        """
        if not isinstance(incoming, Function):
            raise ValueError(_GRAPH_NODES_MUST_BE_FUNCTIONS.format(backend="PostgreSQL"))  # noqa: TRY004 - exact-type check is deliberate (blocks bool/int equivalence and subclass bypass)
        validate_func_id(incoming.id)
        validate_domain(incoming.domain)
        locked = self._locked_function_by_id(cur, incoming.id, context)
        matched_by_id = locked is not None
        if locked is None:
            normalized = (incoming.name_normalized or incoming.name or "").strip().lower()
            locked = self._normalized_function(cur, normalized, incoming, context)
        if locked is not None:
            canonical, identity = locked
            # An explicit same-id update to shared workspace memory is the
            # long-standing collaboration contract: the latest authorized
            # workspace writer becomes its canonical writer.  This is
            # intentionally narrower than normalized-name convergence, where
            # a different incoming id must never take over the existing row.
            # Private/session rows retain their locked identity and cannot be
            # widened merely by supplying an incoming workspace visibility.
            if matched_by_id and canonical.visibility == "workspace":
                self._write_identity(canonical)
                identity = self._row_identity_values(context, canonical)
            self._merge_function(canonical, incoming)
            self._upsert_function(cur, canonical, identity)
            return canonical, False

        cur.execute("SAVEPOINT memplex_function_insert")
        try:
            self._upsert_function(cur, incoming)
            cur.execute("RELEASE SAVEPOINT memplex_function_insert")
            return incoming, True
        except BaseException as exc:
            if not self._is_unique_violation(exc):
                raise
            # The unique violation belongs to the exact partial-index domain
            # selected by ``incoming``.  Do not widen ACL scope or replace a
            # competing row's identity.
            cur.execute("ROLLBACK TO SAVEPOINT memplex_function_insert")
            normalized = (incoming.name_normalized or incoming.name or "").strip().lower()
            locked = self._normalized_function(cur, normalized, incoming, context)
            if locked is None:
                raise
            canonical, identity = locked
            self._merge_function(canonical, incoming)
            self._upsert_function(cur, canonical, identity)
            return canonical, False

    @staticmethod
    def _function_merge_sort_key(
        node: Function,
        context: AuthorizationContext,
    ) -> tuple[str, str, str, str, str, str, str, str]:
        """Return the deterministic row-lock order for incoming Functions.

        The partial unique indexes divide names by visibility scope, so both
        the exact scope and normalized name belong in the ordering key.  The
        immutable ID is the final tie breaker.  Keeping this in one helper
        makes reverse graph payloads lock the same sequence across workers.
        """
        tenant, subject, workspace, visibility, agent, session = (
            PostgresMemoryStore._row_identity_values(context, node)
        )
        normalized = (node.name_normalized or node.name or "").strip().lower()
        if visibility == "workspace":
            scope = (tenant, visibility, workspace, "", "", "")
        elif visibility == "user":
            scope = (tenant, visibility, subject, "", "", "")
        else:
            scope = (tenant, visibility, workspace, subject, agent, session)
        return (*scope, normalized, node.id)

    @staticmethod
    def _merge_function(existing: Function, incoming: Function) -> Function:
        merged_trigger = _merge_field_values(existing.trigger, incoming.trigger)
        merged_condition = _merge_field_values(existing.condition, incoming.condition)
        merged_action = _merge_field_values(existing.action, incoming.action)
        merged_benefit = _merge_field_values(existing.benefit, incoming.benefit)
        changed = (
            merged_trigger != existing.trigger
            or merged_condition != existing.condition
            or merged_action != existing.action
            or merged_benefit != existing.benefit
        )
        existing.trigger = merged_trigger
        existing.condition = merged_condition
        existing.action = merged_action
        existing.benefit = merged_benefit
        for paragraph in incoming.source_paragraphs:
            if paragraph not in existing.source_paragraphs:
                existing.source_paragraphs.append(paragraph)
                changed = True
        incoming_version = int(getattr(incoming, "version", 1) or 1)
        if incoming_version > existing.version:
            existing.version = incoming_version
            changed = True
        elif changed:
            existing.version += 1
        if changed:
            existing.updated_at = datetime.now(UTC).isoformat()
        return existing

    def add_batch(
        self,
        funcs: list[Function],
        sources: list[SourceDocument],
    ) -> BatchResult:
        """Batch add.  Per-item failures are isolated and recorded in
        ``BatchResult.failed_items``; each item goes through :meth:`add`
        so embeddings and changelog entries are written too."""
        result = BatchResult(total=len(funcs))
        for func, src in zip(funcs, sources):
            try:
                self.add(func, src)
                result.succeeded += 1
            except Exception as exc:  # noqa: BLE001 - broad catch with explicit fallback handling
                result.failed_items.append(
                    {
                        "func_id": func.id,
                        "name": func.name,
                        "error": str(exc),
                    }
                )
        return result

    def add_observation(self, observation: Observation) -> None:
        context = self._write_identity(observation)
        identity = self._row_identity_values(context, observation)
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            payload = _obs_to_json(observation)
            self._bind_local_sync_context(cur, "observation", observation.id, payload)
            cur.execute(
                f"""
                INSERT INTO memplex_observations
                    (id, data, created_at, tenant_id, owner_subject, workspace,
                     visibility, source_agent, source_session)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, id) DO UPDATE SET
                    data = EXCLUDED.data,
                    owner_subject = EXCLUDED.owner_subject,
                    workspace = EXCLUDED.workspace,
                    visibility = EXCLUDED.visibility,
                    source_agent = EXCLUDED.source_agent,
                    source_session = EXCLUDED.source_session
                WHERE {_acl_scope_sql('memplex_observations')}
                RETURNING id
                """,
                (
                    observation.id,
                    json.dumps(payload),
                    datetime.now(UTC),
                    *identity,
                ),
            )
            self._require_returning(cur, (observation.id,))
            self._record_changelog(
                cur,
                observation.id,
                "created",
                f"Stored observation: {observation.name}",
                None,
                node=observation,
            )

    # ── Fact / Preference (optional MemoryStore extensions) ─────────

    @staticmethod
    def _stamp_node(node: Any) -> None:
        """Fill created_at/updated_at on a Fact/Preference before upsert."""
        now = datetime.now(UTC).isoformat()
        if not node.created_at:
            node.created_at = now
        node.updated_at = now

    def _embed_typed_node(self, node: Any) -> str | None:
        """Return a pgvector-literal string for a Fact or Preference, or None."""
        if self._vector_dim <= 0 or self._embedder is None:
            return None
        try:
            body = (
                _fact_search_text(node)
                if isinstance(node, Fact)
                else _preference_search_text(node)
                if isinstance(node, Preference)
                else ""
            )
            if not body:
                return None
            vec = self._embedder.embed(body)
            return _format_pgvector_literal(vec, self._vector_dim)
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug(
                "pgvector embed failed for %s, storing NULL: %s",
                getattr(node, "id", ""),
                exc,
            )
        return None

    def _upsert_typed_node(
        self,
        cur: Any,
        table: str,
        node: Any,
        context: AuthorizationContext,
        *,
        data: dict | None = None,
    ) -> None:
        """Upsert a typed node through the caller-owned transaction cursor."""
        identity = self._row_identity_values(context, node)
        data = data if data is not None else node.to_dict()
        embedding = (
            self._embed_typed_node(node)
            if table in {"memplex_facts", "memplex_preferences"}
            else None
        )
        if embedding is not None:
            cur.execute(
                f"""
                INSERT INTO {table}
                    (id, data, updated_at, embedding, tenant_id, owner_subject,
                     workspace, visibility, source_agent, source_session)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, id) DO UPDATE SET
                    data = EXCLUDED.data,
                    updated_at = EXCLUDED.updated_at,
                    embedding = EXCLUDED.embedding,
                    owner_subject = EXCLUDED.owner_subject,
                    workspace = EXCLUDED.workspace,
                    visibility = EXCLUDED.visibility,
                    source_agent = EXCLUDED.source_agent,
                    source_session = EXCLUDED.source_session
                WHERE {_acl_scope_sql(table)}
                RETURNING id
                """,
                (node.id, json.dumps(data), _iso(node.updated_at), embedding, *identity),
            )
        else:
            has_embedding_column = False
            if table in {"memplex_facts", "memplex_preferences"}:
                has_embedding_column = self._vector_dim > 0
                if not has_embedding_column:
                    cur.execute(
                        "SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_attribute "
                        "WHERE attrelid = %s::regclass "
                        "AND attname = 'embedding' AND attnum > 0 AND NOT attisdropped)",
                        (table,),
                    )
                    column_row = cur.fetchone()
                    has_embedding_column = bool(column_row and column_row[0] is True)
            clear_embedding_sql = "embedding = NULL," if has_embedding_column else ""
            cur.execute(
                f"""
                INSERT INTO {table}
                    (id, data, updated_at, tenant_id, owner_subject, workspace,
                     visibility, source_agent, source_session)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tenant_id, id) DO UPDATE SET
                    data = EXCLUDED.data,
                    updated_at = EXCLUDED.updated_at,
                    {clear_embedding_sql}
                    owner_subject = EXCLUDED.owner_subject,
                    workspace = EXCLUDED.workspace,
                    visibility = EXCLUDED.visibility,
                    source_agent = EXCLUDED.source_agent,
                    source_session = EXCLUDED.source_session
                WHERE {_acl_scope_sql(table)}
                RETURNING id
                """,
                (node.id, json.dumps(data), _iso(node.updated_at), *identity),
            )
        self._require_returning(cur, (node.id,))

    def add_fact(self, fact: Fact) -> None:
        """Persist a Fact (upsert by id) into ``memplex_facts`` + changelog."""
        self._stamp_node(fact)
        context = self._write_identity(fact)
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            data = fact.to_dict()
            self._bind_local_sync_context(cur, "fact", fact.id, data)
            self._upsert_typed_node(cur, "memplex_facts", fact, context, data=data)
            self._record_changelog(
                cur, fact.id, "created", f"Stored fact: {fact.name or fact.subject}",
                None, node=fact,
            )

    def persist_paragraphs(
        self,
        paragraphs: list,
        *,
        trust_tier: int,
        source_hint: str,
        tenant_id: str | None = None,
        owner_subject_id: str | None = None,
        workspace_id: str | None = None,
        visibility: str | None = None,
        source_agent: str | None = None,
        authorization: AuthorizationContext | None = None,
    ) -> None:
        """ADR-013 Stage 2 raw layer on PostgreSQL (B3): upsert verbatim
        paragraphs into ``memplex_paragraphs``.

        Ids are the same content-addressed values the lite pair stores,
        so source_paragraphs references resolve on both backends. Rows
        ride the typed upsert without the sync context - carrying
        paragraphs over the wire is Stage 3 (SyncNodeType extension).

        The identity kwargs are the service-projected write identity,
        accepted for duck-type call parity with the lite backend; this
        facade stamps the equivalent columns (tenant_id / owner_subject /
        workspace / visibility / source_agent) from its own request-
        scoped authorization context below, so the kwargs are
        intentionally not persisted a second time.
        """
        import json as _json

        from memplex.models.paragraph import persisted_paragraph_id, source_document_id

        context = self._authorization_context()
        if authorization is not None and authorization != context:
            raise PermissionError("paragraph identity must match the scoped store")
        now = datetime.now(UTC)
        document_id = source_document_id(source_hint, paragraphs)
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            now_iso = now.isoformat()
            for para in paragraphs:
                raw_text = (getattr(para, "raw_text", "") or "").strip()
                if not raw_text:
                    continue
                row_id = persisted_paragraph_id(
                    source_hint, getattr(para, "id", ""), raw_text
                )
                identity = self._row_identity_values(
                    context, visibility=visibility or "workspace"
                )
                payload_dict: dict[str, Any] = {
                    "raw_text": raw_text,
                    "capture_document_id": document_id,
                    "trust_tier": int(trust_tier),
                    "source": (getattr(para, "source", "") or "")[:200],
                    "created_at": now_iso,
                    "last_observed_at": now_iso,
                    "observation_count": 1,
                }
                if getattr(para, "is_trajectory", False):
                    payload_dict["is_trajectory"] = True
                if self._sync_capture_policy.mode == "required":
                    cur.execute(
                        f"SELECT data FROM memplex_paragraphs "
                        f"WHERE {_acl_scope_sql('memplex_paragraphs')} AND id = %s FOR UPDATE",
                        (row_id,),
                    )
                    existing_row = cur.fetchone()
                    if existing_row is not None:
                        existing_data = (
                            existing_row[0]
                            if isinstance(existing_row[0], dict)
                            else _json.loads(existing_row[0])
                        )
                        merged_payload = _merge_reobserved_paragraph_payload(
                            existing_data, payload_dict
                        )
                        self._bind_local_sync_context(
                            cur,
                            "paragraph",
                            row_id,
                            _paragraph_sync_payload(row_id, merged_payload),
                        )
                        cur.execute(
                            "UPDATE memplex_paragraphs SET data = %s::jsonb, updated_at = %s "
                            f"WHERE {_acl_scope_sql('memplex_paragraphs')} AND id = %s",
                            (_json.dumps(merged_payload), now, row_id),
                        )
                        continue
                self._bind_local_sync_context(
                    cur, "paragraph", row_id, _paragraph_sync_payload(row_id, payload_dict)
                )
                cur.execute(
                    """
                    INSERT INTO memplex_paragraphs
                        (id, data, updated_at, tenant_id, owner_subject,
                         workspace, visibility, source_agent, source_session)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, id) DO UPDATE SET
                        data = EXCLUDED.data
                            || jsonb_build_object(
                                'capture_document_id',
                                memplex_paragraphs.data->'capture_document_id'
                            )
                            || CASE
                                WHEN COALESCE(memplex_paragraphs.data->>'created_at', '') <> ''
                                THEN jsonb_build_object('created_at', memplex_paragraphs.data->'created_at')
                                ELSE '{}'::jsonb
                            END
                            || CASE
                                WHEN COALESCE(memplex_paragraphs.data->>'consolidated_into', '') <> ''
                                THEN jsonb_build_object('consolidated_into', memplex_paragraphs.data->'consolidated_into')
                                ELSE '{}'::jsonb
                            END
                            || jsonb_build_object(
                                'observation_count',
                                COALESCE((memplex_paragraphs.data->>'observation_count')::int, 1) + 1
                            ),
                        updated_at = EXCLUDED.updated_at
                    """,
                    (
                        row_id,
                        _json.dumps(payload_dict),
                        now,
                        *identity,
                    ),
                )
            self._enforce_tier2_paragraph_cap(cur)

    def _enforce_tier2_paragraph_cap(self, cur: Any) -> None:
        """ADR-013 F2b write-side: bound unconsolidated tier<=2 paragraphs when capped."""
        cap = trust_tier2_cap()
        if cap <= 0:
            return
        if self._sync_capture_policy.mode == "required":
            cur.execute(
                f"""
                SELECT id
                FROM memplex_paragraphs
                WHERE {_acl_scope_sql('memplex_paragraphs')}
                  AND COALESCE((data->>'trust_tier')::int, 3) <= 2
                  AND COALESCE(data->>'consolidated_into', '') = ''
                ORDER BY COALESCE(data->>'created_at', updated_at::text, '') DESC, id DESC
                OFFSET %s
                FOR UPDATE
                """,
                (cap,),
            )
            for (doomed_id,) in cur.fetchall():
                self._bind_local_sync_context(cur, "paragraph", doomed_id, {})
                cur.execute(
                    f"DELETE FROM memplex_paragraphs WHERE {_acl_scope_sql('memplex_paragraphs')} "
                    "AND id = %s",
                    (doomed_id,),
                )
            return
        cur.execute(
            f"""
            WITH doomed AS (
                SELECT id
                FROM memplex_paragraphs
                WHERE {_acl_scope_sql('memplex_paragraphs')}
                  AND COALESCE((data->>'trust_tier')::int, 3) <= 2
                  AND COALESCE(data->>'consolidated_into', '') = ''
                ORDER BY COALESCE(data->>'created_at', updated_at::text, '') DESC, id DESC
                OFFSET %s
            )
            DELETE FROM memplex_paragraphs p
            USING doomed
            WHERE {_acl_scope_sql('p')} AND p.id = doomed.id
            """,
            (cap,),
        )

    def get_paragraph(self, para_id: str) -> dict | None:
        """Read one raw-paragraph row by its content-addressed id."""
        import json as _json

        context = self._authorization_context()
        scope_sql = _acl_scope_sql("memplex_paragraphs")
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            cur.execute(
                "SELECT data FROM memplex_paragraphs WHERE id = %s AND " + scope_sql,
                (para_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        payload = row[0] if not isinstance(row[0], str) else _json.loads(row[0])
        return dict(payload)

    def delete_paragraph(self, para_id: str) -> bool:
        """Delete one raw-paragraph row (emits outbound sync tombstone via Migration 0008)."""
        context = self._authorization_context()
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            self._bind_local_sync_context(cur, "paragraph", para_id, {})
            cur.execute(
                f"DELETE FROM memplex_paragraphs WHERE {_acl_scope_sql('memplex_paragraphs')}"
                " AND id = %s RETURNING id",
                (para_id,),
            )
            deleted = cur.fetchone() is not None
            if deleted:
                self._record_changelog(
                    cur, para_id, "deleted", f"Deleted paragraph: {para_id}", None
                )
        return deleted

    def mark_paragraphs_superseded(
        self,
        paragraph_ids: Sequence[str],
        stamp: str,
        *,
        superseded_by: str | None = None,
    ) -> int:
        """Stamp visible raw paragraphs as premise-superseded in JSONB."""
        unique_ids = list(dict.fromkeys(pid for pid in paragraph_ids if pid))
        if not unique_ids or not stamp:
            return 0
        context = self._authorization_context()
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            if self._sync_capture_policy.mode == "required":
                cur.execute(
                    f"SELECT id, data FROM memplex_paragraphs WHERE {_acl_scope_sql()} "
                    "AND id = ANY(%s) ORDER BY id FOR UPDATE",
                    (unique_ids,),
                )
                updated = 0
                for pid, raw_data in cur.fetchall():
                    payload = dict(raw_data if isinstance(raw_data, dict) else json.loads(raw_data))
                    payload["premise_superseded"] = stamp
                    if superseded_by:
                        payload["superseded_by"] = superseded_by
                    self._bind_local_sync_context(
                        cur, "paragraph", pid, _paragraph_sync_payload(pid, payload)
                    )
                    cur.execute(
                        "UPDATE memplex_paragraphs SET data = %s::jsonb "
                        f"WHERE {_acl_scope_sql()} AND id = %s RETURNING id",
                        (json.dumps(payload), pid),
                    )
                    if cur.fetchone() is not None:
                        updated += 1
                return updated
            if superseded_by:
                cur.execute(
                    "UPDATE memplex_paragraphs "
                    "SET data = COALESCE(data, '{}'::jsonb) || jsonb_build_object("
                    "'premise_superseded', %s::text, 'superseded_by', %s::text) "
                    f"WHERE {_acl_scope_sql()} AND id = ANY(%s) RETURNING id",
                    (stamp, superseded_by, unique_ids),
                )
            else:
                cur.execute(
                    "UPDATE memplex_paragraphs "
                    "SET data = jsonb_set(COALESCE(data, '{}'::jsonb), '{premise_superseded}', "
                    f"to_jsonb(%s::text), true) WHERE {_acl_scope_sql()} "
                    "AND id = ANY(%s) RETURNING id",
                    (stamp, unique_ids),
                )
            return len(cur.fetchall())

    def list_paragraphs(self, limit: int = 5000) -> dict[str, dict[str, Any]]:
        """Return bounded visible raw-paragraph rows keyed by ID."""
        cap = max(0, int(limit))
        if cap == 0:
            return {}
        cur = self._execute(
            "SELECT id, data, updated_at, visibility FROM memplex_paragraphs "
            f"WHERE {_acl_scope_sql('memplex_paragraphs')} "
            "ORDER BY updated_at DESC NULLS LAST, id LIMIT %s",
            (cap,),
            commit=False,
        )
        rows = cur.fetchall()
        cur.close()
        result: dict[str, dict[str, Any]] = {}
        for record in rows:
            parsed = self._decode_paragraph_listing_row(record)
            if parsed is not None:
                result[parsed["id"]] = parsed
        return result

    @staticmethod
    def _decode_paragraph_listing_row(record: Any) -> dict[str, Any] | None:
        if not record or len(record) < 2:
            return None
        row_id, raw_data = record[0], record[1]
        if not isinstance(row_id, str) or not row_id:
            return None
        data = raw_data if isinstance(raw_data, dict) else json.loads(raw_data)
        if not isinstance(data, dict):
            return None
        updated_at = record[2] if len(record) > 2 else None
        visibility = record[3] if len(record) > 3 else data.get("visibility")
        created_at = data.get("created_at")
        if not created_at and updated_at is not None:
            created_at = updated_at.isoformat() if isinstance(updated_at, datetime) else str(updated_at)
        row = dict(data)
        row["id"] = row_id
        row.setdefault("raw_text", "")
        row["trust_tier"] = safe_trust_tier(data)
        row.setdefault("source", "")
        row["created_at"] = created_at
        row.setdefault("last_observed_at", created_at)
        row["observation_count"] = int(data.get("observation_count", 1) or 1)
        if visibility:
            row["visibility"] = visibility
        return row

    def mark_paragraphs_consolidated(self, mapping: Mapping[str, str]) -> int:
        """Stamp visible raw paragraphs with consolidated_into=<target_id>."""
        pairs = [(pid, str(target)) for pid, target in mapping.items() if pid and target]
        if not pairs:
            return 0
        context = self._authorization_context()
        updated = 0
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            for pid, target in pairs:
                if self._sync_capture_policy.mode == "required":
                    cur.execute(
                        f"SELECT data FROM memplex_paragraphs WHERE {_acl_scope_sql()} "
                        "AND id = %s FOR UPDATE",
                        (pid,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        continue
                    payload = dict(row[0] if isinstance(row[0], dict) else json.loads(row[0]))
                    payload["consolidated_into"] = target
                    self._bind_local_sync_context(
                        cur, "paragraph", pid, _paragraph_sync_payload(pid, payload)
                    )
                    cur.execute(
                        "UPDATE memplex_paragraphs SET data = %s::jsonb "
                        f"WHERE {_acl_scope_sql()} AND id = %s RETURNING id",
                        (json.dumps(payload), pid),
                    )
                else:
                    cur.execute(
                        "UPDATE memplex_paragraphs "
                        "SET data = jsonb_set(COALESCE(data, '{}'::jsonb), '{consolidated_into}', "
                        f"to_jsonb(%s::text), true) WHERE {_acl_scope_sql()} "
                        "AND id = %s RETURNING id",
                        (target, pid),
                    )
                if cur.fetchone() is not None:
                    updated += 1
        return updated

    def evict_paragraphs(self, paragraph_ids: Sequence[str]) -> int:
        """Delete specified raw paragraphs inside caller scope."""
        unique_ids = list(dict.fromkeys(pid for pid in paragraph_ids if pid))
        if not unique_ids:
            return 0
        context = self._authorization_context()
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            if self._sync_capture_policy.mode == "required":
                cur.execute(
                    f"SELECT id FROM memplex_paragraphs WHERE {_acl_scope_sql()} "
                    "AND id = ANY(%s) ORDER BY id FOR UPDATE",
                    (unique_ids,),
                )
                deleted = 0
                for (pid,) in cur.fetchall():
                    self._bind_local_sync_context(cur, "paragraph", pid, {})
                    cur.execute(
                        f"DELETE FROM memplex_paragraphs WHERE {_acl_scope_sql()} "
                        "AND id = %s RETURNING id",
                        (pid,),
                    )
                    if cur.fetchone() is not None:
                        deleted += 1
                return deleted
            cur.execute(
                f"DELETE FROM memplex_paragraphs WHERE {_acl_scope_sql()} "
                "AND id = ANY(%s) RETURNING id",
                (unique_ids,),
            )
            return len(cur.fetchall())

    def add_preference(self, preference: Preference) -> None:
        """Persist a Preference (upsert by id) into ``memplex_preferences``."""
        self._stamp_node(preference)
        context = self._write_identity(preference)
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            data = preference.to_dict()
            self._bind_local_sync_context(cur, "preference", preference.id, data)
            self._upsert_typed_node(
                cur,
                "memplex_preferences",
                preference,
                context,
                data=data,
            )
            self._record_changelog(
                cur, preference.id, "created",
                f"Stored preference: {preference.name or preference.aspect}",
                None, node=preference,
            )

    def get_fact(self, fact_id: str) -> Fact | None:
        cur = self._execute(
            "SELECT data FROM memplex_facts "
            f"WHERE {_acl_scope_sql()} AND id = %s",
            (fact_id,),
            commit=False,
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None
        data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
        return Fact.from_dict(data)

    def get_preference(self, preference_id: str) -> Preference | None:
        cur = self._execute(
            "SELECT data FROM memplex_preferences "
            f"WHERE {_acl_scope_sql()} AND id = %s",
            (preference_id,),
            commit=False,
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None
        data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
        return Preference.from_dict(data)

    def list_state_slot_nodes(
        self, slots: set[str], *, limit: int, personal: AuthorizationContext | None = None,
    ) -> list[MemoryNode]:
        """Limit after the same scoped SQL predicate as the typed list methods."""
        if not slots or limit < 1:
            return []
        # Table names and decoders are fixed. Slot values are bound parameters.
        decoders = {"functions": _func_from_json, "facts": Fact.from_dict, "preferences": Preference.from_dict}
        condition = ""
        params: tuple[Any, ...] = (sorted(slots),)
        if personal is not None:
            condition = " AND tenant_id = %s AND owner_subject = %s AND workspace = %s"
            params += (personal.principal.tenant_id, personal.principal.subject_id, personal.workspace_id)
        parts = [
            f"SELECT '{kind}' AS kind, data FROM memplex_{kind} "
            f"WHERE {_acl_scope_sql()} AND data->'namespace'->>'state_slot' = ANY(%s){condition}"
            for kind in decoders
        ]
        cur = self._execute(
            "SELECT kind, data FROM (" + " UNION ALL ".join(parts) + ") AS candidates "
            "ORDER BY COALESCE(data->>'updated_at', data->>'created_at', '') DESC, data->>'id' DESC LIMIT %s",
            (*params * len(parts), limit), commit=False,
        )
        try:
            return [decoders[kind](row if isinstance(row, dict) else json.loads(row)) for kind, row in cur.fetchall()]
        finally:
            cur.close()

    def list_facts(
        self, offset: int = 0, limit: int = 1000, owner: str | None = None
    ) -> list[Fact]:
        if owner:
            cur = self._execute(
                "SELECT data FROM memplex_facts "
                f"WHERE {_acl_scope_sql()} AND data->>'owner' = %s "
                "ORDER BY data->>'updated_at' DESC OFFSET %s LIMIT %s",
                (owner, offset, limit),
                commit=False,
            )
        else:
            cur = self._execute(
                "SELECT data FROM memplex_facts "
                f"WHERE {_acl_scope_sql()} "
                "ORDER BY data->>'updated_at' DESC "
                "OFFSET %s LIMIT %s",
                (offset, limit),
                commit=False,
            )
        facts = []
        for row in cur.fetchall():
            data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            facts.append(Fact.from_dict(data))
        cur.close()
        return facts

    def list_preferences(
        self, offset: int = 0, limit: int = 1000, owner: str | None = None
    ) -> list[Preference]:
        if owner:
            cur = self._execute(
                "SELECT data FROM memplex_preferences "
                f"WHERE {_acl_scope_sql()} AND data->>'owner' = %s "
                "ORDER BY data->>'updated_at' DESC OFFSET %s LIMIT %s",
                (owner, offset, limit),
                commit=False,
            )
        else:
            cur = self._execute(
                "SELECT data FROM memplex_preferences "
                f"WHERE {_acl_scope_sql()} "
                "ORDER BY data->>'updated_at' DESC "
                "OFFSET %s LIMIT %s",
                (offset, limit),
                commit=False,
            )
        prefs = []
        for row in cur.fetchall():
            data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            prefs.append(Preference.from_dict(data))
        cur.close()
        return prefs

    def list_observations(
        self,
        offset: int = 0,
        limit: int = 1000,
        category: str | None = None,
        owner: str | None = None,
    ) -> list[Observation]:
        """Paginated Observation listing with optional JSONB filters."""
        clauses = []
        params: list = []
        if category is not None:
            clauses.append("o.data->>'category' = %s")
            params.append(category)
        if owner is not None:
            clauses.append("o.data->>'owner' = %s")
            params.append(owner)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        cur = self._execute(
            "SELECT o.data FROM memplex_observations o "
            "JOIN (SELECT current_setting('memplex.tenant_id', true) AS tenant_id) scope "
            f"ON {_acl_scope_sql('o')} "
            f"{where}ORDER BY o.created_at DESC OFFSET %s LIMIT %s",
            (*params, offset, limit),
            commit=False,
        )
        observations = []
        for row in cur.fetchall():
            data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            # Observation.from_dict tolerates rows predating the category key.
            observations.append(Observation.from_dict(data))
        cur.close()
        return observations

    def get_observation(self, observation_id: str) -> Observation | None:
        cur = self._execute(
            "SELECT data FROM memplex_observations "
            f"WHERE {_acl_scope_sql()} AND id = %s",
            (observation_id,),
            commit=False,
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None
        data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
        return Observation.from_dict(data)

    def delete_fact(self, fact_id: str) -> None:
        context = self._authorization_context()
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            self._bind_local_sync_context(cur, "fact", fact_id, {})
            cur.execute(
                f"DELETE FROM memplex_facts WHERE {_acl_scope_sql()} AND id = %s RETURNING id",
                (fact_id,),
            )
            if cur.fetchone() is None:
                return
            self._record_changelog(
                cur, fact_id, "deleted", f"Deleted fact: {fact_id}", None
            )

    def delete_preference(self, preference_id: str) -> None:
        context = self._authorization_context()
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            self._bind_local_sync_context(cur, "preference", preference_id, {})
            cur.execute(
                f"DELETE FROM memplex_preferences WHERE {_acl_scope_sql()} AND id = %s RETURNING id",
                (preference_id,),
            )
            if cur.fetchone() is None:
                return
            self._record_changelog(
                cur, preference_id, "deleted",
                f"Deleted preference: {preference_id}", None,
            )

    def delete_observation(self, observation_id: str) -> None:
        context = self._authorization_context()
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            self._bind_local_sync_context(cur, "observation", observation_id, {})
            cur.execute(
                f"DELETE FROM memplex_observations WHERE {_acl_scope_sql()} AND id = %s RETURNING id",
                (observation_id,),
            )
            if cur.fetchone() is None:
                return
            self._record_changelog(
                cur,
                observation_id,
                "deleted",
                f"Deleted observation: {observation_id}",
                None,
            )

    def increment_access(self, func_id: str) -> None:
        context = self._authorization_context()
        with self._function_write_transaction(context, "increment_access") as cur:
            locked = self._locked_function_by_id(cur, func_id, context)
            if locked is None:
                return
            node, _identity = locked
            node.access_count = (int(node.access_count or 0) + 1)
            node.last_accessed_at = datetime.now(UTC).isoformat()
            payload = _func_to_json(node)
            self._bind_local_sync_context(cur, "function", func_id, payload)
            cur.execute(
                f"""
                UPDATE memplex_functions
                SET data = %s, updated_at = %s
                WHERE {_acl_scope_sql()} AND id = %s
                RETURNING id
                """,
                (json.dumps(payload), node.updated_at, func_id),
            )
            self._require_returning(cur, (func_id,))

    def increment_access_batch(self, func_ids: Any) -> None:
        context = self._authorization_context()
        with self._function_write_transaction(context, "increment_access_batch") as cur:
            for fid in func_ids:
                locked = self._locked_function_by_id(cur, fid, context)
                if locked is None:
                    continue
                node, _identity = locked
                node.access_count = (int(node.access_count or 0) + 1)
                node.last_accessed_at = datetime.now(UTC).isoformat()
                payload = _func_to_json(node)
                self._bind_local_sync_context(cur, "function", fid, payload)
                cur.execute(
                    f"""
                    UPDATE memplex_functions
                    SET data = %s, updated_at = %s
                    WHERE {_acl_scope_sql()} AND id = %s
                    RETURNING id
                    """,
                    (json.dumps(payload), node.updated_at, fid),
                )
                self._require_returning(cur, (fid,))

    # ── Retrieval ───────────────────────────────────────────────────

    def _cjk_lexical_fallback(
        self, text: str, fetch_limit: int, *, include_preferences: bool
    ) -> list[tuple[Any, ...]]:
        """Bounded, ACL-scoped CJK bigram ILIKE + BM25 fallback when tsvector returns 0 hits.

        Expressions mirror Migration 0009's optional ``*_trgm_idx`` GIN trigram
        indexes so PostgreSQL uses index scans when ``pg_trgm`` is installed.
        """
        patterns = _cjk_like_patterns(text)
        if not patterns:
            return []
        fn_expr = (
            "(coalesce(f.data->>'name', '') || ' ' || coalesce(f.data->>'domain', '') || ' ' || "
            "coalesce(f.data->>'trigger_text', '') || ' ' || coalesce(f.data->>'action_text', ''))"
        )
        fact_expr = (
            "(coalesce(fact.data->>'subject', '') || ' ' || coalesce(fact.data->>'predicate', '') || ' ' || "
            "coalesce(fact.data->>'object', fact.data->>'object_', '') || ' ' || coalesce(fact.data->>'name', ''))"
        )
        pref_expr = (
            "(coalesce(pref.data->>'name', '') || ' ' || coalesce(pref.data->>'aspect', '') || ' ' || "
            "coalesce(pref.data->>'preference', ''))"
        )
        like_clause_f = " OR ".join(f"{fn_expr} ILIKE %s" for _ in patterns)
        raw_like_clause_f = " OR ".join("f.data::text ILIKE %s" for _ in patterns)
        like_clause_fact = " OR ".join(f"{fact_expr} ILIKE %s" for _ in patterns)
        sql_parts = [
            (
                f"(SELECT f.id, f.data, 0.0::float AS score, 'function' AS row_kind "
                f"FROM memplex_functions f WHERE {_acl_scope_sql('f')} AND ({like_clause_f}) "
                "ORDER BY f.updated_at DESC NULLS LAST, f.id LIMIT %s)"
            ),
            (
                f"(SELECT f.id, f.data, 0.0::float AS score, 'function' AS row_kind "
                f"FROM memplex_functions f WHERE {_acl_scope_sql('f')} "
                f"AND NOT (f.data ? 'trigger_text') AND ({raw_like_clause_f}) "
                "ORDER BY f.updated_at DESC NULLS LAST, f.id LIMIT %s)"
            ),
            (
                f"(SELECT fact.id, fact.data, 0.0::float AS score, 'fact' AS row_kind "
                f"FROM memplex_facts fact WHERE {_acl_scope_sql('fact')} AND ({like_clause_fact}) "
                f"AND NOT EXISTS (SELECT 1 FROM memplex_functions shadow "
                f"WHERE shadow.id = fact.id AND {_acl_scope_sql('shadow')}) "
                "ORDER BY fact.updated_at DESC NULLS LAST, fact.id LIMIT %s)"
            ),
        ]
        params: list[Any] = [
            *patterns,
            fetch_limit,
            *patterns,
            fetch_limit,
            *patterns,
            fetch_limit,
        ]
        if include_preferences:
            like_clause_pref = " OR ".join(f"{pref_expr} ILIKE %s" for _ in patterns)
            sql_parts.append(
                f"(SELECT pref.id, pref.data, 0.0::float AS score, 'preference' AS row_kind "
                f"FROM memplex_preferences pref WHERE {_acl_scope_sql('pref')} AND ({like_clause_pref}) "
                f"AND NOT EXISTS (SELECT 1 FROM memplex_functions shadow "
                f"WHERE shadow.id = pref.id AND {_acl_scope_sql('shadow')}) "
                f"AND NOT EXISTS (SELECT 1 FROM memplex_facts shadow_fact "
                f"WHERE shadow_fact.id = pref.id AND {_acl_scope_sql('shadow_fact')}) "
                "ORDER BY pref.updated_at DESC NULLS LAST, pref.id LIMIT %s)"
            )
            params.extend([*patterns, fetch_limit])
        sql = " UNION ALL ".join(sql_parts)
        cur = self._execute(sql, tuple(params), commit=False)
        raw_rows = cur.fetchall()
        cur.close()
        if not raw_rows:
            return []
        candidates: dict[str, tuple[str, dict[str, Any], str, str]] = {}
        for row_id, raw_data, _score, row_kind in raw_rows:
            data = raw_data if isinstance(raw_data, dict) else json.loads(raw_data)
            if not isinstance(data, dict):
                continue
            body = _cjk_row_body(str(row_kind), data)
            if body.strip():
                candidates[str(row_id)] = (str(row_id), data, str(row_kind), body)
        if not candidates:
            return []
        ranked = local_bm25_search(
            text=text,
            functions=cast(dict[str, Function], candidates),
            text_factory=lambda item: cast(tuple[str, dict[str, Any], str, str], item)[3],
            top_k=fetch_limit,
        )
        return [
            (
                cast(tuple[str, dict[str, Any], str, str], item)[0],
                cast(tuple[str, dict[str, Any], str, str], item)[1],
                score / (score + 1.0),
                cast(tuple[str, dict[str, Any], str, str], item)[2],
            )
            for item, _body, score in ranked
        ]

    def _run_lexical_leg(
        self, text: str, fetch_limit: int, *, include_preferences: bool
    ) -> list[tuple[Any, ...]]:
        """Execute strict plainto_tsquery, then relaxed OR / CJK fallbacks on 0 hits."""
        limit_tuple = (
            (fetch_limit, fetch_limit, fetch_limit, fetch_limit)
            if include_preferences
            else (fetch_limit, fetch_limit, fetch_limit)
        )
        cur = self._execute(
            _lexical_union_sql("plainto_tsquery", include_preferences=include_preferences),
            (text, *limit_tuple),
            commit=False,
        )
        tsv_rows = list(cur.fetchall())
        cur.close()
        if not tsv_rows:
            relaxed_expr = _relaxed_tsquery_expr(text)
            if relaxed_expr is not None:
                try:
                    cur = self._execute(
                        _lexical_union_sql("to_tsquery", include_preferences=include_preferences),
                        (relaxed_expr, *limit_tuple),
                        commit=False,
                    )
                    tsv_rows = list(cur.fetchall())
                    cur.close()
                except Exception as exc:  # noqa: BLE001 - logged degradation path
                    logger.debug("relaxed lexical fallback failed: %s", exc)
        if not tsv_rows and _CJK_CHAR_RE.search(text):
            try:
                tsv_rows = self._cjk_lexical_fallback(
                    text, fetch_limit, include_preferences=include_preferences
                )
            except Exception as exc:  # noqa: BLE001 - logged degradation path
                logger.debug("CJK lexical fallback failed: %s", exc)
        return tsv_rows

    def _detect_vector_schema(self) -> str:
        """Probe pgvector's installed schema once so cosine SQL works under confined search_path."""
        if self._vector_dim <= 0:
            return ""
        if self._vector_schema_cache is not None:
            return self._vector_schema_cache
        try:
            cur = self._execute(
                """
                SELECT ns.nspname
                FROM pg_catalog.pg_extension AS ext
                JOIN pg_catalog.pg_namespace AS ns ON ns.oid = ext.extnamespace
                JOIN pg_catalog.pg_type AS typ
                  ON typ.typnamespace = ext.extnamespace AND typ.typname = 'vector'
                WHERE ext.extname = 'vector'
                """,
                (),
                commit=False,
            )
            row = cur.fetchone()
            cur.close()
            schema = str(row[0]) if row and row[0] else ""
        except Exception as exc:  # noqa: BLE001 - fail-soft fallback to unqualified vector cast
            logger.debug("vector schema probe failed, using unqualified vector cast: %s", exc)
            return ""
        self._vector_schema_cache = schema
        return schema

    def _detect_halfvec_schema(self) -> str:
        """Probe pgvector >= 0.7 ``halfvec`` schema once for high-dim (2000 < D <= 4000)."""
        if not (2000 < self._vector_dim <= 4000):
            return ""
        if self._halfvec_schema_cache is not None:
            return self._halfvec_schema_cache
        try:
            cur = self._execute(
                """
                SELECT ns.nspname
                FROM pg_catalog.pg_extension AS ext
                JOIN pg_catalog.pg_namespace AS ns ON ns.oid = ext.extnamespace
                JOIN pg_catalog.pg_type AS typ
                  ON typ.typnamespace = ext.extnamespace AND typ.typname = 'halfvec'
                WHERE ext.extname = 'vector'
                """,
                (),
                commit=False,
            )
            row = cur.fetchone()
            cur.close()
            schema = str(row[0]) if row and row[0] else ""
        except Exception as exc:  # noqa: BLE001 - fail-soft fallback to vector cast
            logger.debug("halfvec capability probe failed, using vector cast: %s", exc)
            return ""
        self._halfvec_schema_cache = schema
        return schema

    def _scoped_vector_rows(self, sql: str, params: tuple[Any, ...], limit: int) -> list[tuple[Any, ...]]:
        """Prefer exact visible rows to long iterative scans on selective ACLs."""
        cursor = self._pool_manager.read_cursor(self._bind_transaction_scope, self._authorization_context())
        with closing(cursor) as cur:
            # pgvector 1.x defaults to strict iterative scans. Under a narrow
            # ACL they can fill k with distant neighbors, preventing the exact
            # branch of _vector_union_sql from running. The extension may not
            # have registered its settings yet on a fresh connection. Check
            # its version and retain explicit operator overrides in either case.
            cur.execute(
                """
                SELECT pg_catalog.set_config(
                    'hnsw.ef_search',
                    greatest(nullif(pg_catalog.current_setting('hnsw.ef_search', true), '')::int,
                             CASE WHEN v1 THEN %s ELSE %s END)::text,
                    true
                ), CASE
                    WHEN v1
                     AND (nullif(pg_catalog.current_setting('hnsw.iterative_scan', true), '') IS NULL
                          OR EXISTS (SELECT FROM pg_catalog.pg_settings
                                     WHERE name = 'hnsw.iterative_scan' AND source = 'default'
                                       AND setting = 'strict_order'))
                    THEN pg_catalog.set_config('hnsw.iterative_scan', 'off', true)
                END
                FROM (SELECT EXISTS (SELECT FROM pg_catalog.pg_extension
                                     WHERE extname = 'vector' AND split_part(extversion, '.', 1) = '1') AS v1) ext
                """,
                (min(512, max(128, 8 * limit)), min(512, max(128, 4 * limit))),
            )
            cur.execute(sql, params)
            return list(cur.fetchall())

    def _run_native_vector_leg(
        self, text: str, fetch_limit: int, *, include_preferences: bool
    ) -> tuple[list[tuple[Any, ...]], Sequence[float] | None]:
        """Execute native pgvector cosine ANN search over Functions, Facts, and Preferences."""
        if self._vector_dim <= 0 or self._embedder is None:
            return [], None
        qvec: Sequence[float] | None = None
        try:
            embed_query = getattr(self._embedder, "embed_query", None)
            qvec = embed_query(text) if callable(embed_query) else self._embedder.embed(text)
            if qvec is not None and getattr(self._embedder, "is_dense", False) and not any(qvec):
                return [], qvec
            vec_lit = _format_pgvector_literal(qvec, self._vector_dim)
            if vec_lit is not None:
                halfvec_schema = self._detect_halfvec_schema() or None
                vector_schema = None if halfvec_schema else (self._detect_vector_schema() or None)
                branch = (vec_lit, vec_lit, fetch_limit, fetch_limit, vec_lit, fetch_limit)
                params = branch * (3 if include_preferences else 2) + (fetch_limit,)
                sql = _vector_union_sql(
                    include_preferences=include_preferences,
                    vector_schema=vector_schema,
                    halfvec_schema=halfvec_schema,
                    halfvec_dim=self._vector_dim if halfvec_schema else None,
                    fill_filtered=True,
                )
                raw_rows = self._scoped_vector_rows(sql, params, fetch_limit)
                rows = [
                    row
                    for row in raw_rows
                    if row[2] is not None
                    and math.isfinite(float(row[2]))
                    and float(row[2]) > 0.0
                ]
                return rows, qvec
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("pgvector search leg failed, using tsv only: %s", exc)
        return [], qvec

    @staticmethod
    def _backfill_text_for_row(kind: str, raw_data: Any) -> str:
        """Build the canonical embedding text for a Function, Fact, or Preference row."""
        data = raw_data if isinstance(raw_data, dict) else json.loads(raw_data)
        if not isinstance(data, dict):
            return ""
        if kind == "function":
            func = Function.from_dict(data)
            return (
                f"{func.name} {func.domain or ''} "
                + " ".join(
                    fv.desc
                    for role in (func.trigger, func.condition, func.action, func.benefit)
                    for fv in role
                    if fv.status == "active"
                )
            ).strip()
        if kind == "fact":
            return _fact_search_text(Fact.from_dict(data)).strip()
        if kind == "preference":
            return _preference_search_text(Preference.from_dict(data)).strip()
        return ""

    def _embed_backfill_items(self, items: list[tuple[str, str]]) -> dict[str, str]:
        """Embed a batch of ``(row_id, text)`` pairs into pgvector text literals."""
        embedder = self._embedder
        if embedder is None or not items or self._vector_dim <= 0:
            return {}
        embed_batch = getattr(embedder, "embed_documents", None) or (
            getattr(embedder, "embed_batch", None)
            if getattr(embedder, "is_dense", False)
            else None
        )
        encoded: dict[str, str] = {}
        if callable(embed_batch):
            try:
                vecs = embed_batch([body for _, body in items])
                if vecs is not None and hasattr(vecs, "__len__") and len(vecs) == len(items):
                    for (row_id, _), vec in zip(items, vecs):
                        vec_lit = _format_pgvector_literal(vec, self._vector_dim)
                        if vec_lit is not None:
                            encoded[row_id] = vec_lit
                    return encoded
            except Exception as exc:  # noqa: BLE001 - fall back to per-item embed
                logger.debug("batch backfill embedding failed, retrying per-row: %s", exc)
        for row_id, body in items:
            try:
                vec = embedder.embed(body)
                vec_lit = _format_pgvector_literal(vec, self._vector_dim)
                if vec_lit is not None:
                    encoded[row_id] = vec_lit
            except Exception as exc:  # noqa: BLE001 - best-effort per-row backfill
                logger.debug("backfill embed failed for %s: %s", row_id, exc)
        return encoded

    def _backfill_table_batch(
        self,
        *,
        kind: str,
        count_key: str,
        table_name: str,
        batch_limit: int,
        context: AuthorizationContext,
        counts: dict[str, int],
    ) -> tuple[int, int]:
        """Backfill up to *batch_limit* NULL-embedding rows for one table.

        Returns ``(rows_scanned, rows_updated)``.
        """
        cur = self._execute(
            f"SELECT t.id, t.data FROM {table_name} t "
            f"WHERE {_acl_scope_sql('t')} AND t.embedding IS NULL "
            "ORDER BY t.updated_at DESC NULLS LAST, t.id LIMIT %s",
            (batch_limit,),
            commit=False,
        )
        rows = list(cur.fetchall())
        cur.close()
        if not rows:
            return 0, 0
        counts["scanned"] += len(rows)
        items: list[tuple[str, str]] = []
        for row_id, raw_data in rows:
            try:
                body = self._backfill_text_for_row(kind, raw_data)
            except Exception as exc:  # noqa: BLE001 - skip malformed row safely
                logger.debug("backfill text extraction failed for %s/%s: %s", kind, row_id, exc)
                counts["failed"] += 1
                continue
            if body:
                items.append((str(row_id), body))
        if not items:
            return len(rows), 0
        vectors = self._embed_backfill_items(items)
        counts["failed"] += len(items) - len(vectors)
        if not vectors:
            return len(rows), 0
        vector_schema = self._detect_vector_schema()
        vec_cast = f"{_quote_pg_ident(vector_schema)}.vector" if vector_schema else "vector"
        updated = 0
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, wcur):
            for row_id, vec_lit in vectors.items():
                wcur.execute(
                    f"UPDATE {table_name} SET embedding = %s::{vec_cast} "
                    f"WHERE {_acl_scope_sql(table_name)} "
                    "AND id = %s AND embedding IS NULL",
                    (vec_lit, row_id),
                )
                if getattr(wcur, "rowcount", 0) > 0:
                    updated += 1
        counts["updated"] += updated
        counts[count_key] += updated
        return len(rows), updated

    def backfill_missing_embeddings(self, limit: int = 100) -> dict[str, int]:
        """Re-embed ACL-visible rows whose ``embedding IS NULL`` (e.g., post-inbound sync).

        Updates ONLY the ``embedding`` column without enabling local sync
        capture, so backfilling inbound-synced rows never triggers echo outbox
        events. Uses fair two-pass scheduling across Functions, Facts, and
        Preferences so un-embeddable rows in one table cannot starve others.
        """
        counts = {
            "scanned": 0,
            "updated": 0,
            "functions": 0,
            "facts": 0,
            "preferences": 0,
            "failed": 0,
        }
        if self._vector_dim <= 0 or self._embedder is None or limit <= 0:
            return counts
        context = self._authorization_context()
        remaining = int(limit)
        table_specs = (
            ("function", "functions", "memplex_functions"),
            ("fact", "facts", "memplex_facts"),
            ("preference", "preferences", "memplex_preferences"),
        )
        # Pass 1: fair share per table so empty/failing rows in one table never starve others.
        saturated: list[tuple[str, str, str]] = []
        for idx, (kind, count_key, table_name) in enumerate(table_specs):
            if remaining <= 0:
                break
            tables_left = len(table_specs) - idx
            share = max(1, (remaining + tables_left - 1) // tables_left)
            scanned, updated = self._backfill_table_batch(
                kind=kind,
                count_key=count_key,
                table_name=table_name,
                batch_limit=share,
                context=context,
                counts=counts,
            )
            remaining -= scanned
            if scanned == share and updated > 0:
                saturated.append((kind, count_key, table_name))
        # Pass 2: spend leftover budget on tables that hit their Pass 1 share and made progress.
        for kind, count_key, table_name in saturated:
            if remaining <= 0:
                break
            scanned, _updated = self._backfill_table_batch(
                kind=kind,
                count_key=count_key,
                table_name=table_name,
                batch_limit=remaining,
                context=context,
                counts=counts,
            )
            remaining -= scanned
        return counts

    def vector_search(self, text: str, top_k: int = 5) -> list[SearchResult]:
        """Hybrid search: tsvector/CJK full-text + native pgvector cosine.

        Functions, Facts, and (by default via ``MEMPLEX_PG_PREFERENCE_FUSION``)
        Preferences share bounded, ACL-scoped lexical (strict
        ``plainto_tsquery`` -> relaxed OR ``to_tsquery`` -> CJK bigram BM25)
        and native pgvector ANN legs (Migration 0008); Reciprocal Rank Fusion
        (RRF) merges both legs. Current-state authorization still belongs to
        the service/runtime before any candidate reaches model context.
        """
        if top_k <= 0:
            return []
        fetch_limit = top_k * 4 if trust_quota() >= 0 else top_k * 2
        include_prefs = pg_preference_fusion_enabled()
        tsv_rows = self._run_lexical_leg(text, fetch_limit, include_preferences=include_prefs)
        vec_rows, qvec = self._run_native_vector_leg(
            text, fetch_limit, include_preferences=include_prefs
        )
        # --- RRF merge + bounded forward supersession resolution ---
        base_hits = self._rrf_merge(tsv_rows, vec_rows, top_k)
        base_hits = self._append_superseded_targets(tsv_rows, vec_rows, base_hits, top_k=top_k)
        base_hits = self._fuse_optional_pg_legs(
            text, base_hits, qvec, top_k=top_k, include_prefs=include_prefs
        )
        fusion = paragraph_fusion_mode()
        if fusion == "off":
            return base_hits
        if fusion == "fallback":
            return base_hits if base_hits else self.search_paragraphs(text, top_k=top_k)
        return self._fuse_paragraph_hits(text, base_hits, top_k=top_k, mode=fusion)

    @staticmethod
    def _redirect_node_superseded(node: Any) -> tuple[bool, str | None]:
        """Return ``(is_non_live, next_target_id)`` for a typed node or paragraph."""
        if isinstance(node, dict):
            is_sup = bool(node.get("premise_superseded") or node.get("context_historical"))
            raw_next = node.get("superseded_by")
            return is_sup, (raw_next if isinstance(raw_next, str) and raw_next else None)
        ns = getattr(node, "namespace", None)
        raw_next = ns.get("superseded_by") if isinstance(ns, dict) else None
        is_non_live = bool(
            (isinstance(ns, dict) and ns.get("premise_superseded"))
            or getattr(node, "invalid_at", None)
        )
        return is_non_live, (raw_next if isinstance(raw_next, str) and raw_next else None)

    @staticmethod
    def _merge_superseded_score(
        bucket: dict[str, float], tid: str, score: float, *, combine_max: bool
    ) -> None:
        if combine_max:
            bucket[tid] = max(bucket.get(tid, 0.0), score)
        else:
            bucket[tid] = bucket.get(tid, 0.0) + score

    def _resolve_superseded_heads_pg(
        self,
        initial_scores: dict[str, float],
        *,
        combine_max: bool = False,
    ) -> dict[str, tuple[Any, float]]:
        """Follow bounded, cycle-safe multi-hop ``superseded_by`` chains (up to 8 hops)."""
        frontier: dict[str, float] = dict(initial_scores)
        superseded_visited: set[str] = set()
        resolved: dict[str, tuple[Any, float]] = {}
        for _ in range(8):
            pending: list[str] = []
            for tid, score in frontier.items():
                if tid in resolved:
                    node, prev_score = resolved[tid]
                    merged_score = (
                        max(prev_score, score) if combine_max else prev_score + score
                    )
                    resolved[tid] = (node, merged_score)
                elif tid not in superseded_visited:
                    pending.append(tid)
            if not pending:
                break
            try:
                loaded = self.read_context_nodes(pending)
            except Exception as exc:  # noqa: BLE001 - best-effort forward resolution
                logger.debug("pg superseded target resolution failed: %s", exc)
                break
            next_frontier: dict[str, float] = {}
            for tid in pending:
                node = loaded.get(tid)
                if node is None:
                    superseded_visited.add(tid)
                    continue
                score = frontier[tid]
                is_sup, next_id = self._redirect_node_superseded(node)
                if not is_sup:
                    prev = resolved.get(tid)
                    if prev is None:
                        resolved[tid] = (node, score)
                    else:
                        merged_score = (
                            max(prev[1], score) if combine_max else prev[1] + score
                        )
                        resolved[tid] = (node, merged_score)
                else:
                    superseded_visited.add(tid)
                    if next_id and next_id not in superseded_visited:
                        self._merge_superseded_score(
                            next_frontier, next_id, score, combine_max=combine_max
                        )
            frontier = next_frontier
        return resolved

    def _merge_bm25_with_superseded_targets(
        self,
        live_hits: list[SearchResult],
        target_scores: dict[str, float],
        top_k: int,
    ) -> list[SearchResult]:
        """Forward BM25 superseded targets to live heads and merge with live hits."""
        by_id: dict[str, SearchResult] = {}
        for hit in live_hits:
            existing = by_id.get(hit.func_id)
            if existing is None or hit.relevance_score > existing.relevance_score:
                by_id[hit.func_id] = hit
        if target_scores:
            resolved = self._resolve_superseded_heads_pg(target_scores, combine_max=True)
            for tid, (node, score) in resolved.items():
                redirected = self._search_result_from_redirect(tid, node, score)
                if redirected is None:
                    continue
                existing = by_id.get(redirected.func_id)
                if existing is None or redirected.relevance_score > existing.relevance_score:
                    by_id[redirected.func_id] = redirected
        merged = sorted(by_id.values(), key=lambda r: (-r.relevance_score, r.func_id))
        return enforce_trust_quota(apply_trust_penalty(merged), top_k)[:top_k]

    def _embed_typed_texts(
        self, items: list[tuple[str, str]], *, expected_dim: int = 0
    ) -> dict[str, list[float]]:
        """Embed typed node projections with a thread-safe bounded content cache."""
        embedder = self._embedder
        if embedder is None or not items:
            return {}
        vectors: dict[str, list[float]] = {}
        misses: list[tuple[str, str, tuple[str, str]]] = []
        with self._typed_vec_lock:
            for node_id, body in items:
                digest = sha256(body.encode("utf-8")).hexdigest()[:16]
                key = (node_id, digest)
                cached = self._typed_vec_cache.get(key)
                if cached is not None and (expected_dim <= 0 or len(cached) == expected_dim):
                    vectors[node_id] = cached
                else:
                    misses.append((node_id, body, key))
        if not misses:
            return vectors
        embed_batch = (
            getattr(embedder, "embed_documents", None)
            or (
                getattr(embedder, "embed_batch", None)
                if getattr(embedder, "is_dense", False)
                else None
            )
            or getattr(embedder, "encode_query_batch", None)
            or getattr(embedder, "embed_query_batch", None)
        )
        embed_doc = (
            getattr(embedder, "embed_document", None)
            or (
                getattr(embedder, "embed", None)
                if getattr(embedder, "is_dense", False)
                else None
            )
            or getattr(embedder, "embed_query", None)
        )
        raw_vecs: list[list[float]] = []
        if callable(embed_batch):
            raw_vecs = [list(v) for v in embed_batch([body for _, body, _ in misses])]
        else:
            embed_fn = embed_doc if callable(embed_doc) else embedder.embed
            raw_vecs = [list(embed_fn(body)) for _, body, _ in misses]
        with self._typed_vec_lock:
            for (node_id, _body, key), vec in zip(misses, raw_vecs, strict=False):
                if not vec:
                    continue
                vectors[node_id] = vec
                self._typed_vec_cache[key] = vec
            if len(self._typed_vec_cache) > _TYPED_VEC_CACHE_MAX:
                overflow = len(self._typed_vec_cache) - _TYPED_VEC_CACHE_MAX
                for old_key in list(self._typed_vec_cache)[:overflow]:
                    self._typed_vec_cache.pop(old_key, None)
        return vectors

    def _collect_typed_dense_rows(
        self, *, top_k: int, include_preferences: bool
    ) -> list[tuple[str, Any, dict[str, Any], str]]:
        """Load bounded scoped Facts (and optionally Preferences) for dense scoring."""
        row_cap = max(200, top_k * 25)
        entries: list[tuple[str, Any, dict[str, Any], str]] = []
        tables: tuple[tuple[str, str], ...] = (
            (("memplex_facts", "fact"), ("memplex_preferences", "preference"))
            if include_preferences
            else (("memplex_facts", "fact"),)
        )
        for table, kind in tables:
            shadow_guard = (
                f"AND NOT EXISTS (SELECT 1 FROM memplex_functions shadow "
                f"WHERE shadow.id = {table}.id AND {_acl_scope_sql('shadow')}) "
                if kind == "fact"
                else ""
            )
            cur = self._execute(
                f"SELECT id, data FROM {table} "
                f"WHERE {_acl_scope_sql(table)} "
                f"{shadow_guard}"
                "ORDER BY updated_at DESC NULLS LAST, id LIMIT %s",
                (row_cap,),
                commit=False,
            )
            rows = cur.fetchall()
            cur.close()
            for row_id, raw_data in rows:
                if not isinstance(row_id, str) or not row_id:
                    continue
                data = raw_data if isinstance(raw_data, dict) else json.loads(raw_data)
                if not isinstance(data, dict):
                    continue
                is_sup = is_premise_superseded_data(data)
                ns = data.get("namespace")
                sup_by = ns.get("superseded_by") if isinstance(ns, dict) else None
                if is_sup and not (isinstance(sup_by, str) and sup_by):
                    continue
                try:
                    node: Any = Fact.from_dict(data) if kind == "fact" else Preference.from_dict(data)
                except (TypeError, ValueError):
                    continue
                body = _fact_search_text(node) if kind == "fact" else _preference_search_text(node)
                if body:
                    entries.append((row_id, node, data, body))
        return entries

    def _typed_dense_hits(
        self,
        text: str,
        qvec: Sequence[float] | None,
        *,
        top_k: int,
        include_preferences: bool,
    ) -> list[SearchResult]:
        """Bounded cached cosine search over scoped Facts (and optional Preferences)."""
        if self._embedder is None or top_k <= 0 or not text.strip():
            return []
        try:
            query_vec = qvec
            if not query_vec:
                embed_query = getattr(self._embedder, "embed_query", None)
                query_vec = (
                    embed_query(text) if callable(embed_query) else self._embedder.embed(text)
                )
            if not query_vec:
                return []
            entries = self._collect_typed_dense_rows(
                top_k=top_k, include_preferences=include_preferences
            )
            if not entries:
                return []
            vectors = self._embed_typed_texts(
                [(rid, body) for rid, _, _, body in entries],
                expected_dim=len(query_vec),
            )
        except Exception as exc:  # noqa: BLE001 - logged degradation path
            logger.debug("pg typed dense leg failed: %s", exc)
            return []

        scored: list[tuple[float, str, Any, dict[str, Any], str]] = []
        superseded_count = 0
        for row_id, node, data, body in entries:
            vec = vectors.get(row_id)
            if vec is None:
                continue
            sim = _cosine_similarity(query_vec, vec)
            if sim > 0.0:
                if is_premise_superseded_data(data):
                    superseded_count += 1
                scored.append((sim, row_id, node, data, body))
        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], item[1]))
        search_k = (
            min(len(scored), top_k + min(superseded_count, max(top_k * 4, 32)))
            if superseded_count > 0
            else min(len(scored), top_k * 2)
        )
        live_hits: list[SearchResult] = []
        target_scores: dict[str, float] = {}
        for sim, row_id, node, data, body in scored[:search_k]:
            if is_premise_superseded_data(data):
                ns = data.get("namespace")
                sup_by = ns.get("superseded_by") if isinstance(ns, dict) else None
                if isinstance(sup_by, str) and sup_by:
                    target_scores[sup_by] = max(target_scores.get(sup_by, 0.0), sim)
                continue
            live_hits.append(
                SearchResult(
                    func_id=row_id,
                    name=getattr(node, "name", "") or body[:50],
                    domain=getattr(node, "domain", "") or "",
                    relevance_score=sim,
                    summary=body,
                    source_type=getattr(node, "source_type", SourceType.WIKI),
                    trust_tier=safe_trust_tier(data),
                    created_at=getattr(node, "created_at", None),
                    updated_at=getattr(node, "updated_at", None),
                    origin=getattr(node, "origin_session", "") or "",
                )
            )
        return self._merge_bm25_with_superseded_targets(live_hits, target_scores, top_k)

    def _fuse_optional_pg_legs(
        self,
        text: str,
        base_hits: list[SearchResult],
        qvec: Sequence[float] | None,
        *,
        top_k: int,
        include_prefs: bool | None = None,
        k: int = 60,
    ) -> list[SearchResult]:
        """Fuse fallback in-process typed dense leg when pgvector is disabled (dim=0)."""
        prefs_on = pg_preference_fusion_enabled() if include_prefs is None else include_prefs
        # Native pgvector (dim > 0) already scores Functions, Facts, and
        # Preferences in SQL via Migration 0008; keep the bounded in-process
        # dense fallback only when pgvector is disabled (dim == 0).
        include_dense = (
            self._vector_dim <= 0
            and pg_typed_dense_enabled()
            and self._embedder is not None
        )
        if not include_dense:
            return base_hits
        dense_hits = self._typed_dense_hits(
            text, qvec, top_k=top_k, include_preferences=prefs_on
        )
        if not dense_hits:
            return base_hits
        scores: dict[str, float] = {}
        by_id: dict[str, SearchResult] = {}
        for leg in (base_hits, dense_hits):
            for rank, hit in enumerate(leg):
                scores[hit.func_id] = scores.get(hit.func_id, 0.0) + 1.0 / (k + rank + 1)
                # Preserve Function/Fact precedence from base_hits on cross-table ID collisions.
                by_id.setdefault(hit.func_id, hit)
        merged: list[SearchResult] = []
        for fid in sorted(scores, key=lambda item: (-scores[item], item)):
            hit = by_id[fid]
            merged.append(
                SearchResult(
                    func_id=hit.func_id,
                    name=hit.name,
                    domain=hit.domain,
                    relevance_score=scores[fid],
                    summary=hit.summary,
                    source_type=hit.source_type,
                    trust_tier=hit.trust_tier,
                    created_at=hit.created_at,
                    updated_at=hit.updated_at,
                    origin=hit.origin,
                )
            )
        return enforce_trust_quota(apply_trust_penalty(merged), top_k)[:top_k]

    def _search_result_from_redirect(
        self, tid: str, node: Any, score: float
    ) -> SearchResult | None:
        if isinstance(node, dict):
            raw_text = node.get("raw_text")
            if not isinstance(raw_text, str) or not raw_text:
                return None
            return SearchResult(
                func_id=str(node.get("id") or tid),
                name=raw_text[:50],
                domain="",
                relevance_score=score,
                summary=raw_text,
                source_type=SourceType.WIKI,
                trust_tier=safe_trust_tier(node),
                created_at=node.get("created_at"),
                updated_at=node.get("created_at"),
                origin=str(node.get("origin_session") or ""),
            )
        summary = self._node_summary_for_redirect(node)
        return SearchResult(
            func_id=str(getattr(node, "id", tid)),
            name=str(getattr(node, "name", "") or summary[:50]),
            domain=str(getattr(node, "domain", "") or ""),
            relevance_score=score,
            summary=summary,
            source_type=getattr(node, "source_type", SourceType.WIKI),
            trust_tier=int(getattr(node, "trust_tier", 3)),
            created_at=getattr(node, "created_at", None),
            updated_at=getattr(node, "updated_at", None),
            origin=str(getattr(node, "origin_session", "") or ""),
        )

    def _append_superseded_targets(
        self,
        tsv_rows: Any,
        vec_rows: Any,
        base_hits: list[SearchResult],
        *,
        top_k: int,
        k: int = 60,
    ) -> list[SearchResult]:
        """Forward superseded PG hits carrying ``superseded_by`` to live scoped heads."""
        target_scores: dict[str, float] = {}
        for rows in (tsv_rows, vec_rows):
            for rank, row in enumerate(rows):
                data = row[1] if isinstance(row[1], dict) else json.loads(row[1])
                if not is_premise_superseded_data(data):
                    continue
                ns = data.get("namespace") if isinstance(data, dict) else None
                target_id = ns.get("superseded_by") if isinstance(ns, dict) else None
                if isinstance(target_id, str) and target_id:
                    target_scores[target_id] = target_scores.get(target_id, 0.0) + 1.0 / (k + rank + 1)
        if not target_scores:
            return base_hits
        resolved = self._resolve_superseded_heads_pg(target_scores)
        forwarded: list[SearchResult] = []
        for tid, (node, score) in resolved.items():
            hit = self._search_result_from_redirect(tid, node, score)
            if hit is not None:
                forwarded.append(hit)
        if not forwarded:
            return base_hits
        # base_hits already passed apply_trust_penalty inside _rrf_merge; only
        # penalize forwarded heads so tier<=2 base hits are not double-penalized,
        # while allowing a stronger forwarded score to promote an existing head.
        penalized_forwarded = apply_trust_penalty(forwarded)
        by_id: dict[str, SearchResult] = {r.func_id: r for r in base_hits}
        changed = False
        for hit in penalized_forwarded:
            existing = by_id.get(hit.func_id)
            if existing is None or hit.relevance_score > existing.relevance_score:
                by_id[hit.func_id] = hit
                changed = True
        if not changed:
            return base_hits
        merged = sorted(by_id.values(), key=lambda r: (-r.relevance_score, r.func_id))
        return enforce_trust_quota(merged, top_k)[:top_k]

    @staticmethod
    def _node_summary_for_redirect(node: Any) -> str:
        if isinstance(node, Fact):
            return " ".join(p for p in (node.subject, node.predicate, node.object_) if p) or (node.name or "")
        if isinstance(node, Preference):
            body = node.preference or ""
            if node.name and not body.startswith(node.name):
                return f"{node.name} {body}".strip()
            return body or (node.name or "")
        if isinstance(node, Function):
            parts = [node.name, node.domain or ""]
            for field in (node.trigger, node.action, node.benefit):
                for fv in field:
                    if getattr(fv, "status", "active") == "active" and getattr(fv, "desc", ""):
                        parts.append(fv.desc)
            return " ".join(p for p in parts if p)
        return getattr(node, "name", "") or ""

    def _fuse_paragraph_hits(
        self,
        text: str,
        base_hits: list[SearchResult],
        *,
        top_k: int,
        mode: str,
        k: int = 60,
    ) -> list[SearchResult]:
        para_hits = self.search_paragraphs(text, top_k=top_k)
        if not para_hits:
            return base_hits
        by_id: dict[str, SearchResult] = {}
        if mode == "primary":
            for hit in (*para_hits, *base_hits):
                by_id.setdefault(hit.func_id, hit)
            return enforce_trust_quota(list(by_id.values()), top_k)[:top_k]
        # Mixed mode fuses RRF-scaled base_hits and BM25-scaled para_hits on
        # a shared reciprocal-rank scale so weak BM25 scores (~0.3) cannot
        # unconditionally outrank rank-1 Function/Fact RRF hits (~0.016).
        scores: dict[str, float] = {}
        for leg in (base_hits, para_hits):
            for rank, hit in enumerate(leg):
                scores[hit.func_id] = scores.get(hit.func_id, 0.0) + 1.0 / (k + rank + 1)
                by_id.setdefault(hit.func_id, hit)
        combined = [
            SearchResult(
                func_id=by_id[fid].func_id,
                name=by_id[fid].name,
                domain=by_id[fid].domain,
                relevance_score=scores[fid],
                summary=by_id[fid].summary,
                source_type=by_id[fid].source_type,
                trust_tier=by_id[fid].trust_tier,
                created_at=by_id[fid].created_at,
                updated_at=by_id[fid].updated_at,
                origin=by_id[fid].origin,
            )
            for fid in sorted(scores, key=lambda item: (-scores[item], item))
        ]
        return enforce_trust_quota(apply_trust_penalty(combined), top_k)[:top_k]

    def search_preferences(self, text: str, top_k: int = 5) -> list[SearchResult]:
        """Bounded BM25 search over scoped Preference nodes (mirrors Lite parity)."""
        if top_k <= 0 or not text.strip():
            return []
        cur = self._execute(
            "SELECT id, data, updated_at FROM memplex_preferences "
            f"WHERE {_acl_scope_sql()} "
            "ORDER BY updated_at DESC NULLS LAST, id LIMIT %s",
            (max(200, top_k * 25),),
            commit=False,
        )
        rows = cur.fetchall()
        cur.close()
        candidates: dict[str, tuple[Preference, dict[str, Any]]] = {}
        superseded_count = 0
        for row_id, raw_data, *_rest in rows:
            if not isinstance(row_id, str) or not row_id:
                continue
            data = raw_data if isinstance(raw_data, dict) else json.loads(raw_data)
            if is_premise_superseded_data(data):
                ns = data.get("namespace")
                sup_by = ns.get("superseded_by") if isinstance(ns, dict) else None
                if not (isinstance(sup_by, str) and sup_by):
                    continue
                superseded_count += 1
            try:
                pref = Preference.from_dict(data)
            except (TypeError, ValueError):
                continue
            candidates[row_id] = (pref, data)
        if not candidates:
            return []
        search_k = (
            min(len(candidates), top_k + min(superseded_count, max(top_k * 4, 32)))
            if superseded_count > 0
            else top_k
        )
        ranked = local_bm25_search(
            text=text,
            functions=cast(dict[str, Function], candidates),
            text_factory=lambda item: _preference_search_text(
                cast(tuple[Preference, dict[str, Any]], item)[0]
            ),
            top_k=search_k,
        )
        live_hits: list[SearchResult] = []
        target_scores: dict[str, float] = {}
        for raw_item, body_text, score in ranked:
            pref, data = cast(tuple[Preference, dict[str, Any]], raw_item)
            relevance = score / (score + 1.0)
            if is_premise_superseded_data(data):
                ns = data.get("namespace")
                sup_by = ns.get("superseded_by") if isinstance(ns, dict) else None
                if isinstance(sup_by, str) and sup_by:
                    target_scores[sup_by] = max(target_scores.get(sup_by, 0.0), relevance)
                continue
            live_hits.append(
                SearchResult(
                    func_id=pref.id or "",
                    name=pref.name or body_text[:50],
                    domain=pref.domain or "",
                    relevance_score=relevance,
                    summary=body_text,
                    source_type=pref.source_type,
                    trust_tier=safe_trust_tier(data),
                    created_at=pref.created_at,
                    updated_at=pref.updated_at,
                    origin=pref.origin_session or "",
                )
            )
        return self._merge_bm25_with_superseded_targets(live_hits, target_scores, top_k)

    def search_paragraphs(self, text: str, top_k: int = 10) -> list[SearchResult]:
        """Bounded BM25 search over visible non-historical paragraphs (forwarding ``superseded_by``)."""
        if top_k <= 0 or not text.strip():
            return []
        cur = self._execute(
            "SELECT id, data, updated_at, visibility FROM memplex_paragraphs "
            f"WHERE {_acl_scope_sql('memplex_paragraphs')} "
            f"AND NOT ({_paragraph_historical_sql()}) "
            "ORDER BY updated_at DESC NULLS LAST, id LIMIT %s",
            (max(200, top_k * 25),),
            commit=False,
        )
        rows = cur.fetchall()
        cur.close()
        pool: dict[str, dict[str, Any]] = {}
        demoted_count = 0
        for record in rows:
            parsed = self._decode_paragraph_listing_row(record)
            if (
                parsed is None
                or not isinstance(parsed.get("raw_text"), str)
                or not parsed["raw_text"].strip()
            ):
                continue
            if parsed.get("premise_superseded"):
                sup_by = parsed.get("superseded_by")
                if not (isinstance(sup_by, str) and sup_by):
                    continue
                demoted_count += 1
            elif parsed.get("consolidated_into"):
                demoted_count += 1
            pool[parsed["id"]] = parsed
        if not pool:
            return []
        search_k = (
            min(len(pool), top_k + min(demoted_count, max(top_k * 4, 32)))
            if demoted_count > 0
            else top_k
        )
        ranked = local_bm25_search(
            text=text,
            functions=cast(dict[str, Function], pool),
            text_factory=lambda row: cast(dict[str, Any], row)["raw_text"],
            top_k=search_k,
        )
        live_hits: list[SearchResult] = []
        target_scores: dict[str, float] = {}
        for raw_row, _para_text, score in ranked:
            para = cast(dict[str, Any], raw_row)
            relevance = score / (score + 1.0)
            if para.get("consolidated_into"):
                relevance *= 0.5
            if para.get("premise_superseded"):
                sup_by = para.get("superseded_by")
                if isinstance(sup_by, str) and sup_by:
                    target_scores[sup_by] = max(target_scores.get(sup_by, 0.0), relevance)
                continue
            live_hits.append(
                SearchResult(
                    func_id=para["id"],
                    name=para["raw_text"][:50],
                    domain="",
                    relevance_score=relevance,
                    summary=para["raw_text"],
                    source_type=SourceType.WIKI,
                    created_at=para.get("created_at"),
                    updated_at=para.get("created_at"),
                    origin="",
                    trust_tier=int(para.get("trust_tier", 3)),
                )
            )
        return self._merge_bm25_with_superseded_targets(live_hits, target_scores, top_k)

    @staticmethod
    def _rrf_merge(tsv_rows: Any, vec_rows: Any, top_k: Any, k: int = 60) -> list[SearchResult]:
        """Reciprocal Rank Fusion of the two result legs."""
        if top_k <= 0:
            return []
        scores: dict = {}
        meta: dict = {}
        for rank, row in enumerate(tsv_rows):
            fid = row[0]
            scores[fid] = scores.get(fid, 0.0) + 1.0 / (k + rank + 1)
            meta[fid] = (row[1], row[3] if len(row) > 3 else None)
        for rank, row in enumerate(vec_rows):
            fid = row[0]
            scores[fid] = scores.get(fid, 0.0) + 1.0 / (k + rank + 1)
            if fid not in meta:
                meta[fid] = (row[1], row[3] if len(row) > 3 else "function")
        ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        results: list[SearchResult] = []
        for fid, score in ordered:
            data, row_kind = meta[fid]
            data = data if isinstance(data, dict) else json.loads(data)
            if is_premise_superseded_data(data):
                continue
            resolved_kind = row_kind or data.get("memory_type")
            if resolved_kind == "fact":
                result = _fact_search_result(fid, data, score)
                if result is None:
                    continue
            elif resolved_kind == "preference":
                result = _preference_search_result(fid, data, score)
                if result is None:
                    continue
            else:
                result = SearchResult(
                    func_id=fid,
                    name=data.get("name", ""),
                    domain=data.get("domain", ""),
                    relevance_score=score,
                    summary=data.get("trigger_text", "") or data.get("name", ""),
                    trust_tier=safe_trust_tier(data),
                )
            results.append(result)
        return enforce_trust_quota(apply_trust_penalty(results), top_k)[:top_k]

    def fts_search(self, text: str, top_k: int = 10) -> list[SearchResult]:
        return self.vector_search(text, top_k=top_k)

    def filter(self, filters: SearchFilters) -> list[Function]:
        """Structured filter over stored Functions.

        All SearchFilters fields are pushed into SQL as JSONB predicates
        (previously only ``owner`` was honoured, silently ignoring the
        rest). Mirrors the lite backend's ``_matches_filter``.
        """
        clauses: list[str] = []
        params: list[Any] = []
        if filters.domain:
            clauses.append("data->>'domain' = ANY(%s)")
            params.append(list(filters.domain))
        if filters.source_type:
            clauses.append("data->>'source_type' = ANY(%s)")
            params.append(
                [
                    st.value if isinstance(st, SourceType) else st
                    for st in filters.source_type
                ]
            )
        if filters.confidence_min is not None:
            clauses.append("(data->>'confidence')::float >= %s")
            params.append(filters.confidence_min)
        if filters.updated_after is not None:
            clauses.append("data->>'updated_at' >= %s")
            params.append(_iso(filters.updated_after))
        if filters.updated_before is not None:
            clauses.append("data->>'updated_at' <= %s")
            params.append(_iso(filters.updated_before))
        if filters.needs_review is not None:
            clauses.append("(data->>'needs_review')::boolean = %s")
            params.append(filters.needs_review)
        if filters.owner is not None:
            clauses.append("data->>'owner' = %s")
            params.append(filters.owner)
        sql = (
            "SELECT f.data FROM memplex_functions f "
            "JOIN (SELECT current_setting('memplex.tenant_id', true) AS tenant_id) scope "
            f"ON {_acl_scope_sql('f')}"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        cur = self._execute(sql, tuple(params), commit=False)
        funcs = []
        for row in cur.fetchall():
            data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            funcs.append(_func_from_json(data))
        cur.close()
        return funcs

    def get(self, func_id: str) -> Function | None:
        cur = self._execute(
            f"SELECT data FROM memplex_functions WHERE {_acl_scope_sql()} AND id = %s",
            (func_id,),
            commit=False,
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None
        data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
        return _func_from_json(data)

    def _read_context_paragraph(self, para_id: str) -> dict[str, Any] | None:
        """Read a coherent raw body and its actual SQL identity for context.

        ``get_paragraph`` intentionally retains its payload-only CRUD shape.
        This committed projection reads body and ACL columns together, and
        never promotes payload claims or the caller's identity to row proof.
        Linked evidence stays available to lineage checks; a SQL-derived
        historical flag prevents explicitly edited sources becoming current
        model context, including cached raw IDs from another process.
        """
        context = self._authorization_context()
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            cur.execute(_context_paragraph_select() + " AND id = %s", (para_id,))
            return _context_paragraph_node(cur.fetchone(), para_id)

    @staticmethod
    def _session_paragraph_ids(cur: Any, text: str, limit: int) -> list[str]:
        """Bound body reads. Larger scopes nominate evidence through the Function GIN index."""
        cap = min(1024, max(128, limit * 24))
        cur.execute(f"SELECT p.id FROM memplex_paragraphs p WHERE {_acl_scope_sql('p')} ORDER BY p.id LIMIT %s",
                    (cap + 1,))
        visible = [row[0] for row in cur.fetchall()]
        if len(visible) <= cap:
            return visible
        from memplex.retrieval.session_evidence import collection_subject, conversation_subject

        # PostgreSQL's simple dictionary indexes the possessive suffix as a
        # token. An OR search for that suffix would nominate unrelated rows.
        text = re.sub(r"(?<=\w)['’]s\b", "", text, flags=re.IGNORECASE)
        topic = collection_subject(text) or conversation_subject(text)
        words = list(dict.fromkeys(re.findall(r"[^\W_]+", topic)))[:64]
        if not words:
            return []
        cur.execute(
            f"""WITH query AS (SELECT to_tsquery('simple', %s) AS terms),
            matching AS (
                SELECT f.data->'source_paragraphs' AS refs, ts_rank(f.search_tsv, query.terms) AS score
                FROM memplex_functions f CROSS JOIN query WHERE {_acl_scope_sql('f')}
                AND f.search_tsv @@ query.terms AND jsonb_typeof(f.data->'source_paragraphs') = 'array'
                ORDER BY score DESC, f.id LIMIT %s
            )
            SELECT ref.id FROM matching CROSS JOIN LATERAL jsonb_array_elements_text(matching.refs) ref(id)
            GROUP BY ref.id ORDER BY max(matching.score) DESC, ref.id LIMIT %s""",
            (" | ".join(words), cap, cap),
        )
        anchors = [row[0] for row in cur.fetchall()]
        if not anchors:
            return []
        # Use the same grouping rule for the seeds and their neighbours. A
        # legacy row without a host session or document expands only to itself.
        group_key = """CASE WHEN {row}.source_session NOT IN ('', %s) THEN ''
                       WHEN {row}.data->>'capture_document_id' ~ '^[0-9a-f]{{64}}$'
                       THEN 'doc:' || ({row}.data->>'capture_document_id')
                       ELSE 'id:' || {row}.id END"""
        # Give each nominated source room for both its strongest lexical
        # matches and its opening turns. Otherwise a full page of keyword
        # matches can push out every adjacent answer or speaker marker.
        cur.execute(
            f"""WITH sources AS (
                SELECT a.tenant_id, a.workspace, a.owner_subject, a.source_agent, a.source_session,
                       {group_key.format(row="a")} AS doc, min(seed.pos) AS source_rank
                FROM unnest(%s::text[]) WITH ORDINALITY seed(id, pos)
                JOIN memplex_paragraphs a ON a.id = seed.id WHERE {_acl_scope_sql('a')}
                GROUP BY a.tenant_id, a.workspace, a.owner_subject, a.source_agent, a.source_session, doc
                ORDER BY source_rank LIMIT %s
            ), passages AS (
                SELECT p.id, s.source_rank,
                    row_number() OVER (PARTITION BY s.source_rank ORDER BY p.id) AS read_pos,
                    row_number() OVER (PARTITION BY s.source_rank
                        ORDER BY array_position(%s::text[], p.id) NULLS LAST, p.id) AS match_pos
                FROM sources s JOIN memplex_paragraphs p ON
                    (p.tenant_id, p.workspace, p.owner_subject, p.source_agent, p.source_session) =
                    (s.tenant_id, s.workspace, s.owner_subject, s.source_agent, s.source_session)
                    AND {group_key.format(row="p")} = s.doc WHERE {_acl_scope_sql('p')}
            )
            SELECT id FROM passages ORDER BY least(read_pos * 2 - 1, match_pos * 2), source_rank, id LIMIT %s""",
            (LOCAL_DEVELOPMENT_SUBJECT_ID, anchors, max(4, limit * 2), anchors, LOCAL_DEVELOPMENT_SUBJECT_ID, cap),
        )
        return [row[0] for row in cur.fetchall()]

    def search_session_evidence(
        self, text: str, top_k: int, eligible: Callable[[dict[str, Any]], bool], *, conversations_only: bool = False,
    ) -> list[SearchResult]:
        from memplex.retrieval.session_evidence import rank_session_passages

        if (top_k < 1 or os.getenv("MEMPLEX_RAW_PARAGRAPH_LAYER", "1") == "0"
                or os.getenv("MEMPLEX_PARAGRAPH_FUSION") == "off"):
            return []
        context = self._authorization_context()
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            ids = self._session_paragraph_ids(cur, text, top_k)
            if not ids:
                return []
            cur.execute(_context_paragraph_select() + " AND id = ANY(%s) ORDER BY id", (ids,))
            rows = [_context_paragraph_node(record) for record in cur.fetchall()]
        passages = []
        for row in rows:
            if (
                row is None
                or row.get("premise_superseded")
                or not isinstance(row.get("raw_text"), str)
                or not eligible(row)
            ):
                continue
            # The capture digest is a grouping hint within SQL-proven identity.
            # Undated legacy rows without a host session are separate sources.
            row.pop("created_at", None)
            digest = row.get("capture_document_id")
            if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
                row["provenance"]["source_document_id"] = digest
            passages.append(row)
        return rank_session_passages(
            text,
            passages,
            top_k,
            conversations_only=conversations_only,
            embedder=self._embedder,
        )

    def read_context_nodes(
        self, memory_ids: Sequence[str]
    ) -> dict[str, MemoryNode | dict[str, Any]]:
        """Read current candidates in one scoped statement and snapshot.

        Apply the same ACL per table and preserve the individual getters'
        precedence when the same ID exists in more than one table.
        """
        context = self._authorization_context()
        ids = list(dict.fromkeys(memory_ids))
        if not ids:
            return {}
        readers = (
            ("memplex_functions", _func_from_json),
            ("memplex_facts", Fact.from_dict),
            ("memplex_preferences", Preference.from_dict),
            ("memplex_observations", Observation.from_dict),
        )
        requested = "id IN (SELECT id FROM requested)"
        typed = " UNION ALL ".join(
            f"SELECT id, data, {kind} AS kind FROM {table} WHERE {requested} AND {_acl_scope_sql()}"
            for kind, (table, _) in enumerate(readers)
        )
        with self._pool_manager.transaction(self._bind_transaction_scope, context) as (_, cur):
            cur.execute(
                f"""WITH requested AS (SELECT unnest(%s::text[]) AS id),
                         typed AS ({typed}),
                         raw AS ({_context_paragraph_select()} AND {requested})
                    SELECT id, data, kind, NULL::text, NULL::text, NULL::text,
                           NULL::text, NULL::text, NULL::text, NULL::boolean FROM typed
                    UNION ALL
                    SELECT id, data, {len(readers)}, tenant_id, owner_subject, workspace,
                           visibility, source_agent, source_session, context_historical FROM raw
                    ORDER BY kind""",
                (ids,),
            )
            rows = cur.fetchall()
        nodes: dict[str, MemoryNode | dict[str, Any]] = {}
        for memory_id, payload, kind, *scope in rows:
            if memory_id in nodes:
                continue
            if kind == len(readers):
                paragraph = _context_paragraph_node((memory_id, payload, *scope), memory_id)
                if paragraph is not None:
                    nodes[memory_id] = paragraph
            else:
                data = payload if isinstance(payload, dict) else json.loads(payload)
                nodes[memory_id] = readers[kind][1](data)
        return {memory_id: nodes[memory_id] for memory_id in ids if memory_id in nodes}

    def get_neighbors(
        self,
        func_id: str,
        edge_types: list[str] | None = None,
        max_hops: int = 1,
        limit: int | None = None,
    ) -> list[Function]:
        """Bidirectional BFS over the edge table, matching lite semantics:
        honours *max_hops* depth, optional *edge_types* restriction, and
        traverses edges in both directions. A per-path cycle guard keeps
        the recursive CTE from looping on cyclic graphs."""
        if max_hops < 1 or (limit is not None and limit <= 0):
            return []
        if limit is not None and max_hops == 1:
            return self._get_neighbors_one_hop_limited(
                func_id,
                edge_types=edge_types,
                limit=limit,
            )
        type_clause = "AND e.edge_type = ANY(%s)" if edge_types else ""
        result_limit = "LIMIT %s" if limit is not None else ""
        sql = f"""
            WITH RECURSIVE hop(id, depth, path) AS (
                SELECT CASE WHEN e.source = %s THEN e.target ELSE e.source END,
                       1,
                       ARRAY[e.source::text, e.target::text]
                FROM memplex_edges e
                WHERE {_acl_scope_sql('e')}
                  AND (e.source = %s OR e.target = %s) {type_clause}
                UNION
                SELECT CASE WHEN e.source = h.id THEN e.target ELSE e.source END,
                       h.depth + 1,
                       h.path || (CASE WHEN e.source = h.id THEN e.target ELSE e.source END)::text
                FROM memplex_edges e
                JOIN hop h ON (e.source = h.id OR e.target = h.id)
                WHERE {_acl_scope_sql('e')}
                  AND h.depth < %s
                  AND NOT (CASE WHEN e.source = h.id THEN e.target ELSE e.source END) = ANY(h.path)
                  {type_clause}
            )
            SELECT DISTINCT f.data FROM memplex_functions f
            JOIN hop ON f.id = hop.id
            WHERE {_acl_scope_sql('f')}
            {result_limit}
        """
        params: list[Any] = [func_id, func_id, func_id]
        if edge_types:
            params.append(list(edge_types))
        params.append(max_hops)
        if edge_types:
            params.append(list(edge_types))
        if limit is not None:
            params.append(limit)
        cur = self._execute(sql, tuple(params), commit=False)
        funcs = []
        for row in cur.fetchall():
            data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            funcs.append(_func_from_json(data))
        cur.close()
        return funcs

    def _get_neighbors_one_hop_limited(
        self,
        func_id: str,
        *,
        edge_types: list[str] | None,
        limit: int,
    ) -> list[Function]:
        """Fetch at most ``limit`` one-hop edge candidates before joining nodes."""

        type_clause = "AND edge_type = ANY(%s)" if edge_types else ""
        sql = f"""
            WITH bounded_neighbors AS (
                SELECT neighbor_id
                FROM (
                    SELECT target AS neighbor_id
                    FROM memplex_edges
                    WHERE {_acl_scope_sql()}
                      AND source = %s {type_clause}
                    UNION ALL
                    SELECT source AS neighbor_id
                    FROM memplex_edges
                    WHERE {_acl_scope_sql()}
                      AND target = %s {type_clause}
                ) edge_candidates
                WHERE neighbor_id <> %s
                LIMIT %s
            )
            SELECT f.data
            FROM memplex_functions f
            JOIN bounded_neighbors ON f.id = bounded_neighbors.neighbor_id
            WHERE {_acl_scope_sql('f')}
        """
        params: list[Any] = [func_id]
        if edge_types:
            params.append(list(edge_types))
        params.append(func_id)
        if edge_types:
            params.append(list(edge_types))
        params.extend([func_id, limit])
        cur = self._execute(sql, tuple(params), commit=False)
        funcs: list[Function] = []
        seen: set[str] = set()
        for row in cur.fetchall():
            data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            func = _func_from_json(data)
            if func.id not in seen:
                funcs.append(func)
                seen.add(func.id)
        cur.close()
        return funcs

    def get_graph(self, func_ids: list[str] | None = None) -> GraphData:
        if func_ids is not None:
            cur = self._execute(
                "SELECT source, target, edge_type, weight, evidence, created_at "
                f"FROM memplex_edges WHERE {_acl_scope_sql()} "
                "AND (source = ANY(%s) OR target = ANY(%s))",
                (list(func_ids), list(func_ids)),
                commit=False,
            )
        else:
            cur = self._execute(
                "SELECT source, target, edge_type, weight, evidence, created_at "
                f"FROM memplex_edges WHERE {_acl_scope_sql()}",
                commit=False,
            )
        edges = []
        for row in cur.fetchall():
            evidence = row[4]
            if isinstance(evidence, str):
                try:
                    evidence = json.loads(evidence)
                except Exception:  # noqa: BLE001 - broad catch with explicit fallback handling
                    evidence = []
            edges.append(
                GraphEdge(
                    source=row[0],
                    target=row[1],
                    edge_type=row[2],
                    weight=float(row[3] or 1.0),
                    evidence=evidence or [],
                    created_at=row[5],
                )
            )
        cur.close()
        if func_ids is None:
            cur = self._execute(
                "SELECT data FROM memplex_functions "
                f"WHERE {_acl_scope_sql()} ORDER BY id",
                commit=False,
            )
        else:
            cur = self._execute(
                "SELECT data FROM memplex_functions "
                f"WHERE {_acl_scope_sql()} AND id = ANY(%s) ORDER BY id",
                (list(func_ids),),
                commit=False,
            )
        nodes = []
        for row in cur.fetchall():
            data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            nodes.append(_func_from_json(data))
        cur.close()
        return GraphData(nodes=nodes, edges=edges)

    def get_timeline(self, func_id: str, limit: int = 20) -> list[ChangelogEvent]:
        cur = self._execute(
            "SELECT func_id, ts, event_type, description, source, actor "
            f"FROM memplex_changelog WHERE {_acl_scope_sql()} AND func_id = %s "
            "ORDER BY ts DESC LIMIT %s",
            (func_id, limit),
            commit=False,
        )
        events = []
        for row in cur.fetchall():
            events.append(
                ChangelogEvent(
                    func_id=row[0],
                    timestamp=row[1],
                    event_type=row[2],
                    description=row[3],
                    source=row[4],
                    actor=row[5],
                )
            )
        cur.close()
        return events

    def count_functions(self) -> int:
        cur = self._execute(
            f"SELECT count(*) FROM memplex_functions WHERE {_acl_scope_sql()}",
            commit=False,
        )
        row = cur.fetchone()
        cur.close()
        return int(row[0]) if row else 0

    def list_functions(
        self, offset: int = 0, limit: int = 1000, owner: str | None = None
    ) -> list[Function]:
        if owner:
            cur = self._execute(
                "SELECT data FROM memplex_functions "
                f"WHERE {_acl_scope_sql()} AND data->>'owner' = %s "
                "ORDER BY data->>'updated_at' DESC OFFSET %s LIMIT %s",
                (owner, offset, limit),
                commit=False,
            )
        else:
            cur = self._execute(
                "SELECT data FROM memplex_functions "
                f"WHERE {_acl_scope_sql()} "
                "ORDER BY data->>'updated_at' DESC "
                "OFFSET %s LIMIT %s",
                (offset, limit),
                commit=False,
            )
        funcs = []
        for row in cur.fetchall():
            data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            funcs.append(_func_from_json(data))
        cur.close()
        return funcs

    def list_changes_since(
        self, since: str | None = None, limit: int = 100000
    ) -> list[Function]:
        """Incremental query: push the updated_at filter into Postgres.

        Overrides the base default (which loads all then filters in Python)
        so /sync/changes does not scan the entire table on every pull.
        """
        if since is None:
            return self.list_functions(limit=limit)
        cur = self._execute(
            "SELECT data FROM memplex_functions "
            f"WHERE {_acl_scope_sql()} "
            "AND data->>'updated_at' > %s "
            "ORDER BY data->>'updated_at' ASC LIMIT %s",
            (since, limit),
            commit=False,
        )
        funcs = []
        for row in cur.fetchall():
            data = row[0] if isinstance(row[0], dict) else json.loads(row[0])
            funcs.append(_func_from_json(data))
        cur.close()
        return funcs

    # ── Delete / merge / clear ──────────────────────────────────────

    def delete(self, func_id: str) -> None:
        context = self._authorization_context()
        with self._function_write_transaction(context, "delete") as cur:
            locked = self._locked_function_by_id(cur, func_id, context)
            if locked is None:
                return
            node, _identity = locked
            cur.execute(
                "SELECT source, target, edge_type FROM memplex_edges "
                f"WHERE {_acl_scope_sql()} AND (source = %s OR target = %s) "
                "ORDER BY source, target, edge_type FOR UPDATE",
                (func_id, func_id),
            )
            edges = sorted(
                cur.fetchall(),
                key=lambda edge: (str(edge[0]), str(edge[1]), str(edge[2])),
            )
            for source, target, edge_type in edges:
                edge_key = str(SyncEntityKey.edge(source, target, edge_type))
                self._bind_local_sync_context(cur, "edge", edge_key, {})
                cur.execute(
                    "DELETE FROM memplex_edges "
                    f"WHERE {_acl_scope_sql()} AND source = %s AND target = %s "
                    "AND edge_type = %s RETURNING source, target, edge_type",
                    (source, target, edge_type),
                )
                self._require_returning(cur, (source, target, edge_type))
            self._bind_local_sync_context(cur, "function", func_id, {})
            cur.execute(
                f"DELETE FROM memplex_functions WHERE {_acl_scope_sql()} AND id = %s RETURNING id",
                (func_id,),
            )
            if cur.fetchone() is None:
                return
            self._record_changelog(
                cur, func_id, "deleted", f"Deleted function: {func_id}", None, node=node
            )

    def merge(self, sub_graph: GraphData) -> MergeResult:
        # Graph input can bypass Function.__post_init__ by mutating dataclass
        # IDs or supplying duck objects.  Validate *all* nodes before opening
        # a transaction, guaranteeing no edge/index/counter write precedes a
        # rejected virtual-domain ID.
        nodes = list(sub_graph.nodes)
        for node in nodes:
            if not isinstance(node, Function):
                raise ValueError(_GRAPH_NODES_MUST_BE_FUNCTIONS.format(backend="PostgreSQL"))  # noqa: TRY004 - exact-type check is deliberate (blocks bool/int equivalence and subclass bypass)
            validate_func_id(node.id)
            validate_domain(node.domain)
        context = self._authorization_context()
        result = MergeResult(merged=True)
        with self._function_write_transaction(context, "merge") as cur:
            # Resolve every incoming graph node before writing an edge.  The
            # resulting map makes an edge submitted for a duplicate normalized
            # id point at its immutable canonical row, not a rejected alias.
            canonical_ids: dict[str, str] = {}
            canonical_nodes: dict[str, Function] = {}
            inserted_ids: set[str] = set()
            updated_ids: set[str] = set()
            # Identity binding happens before the deterministic sort so the
            # caller cannot influence lock order with forged scope fields.
            for node in nodes:
                self._write_identity(node)
            for node in sorted(
                nodes,
                key=lambda item: self._function_merge_sort_key(item, context),
            ):
                canonical, created = self._merge_or_insert_function(cur, node, context)
                canonical_ids[node.id] = canonical.id
                canonical_nodes[canonical.id] = canonical
                if created:
                    inserted_ids.add(canonical.id)
                else:
                    updated_ids.add(canonical.id)

            # A canonical row created then encountered again in the same graph
            # remains one new row, not one new plus one update.
            result.new_functions = len(inserted_ids)
            result.updated_functions = len(updated_ids - inserted_ids)
            node_visibilities = {
                str(node.visibility or "workspace").strip().lower()
                for node in canonical_nodes.values()
            }
            if "session" in node_visibilities:
                edge_visibility = "session"
            elif "user" in node_visibilities:
                edge_visibility = "user"
            elif "workspace" in node_visibilities:
                edge_visibility = "workspace"
            else:
                edge_visibility = "user"
            edge_identity = self._row_identity_values(
                context, visibility=edge_visibility
            )
            resolved_edges = [
                (
                    edge,
                    canonical_ids.get(edge.source, edge.source),
                    canonical_ids.get(edge.target, edge.target),
                )
                for edge in sub_graph.edges
            ]

            # Lock every concrete, external endpoint once and in ID order
            # before edge DML.  This is intentionally a *batch* lock: two
            # reverse payloads A→B / B→A must both acquire A then B instead
            # of deadlocking while each holds its own source row.  BELONGS_TO
            # targets are checked below against the loaded source and are
            # never Function rows.
            external_endpoint_ids: set[str] = set()
            for edge, source, target in resolved_edges:
                if source not in canonical_nodes:
                    validate_func_id(source)
                    external_endpoint_ids.add(source)
                if edge.edge_type != "BELONGS_TO" and target not in canonical_nodes:
                    validate_func_id(target)
                    external_endpoint_ids.add(target)
            external_nodes: dict[str, Function] = {}
            for endpoint_id in sorted(external_endpoint_ids):
                locked = self._require_visible_function_endpoint(
                    cur, endpoint_id, context
                )
                external_nodes[endpoint_id] = locked[0]

            for edge, source, target in sorted(
                resolved_edges, key=lambda item: (item[1], item[2], item[0].edge_type)
            ):
                source_node = canonical_nodes.get(source) or external_nodes.get(source)
                if edge.edge_type == "BELONGS_TO":
                    if not self._is_graph_builder_domain_endpoint(
                        edge, source_node, target
                    ):
                        raise PostgresWriteRejected(
                            _PG_WRITE_NO_AUTHORIZED_ROW
                        )
                elif target not in canonical_nodes and target not in external_nodes:
                    # Defensive invariant: the deterministic prelock set
                    # above must cover every concrete endpoint.
                    raise PostgresWriteRejected(
                        _PG_WRITE_NO_AUTHORIZED_ROW
                    )
                cur.execute(
                    "SELECT 1 FROM memplex_edges "
                    f"WHERE {_acl_scope_sql()} "
                    "AND source = %s AND target = %s AND edge_type = %s",
                    (source, target, edge.edge_type),
                )
                is_new_edge = cur.fetchone() is None
                edge_created_at = edge.created_at or datetime.now(UTC)
                if edge_created_at.tzinfo is None:
                    edge_created_at = edge_created_at.replace(tzinfo=UTC)
                else:
                    edge_created_at = edge_created_at.astimezone(UTC)
                edge_payload = {
                    "weight": float(edge.weight),
                    "evidence": list(edge.evidence or []),
                    "created_at": edge_created_at.strftime(
                        "%Y-%m-%dT%H:%M:%S.%fZ"
                    ),
                }
                self._bind_local_sync_context(
                    cur,
                    "edge",
                    str(SyncEntityKey.edge(source, target, edge.edge_type)),
                    edge_payload,
                )
                evidence = json.dumps(edge.evidence or [])
                cur.execute(
                    f"""
                    INSERT INTO memplex_edges
                        (source, target, edge_type, weight, evidence, created_at, tenant_id,
                         owner_subject, workspace, visibility, source_agent, source_session)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, source, target, edge_type) DO UPDATE SET
                        weight = EXCLUDED.weight,
                        evidence = EXCLUDED.evidence,
                        created_at = EXCLUDED.created_at,
                        owner_subject = EXCLUDED.owner_subject,
                        workspace = EXCLUDED.workspace,
                        visibility = EXCLUDED.visibility,
                        source_agent = EXCLUDED.source_agent,
                        source_session = EXCLUDED.source_session
                    WHERE {_acl_scope_sql('memplex_edges')}
                    RETURNING source, target, edge_type
                    """,
                    (
                        source,
                        target,
                        edge.edge_type,
                        float(edge.weight),
                        evidence,
                        edge_created_at,
                        *edge_identity,
                    ),
                )
                self._require_returning(cur, (source, target, edge.edge_type))
                if is_new_edge:
                    result.new_edges += 1
            for canonical_id, node in canonical_nodes.items():
                self._record_changelog(
                    cur,
                    canonical_id,
                    "created" if canonical_id in inserted_ids else "updated",
                    "Merged graph node",
                    None,
                    node=node,
                )
        return result

    def clear(self) -> None:
        scope = f" WHERE {_acl_scope_sql()}"
        context = self._authorization_context()
        with self._function_write_transaction(context, "clear") as cur:
            if self._sync_capture_policy.mode != "required":
                # Legacy behavior: bulk clear with no per-row change context.
                cur.execute("DELETE FROM memplex_functions" + scope)
                cur.execute("DELETE FROM memplex_edges" + scope)
                cur.execute("DELETE FROM memplex_observations" + scope)
                cur.execute("DELETE FROM memplex_facts" + scope)
                cur.execute("DELETE FROM memplex_preferences" + scope)
                cur.execute("DELETE FROM memplex_changelog" + scope)
                return

            cur.execute(
                "SELECT source, target, edge_type FROM memplex_edges "
                f"WHERE {_acl_scope_sql()} ORDER BY source, target, edge_type FOR UPDATE"
            )
            for source, target, edge_type in cur.fetchall():
                self._bind_local_sync_context(
                    cur,
                    "edge",
                    str(SyncEntityKey.edge(source, target, edge_type)),
                    {},
                )
                cur.execute(
                    "DELETE FROM memplex_edges "
                    f"WHERE {_acl_scope_sql()} AND source = %s AND target = %s "
                    "AND edge_type = %s RETURNING source, target, edge_type",
                    (source, target, edge_type),
                )
                self._require_returning(cur, (source, target, edge_type))

            cur.execute(
                f"SELECT id FROM memplex_functions WHERE {_acl_scope_sql()} ORDER BY id FOR UPDATE"
            )
            for (func_id,) in cur.fetchall():
                self._bind_local_sync_context(cur, "function", func_id, {})
                cur.execute(
                    f"DELETE FROM memplex_functions WHERE {_acl_scope_sql()} AND id = %s "
                    "RETURNING id",
                    (func_id,),
                )
                self._require_returning(cur, (func_id,))

            for table_name, node_type in (
                ("memplex_observations", "observation"),
                ("memplex_facts", "fact"),
                ("memplex_preferences", "preference"),
                ("memplex_paragraphs", "paragraph"),
            ):
                cur.execute(
                    f"SELECT id FROM {table_name} WHERE {_acl_scope_sql(table_name)} "
                    f"ORDER BY id FOR UPDATE"
                )
                for (node_id,) in cur.fetchall():
                    self._bind_local_sync_context(cur, node_type, node_id, {})
                    cur.execute(
                        f"DELETE FROM {table_name} WHERE {_acl_scope_sql(table_name)} "
                        "AND id = %s RETURNING id",
                        (node_id,),
                    )
                    self._require_returning(cur, (node_id,))

            cur.execute("DELETE FROM memplex_changelog" + scope)
