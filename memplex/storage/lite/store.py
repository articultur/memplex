"""LiteMemoryStore -- in-memory + JSON persistence backend.

Data paths::

    ~/.memplex/memory.json      Functions + graph edges
    ~/.memplex/changelog.json   Changelog events (via ChangelogStore)
    ~/.memplex/memory.json.fts5.db  Local SQLite FTS5 sidecar index

All data is held in memory and flushed to JSON on every write.
Atomic replacement (write-to-temp + rename) guards against partial writes.

Single-thread assumption: optimistic lock is skipped.
"""

from __future__ import annotations

import copy
import heapq
import io
import json
import logging
import math
import os
import re
import sqlite3
import tarfile
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timezone
from itertools import chain, islice
from pathlib import Path
from typing import Any, Final, cast

from memplex.auth import LOCAL_DEVELOPMENT_SUBJECT_ID, AuthorizationContext, bind_node_identity
from memplex.backup import (
    BackupArtifactWriter,
    BackupConfigurationError,
    BackupIntegrityError,
    BackupManifest,
    load_verified_backup_manifest,
    open_verified_backup_artifact,
)
from memplex.models import (
    OBSERVATION_CATEGORIES,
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
    domain_node_id,
    validate_belongs_to_edges,
    validate_domain,
    validate_func_id,
)
from memplex.retrieval.bm25 import lexical_hash_weight, local_bm25_search
from memplex.retrieval.session_evidence import has_dialogue, rank_session_passages
from memplex.retrieval.trust_policy import (
    apply_trust_penalty as _shared_apply_trust_penalty,
)
from memplex.retrieval.trust_policy import (
    enforce_trust_quota as _shared_enforce_trust_quota,
)
from memplex.retrieval.trust_policy import (
    paragraph_fusion_mode as _shared_paragraph_fusion_mode,
)
from memplex.retrieval.trust_policy import (
    trust_quota as _shared_trust_quota,
)
from memplex.retrieval.trust_policy import (
    trust_tier2_cap as _shared_trust_tier2_cap,
)
from memplex.storage._messages import (
    _BACKUP_ARTIFACT_INVALID,
    _DUPLICATE_FACT_ID,
    _DUPLICATE_OBSERVATION_ID,
    _DUPLICATE_PREFERENCE_ID,
    _GRAPH_NODES_MUST_BE_FUNCTIONS,
    _INVALID_LITE_FIELD,
    _ONLY_FUNCTION_NODES,
)
from memplex.storage.changelog import ChangelogStore
from memplex.storage.lite import durability as durability_module
from memplex.storage.lite.durability import LiteDurability, LitePair, LiteStorageIntegrityError
from memplex.storage.lite.search_index import SQLiteFTSIndex
from memplex.storage.lite.sqlite_v2 import SQLiteAuthorityError
from memplex.storage.lite.vector_index import VectorSearchIndex
from memplex.storage.lite.vector_snapshot import VectorSnapshot, discard_projection
from memplex.sync_protocol import (
    SyncApplyResult,
    SyncBatch,
    SyncBatchResult,
    SyncCursorClaims,
    SyncDelivery,
    SyncNodeType,
    SyncOperation,
    SyncPage,
    SyncReceipt,
    SyncSnapshotPage,
    SyncStatus,
)
from memplex.sync_repository import SyncCapturePolicy, SyncDeadLetterEntry

logger = logging.getLogger(__name__)

_SOURCE_TYPE_VALUES = {item.value for item in SourceType}
_BASE_NODE_KEYS = {
    "id", "memory_type", "name", "domain", "confidence", "source_type",
    "owner", "tenant_id", "owner_subject_id", "workspace_id", "visibility",
    "provenance", "version", "created_at", "updated_at", "origin_session",
    "access_count", "last_accessed_at", "source_paragraphs", "needs_review",
    "needs_review_until", "content_hash", "namespace", "knowledge_tier",
    "trust_tier",
}
_FUNCTION_KEYS = _BASE_NODE_KEYS | {
    "name_normalized", "trigger", "condition", "action", "benefit", "attributes",
    "cross_references", "priority_from_source", "source_authority",
}
_FACT_KEYS = _BASE_NODE_KEYS | {"subject", "predicate", "object", "valid_until", "valid_from", "invalid_at"}
_FACT_LEGACY_KEYS = _FACT_KEYS | {"object_"}
_PREFERENCE_KEYS = _BASE_NODE_KEYS | {"aspect", "preference", "subject_id"}
_OBSERVATION_KEYS = _BASE_NODE_KEYS | {"event", "context", "observed_at", "actor", "category"}
_FIELD_VALUE_KEYS = {"desc", "sources", "source_method", "weight", "observation", "created_at", "status"}
_EDGE_KEYS = {"source", "target", "edge_type", "weight", "evidence", "created_at"}
# ADR-013 Stage 2 raw-paragraph rows: JSON-safe dicts, validated as a
# fixed key set with exact types.
# Enrichment keys are written by maintenance passes (B1 premise
# supersession, F3 consolidation) and the write path's observation
# counter; rows without them load fine (legacy pairs), but rows WITH
# them must validate - rejecting them made a stamped store permanently
# unloadable ( LiteStorageIntegrityError on every subsequent open).
_PARAGRAPH_KEYS = {
    "id",
    "raw_text",
    "is_trajectory",
    "trust_tier",
    "created_at",
    "source",
    "consolidated_into",
    "premise_superseded",
    "superseded_by",
    "observation_count",
    "last_observed_at",
    # P0 identity binding (2026-10): the write's ACL identity, flat
    # fields plus the ``memplex_*`` namespace copies is_node_visible
    # reads through _RawParagraphView. Legacy rows load with these
    # absent (None/{} defaults) and stay local-development-only.
    # ``owner``/``origin_session``/``provenance`` join from the parallel
    # context-revalidation work (origin_session/provenance project
    # through _RawParagraphView; owner is the legacy row spelling).
    "tenant_id",
    "owner_subject_id",
    "owner",
    "workspace_id",
    "visibility",
    "origin_session",
    "provenance",
    "namespace",
}
# Every Nth commit pays the full double pre-durable decode audit even while
# batching is not active, so a serializer regression cannot outlive an audit
# window undetected (loads stay fail-closed full decodes regardless).
_FULL_DECODE_AUDIT_INTERVAL = 32
# B2 (SQLite write authority): the JSON pair degrades to an N-generation
# snapshot export; every other commit is an SQLite-only transaction.
_SQLITE_SNAPSHOT_EVERY = 8


def _sqlite_write_authority() -> bool:
    """B2 flag: MEMPLEX_LITE_SQLITE_AUTHORITY=rw makes SQLite durable."""
    return os.environ.get("MEMPLEX_LITE_SQLITE_AUTHORITY", "") == "rw"


# Sentinel fingerprint for a fresh store where neither pair file exists yet;
# a normal fingerprint is always a 4-tuple, so equality can never confuse them.
_PAIR_FILES_ABSENT: Final[tuple[str]] = ("__pair_files_absent__",)
_G002_MISSING_IDENTITY_KEYS = {
    "tenant_id", "owner_subject_id", "workspace_id", "visibility", "provenance",
}


def _g002_historical_keys(memory_type: str) -> set[str] | None:
    """Return the one permitted pre-G002 schema for a historical node.

    G002 stored every durable node in ``functions``.  This compatibility
    branch intentionally accepts no general partial schema: every known node
    retains its complete then-current shape, with only the five later G002
    identity fields absent.  Fact's Python-keyword spelling was already part
    of the older raw format, so it alone uses ``object_`` here.
    """
    if memory_type == "function":
        return _FUNCTION_KEYS - _G002_MISSING_IDENTITY_KEYS
    if memory_type == "fact":
        return (_FACT_LEGACY_KEYS - {"object"}) - _G002_MISSING_IDENTITY_KEYS
    if memory_type == "preference":
        return _PREFERENCE_KEYS - _G002_MISSING_IDENTITY_KEYS
    if memory_type == "observation":
        return _OBSERVATION_KEYS - _G002_MISSING_IDENTITY_KEYS
    return None


def _validate_g002_historical_node_keys(raw: dict, memory_type: str) -> None:
    expected = _g002_historical_keys(memory_type)
    if expected is None or set(raw) != expected:
        raise ValueError(f"invalid Lite recognized G002 {memory_type} schema")


_WRITER_INIT_LOCK = threading.Lock()


def _with_writer_lock(method: Callable[..., Any]) -> Callable[..., Any]:
    """Keep reload, COW mutation, and journal decision in one flock scope."""

    def _call_depth(owner: Any) -> Any:
        """Thread-local depth holder, absent on duck-typed stores (None)."""
        return getattr(owner, "_writer_call_depth", None)

    def _locked_call(self: Any, args: tuple, kwargs: dict) -> Any:
        depth_local = _call_depth(self)
        depth = getattr(depth_local, "depth", 0) if depth_local is not None else 0
        if depth_local is not None:
            depth_local.depth = depth + 1
        try:
            with self._durability.writer_lock():
                try:
                    return method(self, *args, **kwargs)
                except BaseException:
                    # A mutation may have escaped mid-way, leaving resident state
                    # ahead of the durable pair.  Invalidate the cached pair /
                    # fingerprint so the next reload re-reads from disk instead
                    # of building on the speculative state.  Under deferred_commit
                    # the failed mutation never reached a durable decision, and
                    # the batch's consistent prefix must survive until the
                    # outermost exit revalidates it fail-closed.
                    if getattr(self, "_commit_defer_depth", 0) > 0:
                        logger.debug("keeping resident prefix after failure under deferred_commit")
                    else:
                        self._pair_fingerprint = None
                        self._committed_pair = None
                        self._committed_record = None
                    raise
        finally:
            if depth_local is not None:
                depth_local.depth = depth

    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        from memplex.storage.lite.single_writer import single_writer_enabled

        if single_writer_enabled():
            # Reentrancy guard: a thread ALREADY inside a locked call on
            # this store must NOT submit to the single-writer queue - the
            # job would re-acquire writer_lock on the writer thread and
            # block on OUR hold (RLock is not cross-thread reentrant),
            # deadlocking both. Same semantics as the queue's own
            # writer-thread inline path, extended to any holding thread.
            depth_local = _call_depth(self)
            if depth_local is not None and getattr(depth_local, "depth", 0) > 0:
                return _locked_call(self, args, kwargs)
            # B4: mutations execute on the single writer thread; the
            # caller blocks for the result. Embedding/extraction already
            # ran on the caller thread - only the durable mutation queues.
            # The queue hangs off the durability object (shared by scoped
            # facades' inner store); a facade without one falls back to
            # the direct locked call.
            try:
                owner = getattr(self, "_durability", None)
            except Exception:  # noqa: BLE001 - facade without durability probe
                owner = None
            if owner is None:
                return _locked_call(self, args, kwargs)
            writer = getattr(owner, "_single_writer", None)
            if writer is None:
                from memplex.storage.lite.single_writer import SingleWriterQueue

                # Different methods/facades may be the first caller. Publish
                # exactly one queue per owner, never lock around submit().
                with _WRITER_INIT_LOCK:
                    writer = getattr(owner, "_single_writer", None)
                    if writer is None:
                        writer = SingleWriterQueue()
                        owner._single_writer = writer
            return writer.submit(lambda: _locked_call(self, args, kwargs))
        return _locked_call(self, args, kwargs)

    wrapped.__name__ = method.__name__
    wrapped.__doc__ = method.__doc__
    return wrapped


# ── Serialization helpers ────────────────────────────────────────────


def _json_serializer(obj: Any) -> Any:
    """Default serializer for ``json.dumps``."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, SourceType):
        return obj.value
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


# Function / FieldValue / Observation serialization converged on the model
# standard ``to_dict``/``from_dict`` (memplex.models); only GraphEdge keeps a
# local serializer because the model class has no standard methods yet.


def _serialize_edge(edge: GraphEdge) -> dict:
    return {
        "source": edge.source,
        "target": edge.target,
        "edge_type": edge.edge_type,
        "weight": edge.weight,
        "evidence": edge.evidence,
        "created_at": (
            edge.created_at.isoformat()
            if isinstance(edge.created_at, datetime)
            else edge.created_at
        ),
    }


def _deserialize_edge(d: dict) -> GraphEdge:
    created_at = d.get("created_at")
    if isinstance(created_at, str):
        created_at = datetime.fromisoformat(created_at)
    return GraphEdge(
        source=d["source"],
        target=d["target"],
        edge_type=d["edge_type"],
        weight=d.get("weight", 1.0),
        evidence=d.get("evidence", []),
        created_at=created_at,
    )


def _require_exact_string(value: Any, label: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if type(value) is not str:
        raise ValueError(_INVALID_LITE_FIELD.format(field=label))


def _require_finite_number(value: Any, label: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(_INVALID_LITE_FIELD.format(field=label))


def _validate_node_for_read(node: Any) -> None:
    """Reject weakly typed payloads before a read/search can consume them."""
    for name in ("id", "name"):
        value = getattr(node, name)
        if type(value) is not str:
            raise ValueError(_INVALID_LITE_FIELD.format(field=f"node {name}"))
    value = getattr(node, "domain", None)
    if value is not None and type(value) is not str:
        raise ValueError(_INVALID_LITE_FIELD.format(field="node domain"))
    _require_finite_number(node.confidence, "node confidence")
    if not isinstance(node.source_type, SourceType):
        raise ValueError("invalid Lite node source_type")  # noqa: TRY004 - exact-type check is deliberate (blocks bool/int equivalence and subclass bypass)
    for name in (
        "owner", "tenant_id", "owner_subject_id", "workspace_id", "visibility",
        "created_at", "updated_at", "origin_session", "last_accessed_at",
        "needs_review_until", "content_hash",
    ):
        value = getattr(node, name, None)
        if value is not None and type(value) is not str:
            raise ValueError(_INVALID_LITE_FIELD.format(field=f"node {name}"))
    if type(node.version) is not int or node.version < 0:
        raise ValueError("invalid Lite node version")
    if type(node.access_count) is not int or node.access_count < 0:
        raise ValueError("invalid Lite node access_count")
    if type(node.needs_review) is not bool:
        raise ValueError("invalid Lite node needs_review")
    if type(node.source_paragraphs) is not list or any(
        type(value) is not str for value in node.source_paragraphs
    ):
        raise ValueError("invalid Lite node source_paragraphs")
    if type(node.provenance) is not dict or type(node.namespace) is not dict:
        raise ValueError("invalid Lite node mappings")
    for name in ("provenance", "namespace"):
        mapping = getattr(node, name)
        if any(
            type(key) is not str or type(value) is not str for key, value in mapping.items()
        ):
            # Same rule the raw-decode path enforces: a non-string mapping
            # key would be silently coerced by JSON and change the durable
            # payload, so reject it at the mutation boundary.
            raise ValueError(_INVALID_LITE_FIELD.format(field=name))


def _validate_function_for_read(func: Function) -> None:
    _validate_node_for_read(func)
    _require_exact_string(func.name_normalized, "Function name_normalized")
    for values in (func.trigger, func.condition, func.action, func.benefit):
        if type(values) is not list:
            raise ValueError("invalid Lite Function field values")
        for value in values:
            _require_exact_string(value.desc, "FieldValue desc")
            _require_exact_string(value.source_method, "FieldValue source_method")
            _require_exact_string(value.status, "FieldValue status")
            if type(value.sources) is not list or any(type(source) is not str for source in value.sources):
                raise ValueError("invalid Lite FieldValue sources")
            _require_finite_number(value.weight, "FieldValue weight")
            if value.observation is not None:
                _require_finite_number(value.observation, "FieldValue observation")
            if value.created_at is not None and not isinstance(value.created_at, datetime):
                raise ValueError("invalid Lite FieldValue created_at")


def _validate_edge_for_read(edge: GraphEdge) -> None:
    if type(edge.source) is not str:
        raise ValueError(_INVALID_LITE_FIELD.format(field="GraphEdge source"))
    if type(edge.target) is not str:
        raise ValueError(_INVALID_LITE_FIELD.format(field="GraphEdge target"))
    if type(edge.edge_type) is not str:
        raise ValueError(_INVALID_LITE_FIELD.format(field="GraphEdge edge_type"))
    _require_finite_number(edge.weight, "GraphEdge weight")
    if type(edge.evidence) is not list or any(type(item) is not str for item in edge.evidence):
        raise ValueError("invalid Lite GraphEdge evidence")
    if edge.created_at is not None and not isinstance(edge.created_at, datetime):
        raise ValueError("invalid Lite GraphEdge created_at")


def _validate_raw_node_discriminators(raw: Any, expected_memory_type: str, *, legacy: bool) -> None:
    """Validate raw node schema before tolerant model ``from_dict`` can coerce it."""
    if type(raw) is not dict:
        raise ValueError("invalid Lite raw memory node")
    if "memory_type" not in raw:
        if not legacy:
            raise ValueError("missing Lite memory_type")
    elif type(raw["memory_type"]) is not str or raw["memory_type"] != expected_memory_type:
        raise ValueError("invalid Lite memory_type")
    if "source_type" not in raw:
        if not legacy:
            raise ValueError("missing Lite source_type")
    else:
        source_type = raw["source_type"]
        if not (
            isinstance(source_type, SourceType)
            or (type(source_type) is str and source_type in {item.value for item in SourceType})
        ):
            raise ValueError("invalid Lite source_type")
    for name in ("id", "name"):
        if name in raw and type(raw[name]) is not str:
            raise ValueError(_INVALID_LITE_FIELD.format(field=name))
    for name in (
        "domain", "owner", "tenant_id", "owner_subject_id", "workspace_id", "visibility",
        "created_at", "updated_at", "origin_session", "last_accessed_at",
        "needs_review_until", "content_hash",
    ):
        if name in raw and raw[name] is not None and type(raw[name]) is not str:
            raise ValueError(_INVALID_LITE_FIELD.format(field=name))
    for name in ("confidence",):
        if name in raw:
            _require_finite_number(raw[name], f"raw node {name}")
    for name in ("version", "access_count"):
        if name in raw and (type(raw[name]) is not int or raw[name] < 0):
            raise ValueError(_INVALID_LITE_FIELD.format(field=name))
    if "needs_review" in raw and type(raw["needs_review"]) is not bool:
        raise ValueError("invalid Lite needs_review")
    if "source_paragraphs" in raw and (
        type(raw["source_paragraphs"]) is not list
        or any(type(item) is not str for item in raw["source_paragraphs"])
    ):
        raise ValueError("invalid Lite source_paragraphs")
    for name in ("provenance", "namespace"):
        if name in raw and (
            type(raw[name]) is not dict
            or any(type(key) is not str or type(value) is not str for key, value in raw[name].items())
        ):
            raise ValueError(_INVALID_LITE_FIELD.format(field=name))


def _validate_raw_keys(raw: dict, allowed: set[str], *, legacy: bool, label: str) -> None:
    keys = raw.keys()
    if not keys <= allowed:
        raise ValueError(f"invalid Lite {label} keys")
    if not legacy and keys != allowed:
        raise ValueError(f"incomplete Lite {label} schema")


def _with_legacy_trust_tier(row: Any) -> Any:
    """Read typed rows written before 3.4 added the trust tier to schema v2."""
    if type(row) is dict and "trust_tier" not in row:
        return {**row, "trust_tier": 3}
    return row


def _validate_raw_paragraph(row: Any) -> dict:
    """Validate one raw-paragraph row and return it (ADR-013 Stage 2).

    Rows are plain dicts; ids must be non-empty strings, missing tiers
    default to the legacy session_derived, and the maintenance-stamp /
    observation-counter keys default to their unset values so legacy
    pairs load unchanged.
    """
    if type(row) is not dict:
        raise ValueError("invalid Lite paragraph row")
    _validate_raw_keys(row, _PARAGRAPH_KEYS, legacy=True, label="paragraph")
    if type(row.get("id")) is not str or not row.get("id"):
        raise ValueError("invalid Lite paragraph id")
    if type(row.get("raw_text")) is not str:
        raise ValueError("invalid Lite paragraph raw_text")
    if "is_trajectory" in row and type(row["is_trajectory"]) is not bool:
        raise ValueError("invalid Lite paragraph is_trajectory")
    for name in ("tenant_id", "owner_subject_id", "owner", "workspace_id", "visibility", "origin_session"):
        if name in row and row[name] is not None and type(row[name]) is not str:
            raise ValueError("invalid Lite paragraph identity")
    for name in ("provenance", "namespace"):
        if name in row and (type(row[name]) is not dict or any(
            type(key) is not str or type(value) is not str for key, value in row[name].items()
        )):
            raise ValueError("invalid Lite paragraph provenance")
    row.setdefault("trust_tier", 3)
    row.setdefault("created_at", None)
    row.setdefault("source", "")
    row.setdefault("consolidated_into", "")
    row.setdefault("premise_superseded", "")
    row.setdefault("superseded_by", "")
    if row["superseded_by"] is not None and type(row["superseded_by"]) is not str:
        raise ValueError("invalid Lite paragraph superseded_by")
    # A legacy row without a counter is one historical observation.
    row.setdefault("observation_count", 1)
    row.setdefault("last_observed_at", row.get("created_at"))
    # P0 identity binding: absent identity means a legacy row - the ACL
    # view fails it closed to the local-development context, matching
    # the typed-node rule for identity-less history.
    row.setdefault("tenant_id", None)
    row.setdefault("owner_subject_id", None)
    row.setdefault("workspace_id", None)
    row.setdefault("visibility", None)
    row.setdefault("namespace", {})
    for field in ("tenant_id", "owner_subject_id", "workspace_id", "visibility"):
        if row[field] is not None and (type(row[field]) is not str or not row[field]):
            raise ValueError(f"invalid Lite paragraph {field}")
    if type(row["namespace"]) is not dict:
        raise ValueError("invalid Lite paragraph namespace")
    for key, value in row["namespace"].items():
        if type(key) is not str:
            raise ValueError("invalid Lite paragraph namespace key")
        _validate_json_value(value, "paragraph namespace")
    return row


def _is_recognized_g002_enveloped_v1(memory: Any) -> bool:
    """Identify the sole supported pre-G002 mixed-node collection shape."""
    if type(memory) is not dict or type(memory.get("schema_version")) is not int or memory["schema_version"] != 1:
        return False
    functions = memory.get("functions")
    if type(functions) is not list or not functions:
        return False
    for node in functions:
        if type(node) is not dict or type(node.get("memory_type")) is not str:
            return False
        expected = _g002_historical_keys(node["memory_type"])
        if expected is None or set(node) != expected:
            return False
    return True


def _validate_json_value(value: Any, label: str) -> None:
    """Limit generic metadata to finite, canonical JSON-compatible values."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(_INVALID_LITE_FIELD.format(field=label))
        return
    if type(value) is list:
        for item in value:
            _validate_json_value(item, label)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _validate_json_value(item, label)
        return
    raise ValueError(_INVALID_LITE_FIELD.format(field=label))


def _validate_raw_field_value(raw: Any, *, legacy: bool) -> None:
    if type(raw) is not dict:
        raise ValueError("invalid Lite FieldValue")
    _validate_raw_keys(raw, _FIELD_VALUE_KEYS, legacy=legacy, label="FieldValue")
    if "desc" in raw and type(raw["desc"]) is not str:
        raise ValueError("invalid Lite FieldValue desc")
    if "sources" in raw and (type(raw["sources"]) is not list or any(
        type(item) is not str for item in raw["sources"]
    )):
        raise ValueError("invalid Lite FieldValue strings")
    if "source_method" in raw and type(raw["source_method"]) is not str:
        raise ValueError("invalid Lite FieldValue source_method")
    if "weight" in raw:
        _require_finite_number(raw["weight"], "raw FieldValue weight")
    if raw.get("observation") is not None:
        _require_finite_number(raw["observation"], "raw FieldValue observation")
    if raw.get("created_at") is not None and type(raw["created_at"]) is not str:
        raise ValueError("invalid Lite FieldValue created_at")
    if "status" in raw and (type(raw["status"]) is not str or raw["status"] not in {"active", "deprecated", "disputed"}):
        raise ValueError("invalid Lite FieldValue status")


def _validate_raw_function(raw: Any, *, legacy: bool, g002_historical: bool = False) -> None:
    if type(raw) is not dict:
        raise ValueError("invalid Lite Function")
    if g002_historical:
        _validate_g002_historical_node_keys(raw, "function")
    else:
        _validate_raw_keys(raw, _FUNCTION_KEYS, legacy=legacy, label="Function")
    _validate_raw_node_discriminators(raw, "function", legacy=legacy)
    for name in ("trigger", "condition", "action", "benefit"):
        if name in raw:
            if type(raw[name]) is not list:
                raise ValueError(f"invalid Lite Function {name}")
            for value in raw[name]:
                _validate_raw_field_value(value, legacy=legacy)
    if "attributes" in raw:
        if type(raw["attributes"]) is not dict or any(type(key) is not str for key in raw["attributes"]):
            raise ValueError("invalid Lite Function attributes")
        _validate_json_value(raw["attributes"], "Function attributes")
    if "cross_references" in raw and (
        type(raw["cross_references"]) is not list
        or any(type(item) is not dict for item in raw["cross_references"])
    ):
        raise ValueError("invalid Lite Function cross_references")
    if "cross_references" in raw:
        for reference in raw["cross_references"]:
            _validate_json_value(reference, "Function cross_references")
    for name in ("priority_from_source", "source_authority"):
        if name in raw and raw[name] is not None and type(raw[name]) is not str:
            raise ValueError(f"invalid Lite Function {name}")


def _validate_raw_observation(raw: Any, *, legacy: bool, g002_historical: bool = False) -> None:
    if type(raw) is not dict:
        raise ValueError("invalid Lite Observation")
    if g002_historical:
        _validate_g002_historical_node_keys(raw, "observation")
    else:
        _validate_raw_keys(raw, _OBSERVATION_KEYS, legacy=legacy, label="Observation")
    _validate_raw_node_discriminators(raw, "observation", legacy=legacy)
    for name in ("event", "context", "actor"):
        if name in raw and type(raw[name]) is not str:
            raise ValueError(f"invalid Lite Observation {name}")
    if "observed_at" in raw and raw["observed_at"] is not None and type(raw["observed_at"]) is not str:
        raise ValueError("invalid Lite Observation observed_at")
    if "category" in raw and (
        type(raw["category"]) is not str or raw["category"] not in OBSERVATION_CATEGORIES
    ):
        raise ValueError("invalid Lite Observation category")


def _validate_raw_fact(raw: Any, *, legacy: bool, g002_historical: bool = False) -> None:
    if type(raw) is not dict:
        raise ValueError("invalid Lite Fact")
    if g002_historical:
        _validate_g002_historical_node_keys(raw, "fact")
    else:
        _validate_raw_keys(raw, _FACT_LEGACY_KEYS if legacy else _FACT_KEYS, legacy=legacy, label="Fact")
    _validate_raw_node_discriminators(raw, "fact", legacy=legacy)
    for name in ("subject", "predicate"):
        if name in raw and type(raw[name]) is not str:
            raise ValueError(f"invalid Lite Fact {name}")
    object_keys = [name for name in ("object", "object_") if name in raw]
    if (
        (g002_historical and object_keys != ["object_"])
        or (not g002_historical and not legacy and object_keys != ["object"])
        or (not g002_historical and legacy and len(object_keys) > 1)
    ):
        raise ValueError("invalid Lite Fact object key")
    if object_keys and type(raw[object_keys[0]]) is not str:
        raise ValueError("invalid Lite Fact object")
    if "valid_until" in raw and raw["valid_until"] is not None and type(raw["valid_until"]) is not str:
        raise ValueError("invalid Lite Fact valid_until")


def _validate_raw_preference(raw: Any, *, legacy: bool, g002_historical: bool = False) -> None:
    if type(raw) is not dict:
        raise ValueError("invalid Lite Preference")
    if g002_historical:
        _validate_g002_historical_node_keys(raw, "preference")
    else:
        _validate_raw_keys(raw, _PREFERENCE_KEYS, legacy=legacy, label="Preference")
    _validate_raw_node_discriminators(raw, "preference", legacy=legacy)
    for name in ("aspect", "preference"):
        if name in raw and type(raw[name]) is not str:
            raise ValueError(f"invalid Lite Preference {name}")
    if "subject_id" in raw and raw["subject_id"] is not None and type(raw["subject_id"]) is not str:
        raise ValueError("invalid Lite Preference subject_id")


def _validate_raw_edge(raw: Any, *, legacy: bool) -> None:
    if type(raw) is not dict:
        raise ValueError("invalid Lite GraphEdge")
    _validate_raw_keys(raw, _EDGE_KEYS, legacy=legacy, label="GraphEdge")
    source = raw.get("source")
    target = raw.get("target")
    edge_type = raw.get("edge_type")
    if (
        type(source) is not str
        or type(target) is not str
        or type(edge_type) is not str
    ):
        raise ValueError("invalid Lite GraphEdge endpoints")
    if "weight" in raw:
        _require_finite_number(raw["weight"], "raw GraphEdge weight")
    if "evidence" in raw:
        evidence = raw["evidence"]
        if type(evidence) is not list or any(type(item) is not str for item in evidence):
            raise ValueError("invalid Lite GraphEdge evidence")
    created_at = raw.get("created_at")
    if created_at is not None and type(created_at) is not str:
        raise ValueError("invalid Lite GraphEdge created_at")


# ── Merge helpers ────────────────────────────────────────────────────


def _merge_field_values(
    existing: list[FieldValue],
    incoming: list[FieldValue],
) -> list[FieldValue]:
    """Merge incoming FieldValues into existing.  Duplicates (by desc) are
    skipped; weight and observation are taken from the newer entry.
    """
    seen = {fv.desc for fv in existing}
    merged = list(existing)
    for fv in incoming:
        if fv.desc not in seen:
            merged.append(fv)
            seen.add(fv.desc)
    # Enforce the model-level cap (Function.MAX_VALUES_PER_FIELD): existing
    # values win, overflow from newer incoming values is dropped.
    return merged[: Function.MAX_VALUES_PER_FIELD]


def _normalize_name(name: str) -> str:
    """Produce a normalised form for dedup matching."""
    return name.strip().lower()


def _personal_slot_candidate(node: MemoryNode, context: AuthorizationContext) -> bool:
    if (node.tenant_id, node.owner_subject_id, node.workspace_id) != (
        context.principal.tenant_id, context.principal.subject_id, context.workspace_id,
    ):
        return False
    namespace = node.namespace or {}
    visibility = node.visibility or namespace.get("memplex_visibility")
    if visibility != "session":
        return visibility in ("user", "workspace")
    agent = (
        (node.provenance or {}).get("agent_id")
        or namespace.get("memplex_source_agent") or namespace.get("memplex_agent")
    )
    return bool(agent and node.origin_session and agent == context.agent_id and node.origin_session == context.session_id)


# ── LiteMemoryStore ──────────────────────────────────────────────────


class LiteMemoryStore:
    """InMemory + JSON persistence backend.

    Parameters
    ----------
    path:
        Root JSON file path.  Defaults to ``~/.memplex/memory.json``.
    """

    def __init__(
        self,
        path: Path | None = None,
        *,
        sync_capture_policy: SyncCapturePolicy | None = None,
        sync_max_pending_events: int = 100000,
        sync_max_attempts: int = 8,
        sync_snapshot_ttl_seconds: int = 900,
        sync_max_snapshot_items: int = 1000000,
        sync_max_active_snapshots_per_tenant: int = 2,
        sync_max_active_snapshots_per_remote: int = 1,
        sync_consumer_ttl_seconds: int = 86400,
        sync_retention_min_seconds: int = 86400,
        deployment_profile: str = "development",
    ) -> None:
        if deployment_profile not in {"development", "production"}:
            raise BackupConfigurationError("lite_backup_profile_invalid")
        self._deployment_profile = deployment_profile
        self._path = path or Path("~/.memplex/memory.json").expanduser()
        self._functions: dict[str, Function] = {}
        self._name_index: dict[str, str] = {}  # name_normalized -> func_id
        self._edges: list[GraphEdge] = []
        self._edges_by_node: dict[str, dict[str, list[GraphEdge]]] = {}
        self._observations: list[Observation] = []
        self._observations_by_id: dict[str, Observation] = {}
        self._facts: dict[str, Fact] = {}
        self._preferences: dict[str, Preference] = {}
        # Per-thread locked-call depth for the single-writer reentrancy
        # guard in _with_writer_lock: a thread already inside a locked
        # call runs further wrapped methods inline instead of queueing
        # them (a queued job would re-acquire writer_lock on the writer
        # thread and deadlock against this thread's hold).
        self._writer_call_depth = threading.local()
        # ADR-013 Stage 2 raw-text authoritative layer: verbatim
        # paragraphs as JSON-safe dicts (id -> row), persisted in the
        # pair's "paragraphs" section and joined into both retrieval
        # legs. Kept dict-native on purpose: it is outside the typed
        # sync contract until Stage 3 promotes it.
        self._paragraphs: dict[str, dict] = {}
        # (mtime_ns, size) fingerprint of both pair files, set after each
        # successful publish so unchanged reads skip the O(N) reload.
        self._pair_fingerprint: tuple | None = None
        # Raw pair exactly as last published (== the durable on-disk state at
        # that moment).  Lets the commit path reuse the authoritative base
        # without a second full disk read while the flock is held.
        self._committed_pair: LitePair | None = None
        # Digest record of ``_committed_pair`` when it came from a local
        # commit (None after any disk reload); reused as the next commit's
        # journal base_record to skip re-encoding the base digests.
        self._committed_record: dict[str, Any] | None = None
        # Batching: while >0, mutators validate in memory but the durable
        # pair is written once at the outermost deferred_commit() exit.
        self._commit_defer_depth = 0
        # Incremental BELONGS_TO validation state: the resident id→domain
        # index (rebuilt on every publish) plus edges queued for the next
        # incremental _validate_resident_graph pass. Full audits run on
        # publishes, reloads, and the periodic commit audit.
        self._domain_by_id: dict[str, str] = {}
        self._pending_belongs_edges: list[GraphEdge] = []
        # Commits since the last full pre-durable decode audit (see
        # _commit_current_state); bounded by _FULL_DECODE_AUDIT_INTERVAL.
        self._commits_since_full_decode_audit = 0
        self._sync_state: dict[str, Any] = durability_module._empty_sync_state()
        self._generation = 0
        self._content_version = 0
        self._pending_access_queries = 0
        self._pending_access_deltas: dict[str, tuple[int, str]] = {}
        self._skip_fts_invalidation = False
        changelog_path = (
            self._path.parent / "changelog.json"
            if self._path.name == "memory.json"
            else self._path.with_name(f"{self._path.stem}.changelog.json")
        )
        self._durability = LiteDurability(self._path, changelog_path)
        self._changelog = ChangelogStore(path=changelog_path, managed=True)
        self._fts_index = SQLiteFTSIndex(
            path=self._path.with_name(f"{self._path.name}.fts5.db"),
            functions=self._functions,
            text_factory=self._function_to_search_text,
            facts=self._facts,
            preferences=self._preferences,
            typed_text_factory=self._fact_pref_to_search_text,
            generation_provider=self._search_generation_token,
        )
        # Semantic retrieval leg (lite mirror of the postgres pgvector
        # hybrid). Lights up only when the service injects an embedder
        # via set_embedder; vectors are a lazy in-memory cache, never a
        # source of truth.
        self._vector_index = VectorSearchIndex()
        self._vector_snapshot: VectorSnapshot | None = None
        self._embedder: Any = None
        self._durability.set_semantic_validator(self._decode_pair)
        self._load()
        from memplex.storage.lite.sync_repository import LiteSyncRepository

        self._sync_repository = LiteSyncRepository(
            self,
            capture_policy=sync_capture_policy or SyncCapturePolicy("off"),
            max_pending_events=sync_max_pending_events,
            max_attempts=sync_max_attempts,
            snapshot_ttl_seconds=sync_snapshot_ttl_seconds,
            max_snapshot_items=sync_max_snapshot_items,
            max_active_snapshots_per_tenant=sync_max_active_snapshots_per_tenant,
            max_active_snapshots_per_remote=sync_max_active_snapshots_per_remote,
            consumer_ttl_seconds=sync_consumer_ttl_seconds,
            retention_min_seconds=sync_retention_min_seconds,
        )

    def _require_development_backup(self) -> None:
        if self._deployment_profile != "development":
            raise BackupConfigurationError("lite_backup_development_only")

    @staticmethod
    def _lite_tar_member(name: str, payload: bytes) -> tuple[tarfile.TarInfo, bytes]:
        member = tarfile.TarInfo(name)
        member.size = len(payload)
        member.mode = 0o600
        member.uid = 0
        member.gid = 0
        member.uname = ""
        member.gname = ""
        member.mtime = 0
        return member, payload

    def create_backup(
        self,
        destination: Path,
        signing_key: bytes,
        key_id: str,
        *,
        max_bytes: int = 64 * 1024**3,
    ) -> BackupManifest:
        """Publish one signed snapshot of an authoritative Lite pair."""
        self._require_development_backup()
        destination_path = Path(destination)
        with self._durability.writer_lock():
            pair = self._durability._load_authoritative_locked()
            memory_doc, changelog_doc = self._durability._envelopes(pair)
            memory_bytes = durability_module._canonical_json(memory_doc)
            changelog_bytes = durability_module._canonical_json(changelog_doc)
            destination_path.mkdir(parents=True, exist_ok=True, mode=0o700)
            backup_id = str(uuid.uuid4())
            with tempfile.TemporaryDirectory(
                prefix=".lite-backup-", dir=destination_path
            ) as capture_directory:
                payload = Path(capture_directory) / "payload.dump"
                with payload.open("xb") as raw, tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as archive:
                    for member, contents in (
                        self._lite_tar_member("memory.json", memory_bytes),
                        self._lite_tar_member("changelog.json", changelog_bytes),
                    ):
                        archive.addfile(member, io.BytesIO(contents))
                writer = BackupArtifactWriter(
                    destination_path,
                    key=signing_key,
                    key_id=key_id,
                    max_bytes=max_bytes,
                )
                artifact = writer.publish(
                    manifest_fields={
                        "format_version": 1,
                        "backup_id": backup_id,
                        "created_at": datetime.now(UTC).strftime(
                            "%Y-%m-%dT%H:%M:%S.%fZ"
                        ),
                        "backend": "lite",
                        "database": "local",
                        "schema": "memory",
                        "migration_version": pair.generation,
                        "payload_name": "payload.dump",
                        "pg_dump_version": "not-applicable",
                        "server_version": "lite-v2",
                        "consistency": "lite_pair_generation",
                    },
                    payload_source=payload,
                )
        manifest = load_verified_backup_manifest(artifact, signing_key)
        if manifest.backup_id != backup_id:
            raise BackupIntegrityError("backup_publish_outcome_unknown")
        return manifest

    @staticmethod
    def _decode_backup_json(payload: bytes) -> Any:
        def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise BackupIntegrityError(_BACKUP_ARTIFACT_INVALID)
                result[key] = value
            return result

        try:
            return json.loads(payload.decode("utf-8"), object_pairs_hook=_pairs)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackupIntegrityError(_BACKUP_ARTIFACT_INVALID) from exc

    def restore_backup(self, artifact: Path, signing_key: bytes) -> None:
        """Replace the current Lite pair from one verified development snapshot."""
        self._require_development_backup()
        artifact_path = Path(artifact)
        try:
            with open_verified_backup_artifact(artifact_path, signing_key) as opened:
                manifest = opened.manifest
                if (
                    manifest.backend != "lite"
                    or manifest.consistency != "lite_pair_generation"
                ):
                    raise BackupIntegrityError(_BACKUP_ARTIFACT_INVALID)
                with tempfile.TemporaryDirectory(prefix=".lite-restore-") as restore_dir:
                    payload = Path(restore_dir) / "payload.dump"
                    opened.copy_payload_to(payload)
                    with tarfile.open(payload, mode="r:") as archive:
                        members = archive.getmembers()
                        if [member.name for member in members] != [
                            "memory.json",
                            "changelog.json",
                        ]:
                            raise BackupIntegrityError(_BACKUP_ARTIFACT_INVALID)
                        if any(
                            not member.isfile() or member.size < 0 for member in members
                        ):
                            raise BackupIntegrityError(_BACKUP_ARTIFACT_INVALID)
                        extracted = []
                        for member in members:
                            source = archive.extractfile(member)
                            if source is None:
                                raise BackupIntegrityError(_BACKUP_ARTIFACT_INVALID)
                            data = source.read(member.size + 1)
                            if len(data) != member.size:
                                raise BackupIntegrityError(_BACKUP_ARTIFACT_INVALID)
                            extracted.append(self._decode_backup_json(data))
        except BackupIntegrityError:
            raise
        except (OSError, tarfile.TarError) as exc:
            raise BackupIntegrityError(_BACKUP_ARTIFACT_INVALID) from exc

        restored = self._durability._decode_pair(extracted[0], extracted[1])
        self._durability._validate_semantics(restored)
        with self._durability.writer_lock():
            base = self._durability._load_authoritative_locked()
            target = LitePair(
                memory=copy.deepcopy(restored.memory),
                changelog=copy.deepcopy(restored.changelog),
                generation=base.generation + 1,
                transaction_id=uuid.uuid4().hex,
            )
            self._decode_pair(target)
            # The flock has been held continuously since ``base`` was read.
            committed = self._durability.commit_locked(base, target, base_verified=True)
            if _sqlite_write_authority():
                # The restore IS a commit: mirror base -> restored into the
                # SQLite authority too, or a rw-mode restart would read the
                # pre-restore rows back out of the authority DB and undo
                # the restore (external review: lateral consistency).
                self._sqlite_authoritative_commit(base, committed, replace_all=True)
            self._publish_pair(committed)
            discard_projection(self._path)
            self._fts_index.rebuild()

    # ── Public: Durable sync repository ────────────────────────────

    @property
    def schema_version(self) -> int:
        return 2

    def sync_page(
        self,
        remote_id: str,
        consumer_id: str,
        cursor: SyncCursorClaims | None,
        limit: int,
    ) -> SyncPage:
        return self._sync_repository.sync_page(remote_id, consumer_id, cursor, limit)

    def sync_create_snapshot(
        self,
        remote_id: str,
        consumer_id: str,
        request_id: str,
        limit: int,
    ) -> SyncSnapshotPage:
        return self._sync_repository.sync_create_snapshot(
            remote_id, consumer_id, request_id, limit
        )

    def sync_snapshot_page(
        self,
        remote_id: str,
        consumer_id: str,
        cursor: SyncCursorClaims,
        limit: int,
    ) -> SyncSnapshotPage:
        return self._sync_repository.sync_snapshot_page(
            remote_id, consumer_id, cursor, limit
        )

    def sync_apply_batch(self, batch: SyncBatch) -> SyncBatchResult:
        return self._sync_repository.sync_apply_batch(batch)

    def sync_apply_page(self, remote_id: str, page: SyncPage) -> SyncApplyResult:
        return self._sync_repository.sync_apply_page(remote_id, page)

    def sync_register_target(self, target_id: str, *, bootstrap: str = "future") -> None:
        self._sync_repository.sync_register_target(target_id, bootstrap=bootstrap)

    def sync_claim(
        self,
        target_id: str,
        *,
        limit: int,
        lease_seconds: int,
    ) -> list[SyncDelivery]:
        return self._sync_repository.sync_claim(
            target_id, limit=limit, lease_seconds=lease_seconds
        )

    def sync_ack(self, delivery: SyncDelivery, receipt: SyncReceipt) -> None:
        self._sync_repository.sync_ack(delivery, receipt)

    def sync_ack_batch(
        self,
        deliveries: list[SyncDelivery],
        receipts: tuple[SyncReceipt, ...],
    ) -> None:
        self._sync_repository.sync_ack_batch(deliveries, receipts)

    def sync_fail(self, delivery: SyncDelivery, error_code: str, now: datetime) -> None:
        self._sync_repository.sync_fail(delivery, error_code, now)

    def sync_dead_letter(
        self, delivery: SyncDelivery, error_code: str, now: datetime
    ) -> None:
        self._sync_repository.sync_dead_letter(delivery, error_code, now)

    def sync_replay_dead_letter(self, target_id: str, event_id: str) -> bool:
        return self._sync_repository.sync_replay_dead_letter(target_id, event_id)

    def sync_list_dead_letters(self, *, limit: int) -> list[SyncDeadLetterEntry]:
        return self._sync_repository.sync_list_dead_letters(limit=limit)

    def sync_set_target_enabled(self, target_id: str, enabled: bool) -> None:
        self._sync_repository.sync_set_target_enabled(target_id, enabled)

    def sync_compact(self, now: datetime, *, limit: int) -> int:
        return self._sync_repository.sync_compact(now, limit=limit)

    def sync_status(self) -> SyncStatus:
        return self._sync_repository.sync_status()

    def sync_dispatch_status(self) -> SyncStatus:
        return self._sync_repository.sync_dispatch_status()

    def _commit_sync_changes(
        self,
        *,
        nodes: list[tuple[Any, SyncNodeType, SyncOperation]] | None = None,
        edges: list[tuple[GraphEdge, Function, SyncOperation]] | None = None,
        paragraphs: list[tuple[dict, SyncOperation]] | None = None,
    ) -> None:
        """Capture business changes and publish one pair or restore the base.

        ``paragraphs`` entries are raw-paragraph row snapshots (dicts) for
        the ADR-013 Stage 3 sync surface; identity-less legacy rows are
        skipped by the capture layer (sync requires bound identity).
        """
        try:
            for edge, scope_node, operation in edges or []:
                if operation is SyncOperation.TOMBSTONE:
                    self._sync_repository.capture_edge(
                        edge, scope_node=scope_node, operation=operation
                    )
            for node, node_type, operation in nodes or []:
                if operation is SyncOperation.TOMBSTONE:
                    self._sync_repository.capture_node(
                        node, node_type=node_type, operation=operation
                    )
            for row, operation in paragraphs or []:
                self._sync_repository.capture_paragraph_row(row, operation=operation)
            for node, node_type, operation in nodes or []:
                if operation is SyncOperation.UPSERT:
                    self._sync_repository.capture_node(
                        node, node_type=node_type, operation=operation
                    )
            for edge, scope_node, operation in edges or []:
                if operation is SyncOperation.UPSERT:
                    self._sync_repository.capture_edge(
                        edge, scope_node=scope_node, operation=operation
                    )
            self._commit_current_state()
        except BaseException:
            try:
                if self._commit_defer_depth > 0:
                    # Batching: keep the batch's consistent prefix resident —
                    # the outermost deferred_commit() exit owns the durable
                    # decision, and its full decode/digest audit stays
                    # fail-closed against any half-applied mutation.
                    logger.debug("skipping mutation reload under deferred_commit")
                else:
                    self._reload_for_mutation(force=True)
            except BaseException as exc:  # noqa: BLE001 - shutdown/cleanup semantics; primary error stays authoritative
                logger.debug("suppressed BaseException in cleanup/degradation path: %s", exc)
            raise

    # ── Public: Write ───────────────────────────────────────────────

    def add(self, func: Function, source: SourceDocument) -> None:
        """Add under one cross-process critical section (no lost update)."""
        with self._durability.writer_lock():
            try:
                self._add_unlocked(func, source)
            except BaseException:
                # See _with_writer_lock: never let a speculative mutation
                # survive behind the fingerprint short-circuit — except
                # under deferred_commit, where the batch's consistent
                # prefix must survive for the outermost exit to revalidate.
                if self._commit_defer_depth > 0:
                    logger.debug("keeping resident prefix after add failure under deferred_commit")
                else:
                    self._pair_fingerprint = None
                    self._committed_pair = None
                    self._committed_record = None
                raise

    def _add_unlocked(self, func: Function, source: SourceDocument) -> None:
        self._reload_for_mutation()
        func, source = copy.deepcopy(func), copy.deepcopy(source)
        self._validate_resident_graph()
        if not isinstance(func, Function):
            raise ValueError(_ONLY_FUNCTION_NODES.format(backend="LiteMemoryStore"))  # noqa: TRY004 - exact-type check is deliberate (blocks bool/int equivalence and subclass bypass)
        # Dataclasses are mutable: revalidate here so a caller cannot mutate
        # an otherwise valid Function into GraphBuilder's virtual namespace.
        validate_func_id(func.id)
        validate_domain(func.domain)
        # Every incoming node is fully validated at the mutation boundary
        # (the same read-side rules the decode audit enforces), so the
        # commit-time audits only guard unchanged members against
        # serializer regressions.
        try:
            _validate_function_for_read(func)
        except ValueError as exc:
            raise LiteStorageIntegrityError(
                "invalid Lite target payload before durable decision"
            ) from exc
        norm = _normalize_name(func.name_normalized or func.name)
        existing_id = self._name_index.get(norm)

        if existing_id and existing_id in self._functions:
            existing = self._functions[existing_id]
            # Merge FieldValues
            existing.trigger = _merge_field_values(existing.trigger, func.trigger)
            existing.condition = _merge_field_values(existing.condition, func.condition)
            existing.action = _merge_field_values(existing.action, func.action)
            existing.benefit = _merge_field_values(existing.benefit, func.benefit)
            # Merge source paragraphs
            for sp in func.source_paragraphs:
                if sp not in existing.source_paragraphs:
                    existing.source_paragraphs.append(sp)
            existing.updated_at = datetime.now(UTC).isoformat()
            existing.version += 1
            # Carry lifecycle fields from the incoming node (promote /
            # share_with re-add): the merge above intentionally keeps the
            # existing FieldValues, but tier, visibility, provenance, and
            # namespace grants must survive or promotion silently no-ops
            # (S3 fix).
            if func.knowledge_tier is not None:
                existing.knowledge_tier = func.knowledge_tier
            if func.visibility is not None:
                existing.visibility = func.visibility
            if func.provenance:
                merged_provenance = dict(existing.provenance or {})
                merged_provenance.update(func.provenance)
                existing.provenance = merged_provenance
            if func.namespace:
                merged_namespace = dict(existing.namespace or {})
                merged_namespace.update(func.namespace)
                existing.namespace = merged_namespace

            self._changelog.append(
                ChangelogEvent(
                    func_id=existing.id,
                    timestamp=datetime.now(UTC),
                    event_type="updated",
                    description="Merged fields from source",
                    source=getattr(source, "source_path", None) or getattr(source, "url", "") or "",
                    actor="system",
                )
            )
        else:
            self._functions[func.id] = func
            self._name_index[norm] = func.id
            self._index_resident_function(func)

            self._changelog.append(
                ChangelogEvent(
                    func_id=func.id,
                    timestamp=datetime.now(UTC),
                    event_type="created",
                    description=f"Created function: {func.name}",
                    source=getattr(source, "source_path", None) or getattr(source, "url", "") or "",
                    actor="system",
                )
            )

        persisted = self._functions[existing_id] if existing_id else self._functions[func.id]
        self._commit_sync_changes(
            nodes=[(persisted, SyncNodeType.FUNCTION, SyncOperation.UPSERT)]
        )

    def add_batch(
        self,
        funcs: list[Function],
        sources: list[SourceDocument],
    ) -> BatchResult:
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

    @_with_writer_lock
    def add_observation(self, observation: Observation) -> None:
        self._reload_for_mutation()
        observation = copy.deepcopy(observation)
        self._validate_resident_graph()
        self._observations.append(observation)
        self._commit_sync_changes(
            nodes=[(observation, SyncNodeType.OBSERVATION, SyncOperation.UPSERT)]
        )

    # ── Fact / Preference (optional MemoryStore extensions) ─────────

    @_with_writer_lock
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
        """Persist verbatim paragraphs into the raw layer (ADR-013 S2).

        Upsert by the deterministic content-addressed id (namespaced by
        the same *source_hint* the node builders use, so
        ``source_paragraphs`` references resolve); identical text written
        twice maps to one row. Rows never participate in prune; the write
        commits through the normal pair machinery (deferred batching
        included). F2b write-side: when MEMPLEX_TRUST_TIER2_CAP is set,
        unconsolidated tier<=2 rows are bounded (see
        :meth:`_enforce_tier2_paragraph_cap`).

        P0 identity binding (2026-10): a NEW row carries the writing
        context's ACL identity (flat fields plus the ``memplex_*``
        namespace copies ``is_node_visible`` reads through
        ``_RawParagraphView``), so an authenticated runtime recalls its
        own paragraphs under the same boundary as typed nodes.
        First-write bind wins: re-observing identical text never
        re-stamps an existing row, and identity-less legacy rows stay
        local-development-only - fail-closed, never widened.
        """
        self._reload_for_mutation()
        # Identity sources, unioned: the service kwargs path (P0 binding)
        # and the authorization-context bind (context-revalidation path).
        # Explicit kwargs win when both are supplied; neither may widen a
        # legacy identity-less row (replay keeps first-write identity).
        identity: dict[str, Any] = {}
        if authorization is not None:
            # Only newly written rows gain actual write-boundary identity.
            # Replay must never adopt or widen a legacy identity-less row.
            bound = bind_node_identity(Fact(), authorization, visibility=visibility or "workspace")
            identity = {key: getattr(bound, key) for key in (
                "tenant_id", "owner_subject_id", "owner", "workspace_id", "visibility",
                "origin_session", "provenance", "namespace",
            )}
        if tenant_id is not None:
            identity["tenant_id"] = tenant_id
        if owner_subject_id is not None:
            identity["owner_subject_id"] = owner_subject_id
        if workspace_id is not None:
            identity["workspace_id"] = workspace_id
        if visibility is not None:
            identity["visibility"] = visibility
        merged_namespace: dict[str, Any] = dict(identity.get("namespace") or {})
        if tenant_id:
            merged_namespace["memplex_tenant_id"] = tenant_id
        if owner_subject_id:
            merged_namespace["memplex_subject_id"] = owner_subject_id
        if workspace_id:
            merged_namespace["memplex_workspace_id"] = workspace_id
        if visibility:
            merged_namespace["memplex_visibility"] = visibility
        if source_agent:
            merged_namespace["memplex_source_agent"] = source_agent
        if merged_namespace:
            identity["namespace"] = merged_namespace
        # A plain write can lack a host session ID. Its ordered paragraphs
        # still form one source document, including after replay or restart.
        from memplex.models.paragraph import persisted_paragraph_id, source_document_id

        identity["provenance"] = {**identity.get("provenance", {}), "source_document_id": source_document_id(source_hint, paragraphs)}
        now = datetime.now(UTC).isoformat()

        touched_ids: list[str] = []
        for para in paragraphs:
            raw_text = (getattr(para, "raw_text", "") or "").strip()
            if not raw_text:
                continue
            row_id = persisted_paragraph_id(source_hint, getattr(para, "id", ""), raw_text)
            existing = self._paragraphs.get(row_id)
            if existing is not None and existing.get("raw_text") == raw_text:
                # F3 observation counter: identical text re-observed from
                # the same source bumps the count instead of writing a
                # duplicate row (content-addressed dedup); the first
                # observed timestamp and identity binding are kept.
                existing["observation_count"] = int(existing.get("observation_count", 1)) + 1
                existing["last_observed_at"] = now
                touched_ids.append(row_id)
                continue
            row_payload: dict[str, Any] = {
                **identity,
                "id": row_id,
                "raw_text": raw_text,
                "trust_tier": int(trust_tier),
                "created_at": now,
                "source": (getattr(para, "source", "") or "")[:200],
                "observation_count": 1,
                "last_observed_at": now,
            }
            if getattr(para, "is_trajectory", False):
                row_payload["is_trajectory"] = True
            self._paragraphs[row_id] = row_payload
            touched_ids.append(row_id)
        self._enforce_tier2_paragraph_cap()
        # ADR-013 Stage 3: paragraph writes ride the sync change capture
        # (identity-less legacy rows are skipped inside the capture layer).
        # Rows evicted by the tier-2 cap above are no longer resident and
        # therefore not captured as upserts.
        touched_rows = [dict(self._paragraphs[i]) for i in touched_ids if i in self._paragraphs]
        self._commit_sync_changes(
            paragraphs=[(row, SyncOperation.UPSERT) for row in touched_rows]
        )

    def _enforce_tier2_paragraph_cap(self) -> None:
        """ADR-013 F2b write-side: bound low-trust occupancy of the store.

        MEMPLEX_TRUST_TIER2_CAP limits how many unconsolidated tier<=2
        paragraph rows the store may hold; rows past the cap are evicted
        oldest-first inside the same commit, so a flood cannot grow the
        episodic layer without bound. Rows stamped ``consolidated_into``
        by the F3 pass are sustained and exempt. 0/unset/parse-failure =
        no cap. Lite-only, matching the read-side quota's documented
        scope (the postgres backend has no trust-weight mechanism).
        """
        cap = _shared_trust_tier2_cap()
        if cap <= 0:
            return
        tier2 = [
            row
            for row in self._paragraphs.values()
            if int(row.get("trust_tier", 3)) <= 2 and not row.get("consolidated_into")
        ]
        if len(tier2) <= cap:
            return
        tier2.sort(key=lambda r: str(r.get("created_at") or ""))
        for row in tier2[: len(tier2) - cap]:
            self._paragraphs.pop(row["id"], None)

    def add_fact(self, fact: Fact) -> None:
        """Persist a Fact (upsert by id); records a changelog entry.

        LWW sync semantics: an incoming ``updated_at`` (source timestamp)
        is preserved -- only a missing one is filled with now, matching
        the Function write path.
        """
        self._reload_for_mutation()
        fact = copy.deepcopy(fact)
        self._validate_resident_graph()
        event_type = "updated" if fact.id in self._facts else "created"
        now = datetime.now(UTC).isoformat()
        if not fact.created_at:
            fact.created_at = now
        if not fact.updated_at:
            fact.updated_at = now
        self._facts[fact.id] = fact
        self._changelog.append(
            ChangelogEvent(
                func_id=fact.id,
                timestamp=datetime.now(UTC),
                event_type=event_type,
                description=f"{event_type.capitalize()} fact: {fact.name or fact.subject}",
                source="",
                actor="system",
            )
        )
        self._commit_sync_changes(
            nodes=[(fact, SyncNodeType.FACT, SyncOperation.UPSERT)]
        )

    @_with_writer_lock
    def add_preference(self, preference: Preference) -> None:
        """Persist a Preference (upsert by id); records a changelog entry.

        LWW sync semantics: an incoming ``updated_at`` (source timestamp)
        is preserved -- only a missing one is filled with now, matching
        the Function write path.
        """
        self._reload_for_mutation()
        preference = copy.deepcopy(preference)
        self._validate_resident_graph()
        event_type = "updated" if preference.id in self._preferences else "created"
        now = datetime.now(UTC).isoformat()
        if not preference.created_at:
            preference.created_at = now
        if not preference.updated_at:
            preference.updated_at = now
        self._preferences[preference.id] = preference
        self._changelog.append(
            ChangelogEvent(
                func_id=preference.id,
                timestamp=datetime.now(UTC),
                event_type=event_type,
                description=(
                    f"{event_type.capitalize()} preference: "
                    f"{preference.name or preference.aspect}"
                ),
                source="",
                actor="system",
            )
        )
        self._commit_sync_changes(
            nodes=[(preference, SyncNodeType.PREFERENCE, SyncOperation.UPSERT)]
        )

    @_with_writer_lock
    def get_fact(self, fact_id: str) -> Fact | None:
        self._refresh_for_read()
        return copy.deepcopy(self._facts.get(fact_id))

    @_with_writer_lock
    def get_preference(self, preference_id: str) -> Preference | None:
        self._refresh_for_read()
        return copy.deepcopy(self._preferences.get(preference_id))

    @_with_writer_lock
    def list_state_slot_nodes(
        self, slots: set[str], *, limit: int, personal: AuthorizationContext | None = None,
    ) -> list[MemoryNode]:
        """Copy only matching committed nodes, including recent writes beyond page one."""
        if not slots or limit < 1 or self._commit_defer_depth:
            return []
        self._refresh_for_read()
        nodes = chain(self._functions.values(), self._facts.values(), self._preferences.values())
        matches = (n for n in nodes if (n.namespace or {}).get("state_slot") in slots)
        if personal is not None:
            # Narrow the candidate pool *before* the cap. The normal read
            # authorization and source checks still run in the pipeline.
            matches = (n for n in matches if _personal_slot_candidate(n, personal))
        return copy.deepcopy(heapq.nlargest(
            limit, matches, key=lambda n: (n.updated_at or n.created_at or "", n.id),
        ))

    @_with_writer_lock
    def list_facts(
        self,
        offset: int = 0,
        limit: int = 1000,
        owner: str | None = None,
    ) -> list[Fact]:
        self._refresh_for_read()
        facts = list(self._facts.values())
        if owner is not None:
            facts = [f for f in facts if f.owner == owner]
        return copy.deepcopy(facts[offset : offset + limit])

    @_with_writer_lock
    def list_preferences(
        self,
        offset: int = 0,
        limit: int = 1000,
        owner: str | None = None,
    ) -> list[Preference]:
        self._refresh_for_read()
        prefs = list(self._preferences.values())
        if owner is not None:
            prefs = [p for p in prefs if p.owner == owner]
        return copy.deepcopy(prefs[offset : offset + limit])

    @_with_writer_lock
    def list_observations(
        self,
        offset: int = 0,
        limit: int = 1000,
        category: str | None = None,
        owner: str | None = None,
    ) -> list[Observation]:
        """Paginated Observation listing, optionally filtered by category/owner."""
        self._refresh_for_read()
        obs = list(self._observations)
        if category is not None:
            obs = [o for o in obs if o.category == category]
        if owner is not None:
            obs = [o for o in obs if o.owner == owner]
        return copy.deepcopy(obs[offset : offset + limit])

    @_with_writer_lock
    def get_observation(self, observation_id: str) -> Observation | None:
        self._refresh_for_read()
        # Ordinary getters retain their established resident semantics during
        # a deferred batch. Final context reads exclude that batch entirely.
        if self._commit_defer_depth > 0:
            return copy.deepcopy(
                next((item for item in self._observations if item.id == observation_id), None)
            )
        return copy.deepcopy(self._observations_by_id.get(observation_id))

    @_with_writer_lock
    def delete_fact(self, fact_id: str) -> None:
        self._reload_for_mutation()
        self._validate_resident_graph()
        if fact_id in self._facts:
            fact = self._facts.pop(fact_id)
            self._commit_sync_changes(
                nodes=[(fact, SyncNodeType.FACT, SyncOperation.TOMBSTONE)]
            )

    @_with_writer_lock
    def delete_preference(self, preference_id: str) -> None:
        self._reload_for_mutation()
        self._validate_resident_graph()
        if preference_id in self._preferences:
            preference = self._preferences.pop(preference_id)
            self._commit_sync_changes(
                nodes=[
                    (preference, SyncNodeType.PREFERENCE, SyncOperation.TOMBSTONE)
                ]
            )

    @_with_writer_lock
    def delete_observation(self, observation_id: str) -> None:
        self._reload_for_mutation()
        self._validate_resident_graph()
        observation = next(
            (item for item in self._observations if item.id == observation_id),
            None,
        )
        if observation is None:
            return
        self._observations = [
            item for item in self._observations if item.id != observation_id
        ]
        self._commit_sync_changes(
            nodes=[
                (observation, SyncNodeType.OBSERVATION, SyncOperation.TOMBSTONE)
            ]
        )

    @_with_writer_lock
    def delete_paragraph(self, para_id: str) -> bool:
        """Delete one raw-paragraph row (ADR-013 Stage 3 privacy path).

        Previously the raw layer had no public deletion surface: typed
        nodes were deletable while their verbatim source rows persisted
        forever. Returns whether a row was removed; the tombstone rides
        the sync capture (identity-less legacy rows are skipped there).
        """
        self._reload_for_mutation()
        row = self._paragraphs.pop(para_id, None)
        if row is None:
            return False
        self._commit_sync_changes(
            paragraphs=[(row, SyncOperation.TOMBSTONE)]
        )
        return True

    @_with_writer_lock
    def mark_paragraphs_superseded(
        self,
        paragraph_ids: Sequence[str],
        stamp: str,
        *,
        superseded_by: str | None = None,
    ) -> int:
        """Stamp referenced raw paragraphs as premise-superseded and commit."""
        if not paragraph_ids or not stamp:
            return 0
        self._reload_for_mutation()
        updated = 0
        for pid in dict.fromkeys(paragraph_ids):
            row = self._paragraphs.get(pid)
            if row is not None:
                row["premise_superseded"] = stamp
                if superseded_by:
                    row["superseded_by"] = superseded_by
                updated += 1
        if updated > 0:
            self._commit_current_state()
        return updated

    @_with_writer_lock
    def list_paragraphs(self, limit: int = 5000) -> dict[str, dict[str, Any]]:
        """Return bounded copies of resident raw paragraphs keyed by ID."""
        self._refresh_for_read()
        cap = max(0, int(limit))
        return {
            pid: copy.deepcopy(row)
            for pid, row in islice(self._paragraphs.items(), cap)
        }

    @_with_writer_lock
    def mark_paragraphs_consolidated(self, mapping: Mapping[str, str]) -> int:
        """Stamp referenced raw paragraphs as consolidated_into and commit."""
        if not mapping:
            return 0
        self._reload_for_mutation()
        updated = 0
        for pid, target_id in mapping.items():
            if not pid or not target_id:
                continue
            row = self._paragraphs.get(pid)
            target = str(target_id)
            if row is not None and row.get("consolidated_into") != target:
                row["consolidated_into"] = target
                updated += 1
        if updated > 0:
            self._commit_current_state()
        return updated

    @_with_writer_lock
    def evict_paragraphs(self, paragraph_ids: Sequence[str]) -> int:
        """Remove specified raw paragraphs and commit."""
        if not paragraph_ids:
            return 0
        self._reload_for_mutation()
        removed = 0
        for pid in dict.fromkeys(paragraph_ids):
            if pid and self._paragraphs.pop(pid, None) is not None:
                removed += 1
        if removed > 0:
            self._commit_current_state()
        return removed

    @_with_writer_lock
    def increment_access(self, func_id: str) -> None:
        self._reload_for_mutation()
        self._validate_resident_graph()
        func = self._functions.get(func_id)
        if func is None:
            return
        func.access_count += 1
        func.last_accessed_at = datetime.now(UTC).isoformat()
        self._skip_fts_invalidation = True
        try:
            self._commit_sync_changes(
                nodes=[(func, SyncNodeType.FUNCTION, SyncOperation.UPSERT)]
            )
        finally:
            self._skip_fts_invalidation = False

    def _apply_pending_access_deltas(self) -> list[Function]:
        """Re-apply buffered read-path access increments onto resident functions."""
        touched: list[Function] = []
        for func_id, (delta, ts) in self._pending_access_deltas.items():
            func = self._functions.get(func_id)
            if func is None:
                continue
            func.access_count += delta
            if not func.last_accessed_at or ts > func.last_accessed_at:
                func.last_accessed_at = ts
            touched.append(func)
        return touched

    @_with_writer_lock
    def flush_pending_access(self) -> int:
        """Persist any coalesced read-path access_count increments durably."""
        if not self._pending_access_deltas:
            return 0
        self._reload_for_mutation()
        self._validate_resident_graph()
        touched = [
            self._functions[fid]
            for fid in self._pending_access_deltas
            if fid in self._functions
        ]
        if touched:
            self._skip_fts_invalidation = True
            try:
                self._commit_sync_changes(
                    nodes=[
                        (func, SyncNodeType.FUNCTION, SyncOperation.UPSERT)
                        for func in touched
                    ]
                )
            finally:
                self._skip_fts_invalidation = False
        self._pending_access_deltas.clear()
        self._pending_access_queries = 0
        return len(touched)

    @_with_writer_lock
    def increment_access_batch(self, func_ids: list[str]) -> None:
        """Update access_count for many funcs with a SINGLE persistence pass.

        Overrides the base default (which would call increment_access N
        times -> N full JSON rewrites). Critical for query latency: a
        query returning K results used to trigger K full-store writes;
        now it triggers one.
        """
        self._reload_for_mutation()
        self._validate_resident_graph()
        now = datetime.now(UTC).isoformat()
        touched_by_id: dict[str, Function] = {
            fid: self._functions[fid]
            for fid in self._pending_access_deltas
            if fid in self._functions
        }
        for func_id in func_ids:
            func = self._functions.get(func_id)
            if func is None:
                continue
            func.access_count += 1
            func.last_accessed_at = now
            touched_by_id[func.id] = func
        if touched_by_id:
            self._skip_fts_invalidation = True
            try:
                self._commit_sync_changes(
                    nodes=[
                        (func, SyncNodeType.FUNCTION, SyncOperation.UPSERT)
                        for func in touched_by_id.values()
                    ]
                )
            finally:
                self._skip_fts_invalidation = False
            self._pending_access_deltas.clear()
            self._pending_access_queries = 0

    @_with_writer_lock
    def record_query_access(self, func_ids: list[str]) -> None:
        """Record query-path frequency signals without stalling large JSON-pair reads.

        Small stores (<= 64 functions), SQLite rw-authority stores, and sync-
        capturing stores commit immediately via ``increment_access_batch``.
        Larger JSON-pair stores coalesce in-memory access deltas across up
        to 64 read queries — preserving deltas across peer reloads and flushing
        automatically on the next content write, every 64 queries, or on
        explicit ``flush_pending_access()`` / ``MemplexService.stop()``.
        """
        if not func_ids:
            return
        sync_active = (
            getattr(getattr(self, "_sync_repository", None), "_capture_policy", None) is not None
            and self._sync_repository._capture_policy.mode != "off"
        )
        if (
            _sqlite_write_authority()
            or sync_active
            or len(self._functions) <= 64
            or self._pending_access_queries >= 63
        ):
            self.increment_access_batch(func_ids)
            return
        self._refresh_for_read()
        now = datetime.now(UTC).isoformat()
        touched = False
        for func_id in func_ids:
            func = self._functions.get(func_id)
            if func is None:
                continue
            func.access_count += 1
            func.last_accessed_at = now
            prev_delta, _prev_ts = self._pending_access_deltas.get(func_id, (0, ""))
            self._pending_access_deltas[func_id] = (prev_delta + 1, now)
            touched = True
        if touched:
            self._pending_access_queries += 1

    # ── Public: Retrieval ───────────────────────────────────────────

    @_with_writer_lock
    def vector_search(self, text: str, top_k: int = 5) -> list[SearchResult]:
        """Hybrid search: FTS5/BM25+trigram fused with a semantic vector leg.

        The vector leg is the lite mirror of the postgres
        tsvector+pgvector hybrid: it activates only when an embedder was
        injected via :meth:`set_embedder`, embeds corpus documents lazily
        on first search, and fuses with the lexical leg by adding
        confidence-weighted normalized scores. Ties break by
        ``func_id`` deterministically. Without an embedder the behaviour
        is exactly the FTS path.
        """
        self._refresh_for_read()
        if self._paragraph_fusion_mode() == "primary":
            # Harness-composition mode: session-verbatim units rank in
            # their own pool (exactly how the benchmark harness's session
            # units rank among themselves), extraction nodes backfill
            # the leftover slots. This is the retrieval composition the
            # 0.8045-tier harness numbers were built on.
            para_hits = self._search_paragraphs(text, top_k)
            vector_para = self._vector_search_leg(text, top_k=top_k, paragraphs_only=True)
            merged = self._fuse_search_legs(
                [para_hits, vector_para], top_k, hashed_lexical=self._vector_index.hashed_lexical
            )
            if len(merged) < top_k:
                merged_ids = {r.func_id for r in merged}
                results = self._search_with_fallback(text, top_k=top_k)
                for result in results:
                    result.trust_tier = self._trust_of(result.func_id)
                merged.extend(
                    r for r in results if r.func_id not in merged_ids
                )
            for result in merged:
                if result.vector_cache is None:
                    result.vector_cache = copy.copy(self._vector_index.cached_vector(
                        result.func_id, result.summary
                    ))
            return self._enforce_trust_quota(
                self._premise_resolution(self._apply_trust_penalty(merged)), top_k
            )[:top_k]
        # F2b: a quota only has teeth on a competitive pool, so the
        # lexical leg over-fetches when a cap is active (BM25 is cheap;
        # the default path is byte-identical when the quota is off).
        fetch_k = top_k * 2 if self._trust_quota() >= 0 else top_k
        results = self._search_with_fallback(text, top_k=fetch_k)
        for result in results:
            result.trust_tier = self._trust_of(result.func_id)
        if not self._vector_index.enabled:
            return self._enforce_trust_quota(
                self._premise_resolution(self._apply_trust_penalty(results)), top_k
            )[:top_k]
        vector_results = self._vector_search_leg(text, top_k=top_k)
        if not vector_results:
            return self._enforce_trust_quota(
                self._premise_resolution(self._apply_trust_penalty(results)), top_k
            )[:top_k]
        legs: list[list[SearchResult]] = [results, vector_results]
        if os.environ.get("MEMPLEX_SPARSE_LEG") == "1":
            # bge-m3 sparse lexical leg: learned token weights complement
            # BM25 (morphology/multilingual) without a semantic model's
            # false friends. Fails closed to an empty leg.
            sparse_leg = self._sparse_search_leg(text, top_k)
            if sparse_leg:
                legs.append(sparse_leg)
        fused = self._fuse_search_legs(legs, fetch_k, hashed_lexical=self._vector_index.hashed_lexical)
        # Attach already-cached corpus vectors to the fused hits: the
        # retrieval layer's vector pre-fill (and the Reranker behind it)
        # otherwise re-embeds these same projections per query, which
        # was the dominant query-time cost on aggregate-task corpora.
        for result in fused:
            if result.vector_cache is None:
                result.vector_cache = copy.copy(self._vector_index.cached_vector(
                    result.func_id, result.summary
                ))
        resolved = self._enforce_trust_quota(
            self._premise_resolution(self._apply_trust_penalty(fused)), top_k
        )
        if self._paragraph_fusion_mode() == "fallback" and len(resolved) < top_k:
            # Fill leftover slots from the raw layer only: extraction
            # nodes keep their ranks, paragraphs backstop thin pools.
            seen_ids = {r.func_id for r in resolved}
            fills = self._search_paragraphs(text, top_k)
            for fill in fills:
                if len(resolved) >= top_k:
                    break
                if fill.func_id not in seen_ids:
                    resolved.append(fill)
                    seen_ids.add(fill.func_id)
            # Fills can carry tier-2 paragraphs; re-apply the cap so the
            # quota contract holds after backstopping.
            resolved = self._enforce_trust_quota(resolved, top_k)
        return resolved

    @staticmethod
    def _premise_resolution(results: list[SearchResult]) -> list[SearchResult]:
        """B2 premise resistance: later evidence outranks earlier within
        a near-duplicate topic group.

        The STALE baseline (resolved 0/25) showed the memory layer never
        resolves implicit invalidation - both the stale and the fresh
        value reach recall and correctness is outsourced to the model.
        This step groups lexically-similar hits (token-set overlap or
        cached-vector cosine) and halves the score of the older member,
        so the newer observation ranks first. Off by default
        (MEMPLEX_PREMISE_RESOLUTION=1 enables): measured ineffective on
        the STALE-style baseline (new-before-old 0.04-0.12 across
        tfidf/bge-m3 profiles) - implicit invalidation needs
        inference-level resolution, not ranking rules.
        """
        enabled = os.environ.get("MEMPLEX_PREMISE_RESOLUTION", "0")
        if enabled in {"0", "false", "False"} or len(results) < 2:
            return results

        def _tokens(text: str) -> set[str]:
            return {
                t for t in re.split(r"[^\w]+", (text or "").lower()) if len(t) > 2
            }

        def _ts(result: SearchResult) -> str:
            return str(result.updated_at or result.created_at or "")

        token_sets = [_tokens(r.summary) for r in results]
        vectors = [getattr(r, "vector_cache", None) for r in results]

        def _same_topic(i: int, j: int) -> bool:
            # Lexical overlap or cached-vector cosine: implicit
            # invalidation pairs are semantically close but lexically
            # distant ("I live in Berlin" vs "moving boxes arrived in
            # Vienna"), so the semantic signal does the grouping work.
            a, b = token_sets[i], token_sets[j]
            if a and b:
                union = a | b
                if len(a & b) / len(union) >= 0.2:
                    return True
            va, vb = vectors[i], vectors[j]
            if va and vb and len(va) == len(vb):
                dot = sum(x * y for x, y in zip(va, vb))
                na = sum(x * x for x in va) ** 0.5
                nb = sum(x * x for x in vb) ** 0.5
                if na > 0 and nb > 0 and dot / (na * nb) >= 0.75:
                    return True
            return False

        for i in range(len(results)):
            for j in range(i + 1, len(results)):
                if not _same_topic(i, j):
                    continue
                ti, tj = _ts(results[i]), _ts(results[j])
                if tj > ti:
                    results[i].relevance_score *= 0.5
                elif ti > tj:
                    results[j].relevance_score *= 0.5
        results.sort(key=lambda r: (-r.relevance_score, r.func_id))
        return results

    @staticmethod
    def _apply_trust_penalty(results: list[SearchResult]) -> list[SearchResult]:
        """ADR-013: low-trust tiers cannot out-rank the user's history.

        Multiplies the relevance of tier<=2 results by a configurable
        penalty (MEMPLEX_TRUST_PENALTY, default 0.5; 0 disables) and
        re-sorts; equal scores tie-break by func_id for determinism.
        Attribution: results carry the tier of the leg that surfaced
        them; the FTS leg's results inherit via ``_trust_of`` below.
        """
        return _shared_apply_trust_penalty(results)

    @staticmethod
    def _trust_quota() -> int:
        """ADR-013 F2b: the active low-trust window cap, or -1 when off.

        MEMPLEX_TRUST_QUOTA=0..n bounds tier<=2 occupancy of the top-k
        window; unset, negative, or an unparsable value = no cap.
        """
        return _shared_trust_quota()

    @staticmethod
    def _enforce_trust_quota(results: list[SearchResult], top_k: int) -> list[SearchResult]:
        """ADR-013 F2b: bound low-trust occupancy of the top-k window.

        MEMPLEX_TRUST_QUOTA caps how many tier<=2 results may hold a slot
        in the top-k window. Excess low-tier hits leave the window even
        when that shortens the result set below top_k - containment is
        bought with recall, which is the point: a flood cannot crowd the
        window, while a store with few low-tier items is unaffected.
        Unset, negative, or a parse failure = no cap (identity), so the
        shipped default path is byte-identical. The quota bounds attacker
        occupancy (flooding); it does not separate a laundered item from
        a legitimate one, which stays with premise resolution and the
        penalty. Paragraph fills that backstop a thin window in fallback
        mode are re-enforced by their caller.
        """
        return _shared_enforce_trust_quota(results, top_k)

    @staticmethod
    def _premise_superseded(node: Any) -> bool:
        """B1 inference-level resolution: nodes stamped premise_superseded
        by the maintenance pass leave the retrieval surface."""
        namespace = getattr(node, "namespace", None)
        return isinstance(namespace, dict) and bool(namespace.get("premise_superseded"))

    def _premise_superseded_node_id(self, node_id: str) -> bool:
        """Resolve the id against every searchable collection (typed nodes
        and raw paragraphs) for legs that return ids rather than objects."""
        node = (
            self._functions.get(node_id)
            or self._facts.get(node_id)
            or self._preferences.get(node_id)
        )
        if node is not None:
            return self._premise_superseded(node)
        para = self._paragraphs.get(node_id)
        return para is not None and bool(para.get("premise_superseded"))

    def _trust_of(self, func_id: str) -> int:
        node = (
            self._functions.get(func_id)
            or self._facts.get(func_id)
            or self._preferences.get(func_id)
        )
        if node is not None:
            return getattr(node, "trust_tier", 3)
        para = self._paragraphs.get(func_id)
        return int(para.get("trust_tier", 3)) if para is not None else 3

    def set_embedder(self, embedder: Any) -> None:
        """Inject (or replace) the embedder powering the vector search leg.

        Duck-typed mirror of the postgres backend's ``set_embedder``: the
        shared service layer injects its EmbeddingService after store
        construction, so swapping the embedding model drops cached
        vectors from the previous model.
        """
        self._embedder = embedder
        self._vector_index.set_embedder(embedder)
        self._vector_snapshot = VectorSnapshot.for_store(self._path, embedder)

    def _historical_source_paragraphs(self) -> set[str]:
        """Raw evidence survives edits but is no longer a current answer body.

        Two authorship paths demote a paragraph to historical: an explicit
        Function role edit (``memplex_role_updates``), and a Fact or
        Preference superseded by bi-temporal conflict resolution
        (``invalid_at`` set) - the replacement fact carries the current
        answer, so the superseded capture's verbatim paragraph must not
        resurface as a current body now that paragraphs resolve through
        the runtime namespace filter.
        """
        historical = {
            source_id
            for func in self._functions.values()
            if func.attributes.get("memplex_role_updates")
            for source_id in func.source_paragraphs
        }
        historical.update(
            source_id
            for node in (*self._facts.values(), *self._preferences.values())
            if getattr(node, "invalid_at", None)
            and not (
                isinstance(getattr(node, "namespace", None), dict)
                and node.namespace.get("trajectory_kind") == "env_state"
            )
            for source_id in getattr(node, "source_paragraphs", None) or []
        )
        return historical

    def _search_generation_token(self) -> tuple[int, int, int, int]:
        """Compact state token for O(1) FTS5 unchanged-read short-circuit."""
        return (
            self._content_version,
            len(self._functions),
            len(self._facts),
            len(self._preferences),
        )

    @staticmethod
    def _superseded_by_id(node_or_row: Any) -> str | None:
        """Return the forward ``superseded_by`` target ID if set on *node_or_row*."""
        if isinstance(node_or_row, dict):
            raw = node_or_row.get("superseded_by")
            return raw if isinstance(raw, str) and raw else None
        namespace = getattr(node_or_row, "namespace", None)
        if isinstance(namespace, dict):
            raw = namespace.get("superseded_by")
            return raw if isinstance(raw, str) and raw else None
        return None

    def _lookup_searchable_node(self, node_id: str) -> Any | None:
        return (
            self._functions.get(node_id)
            or self._facts.get(node_id)
            or self._preferences.get(node_id)
            or self._paragraphs.get(node_id)
        )

    @staticmethod
    def _superseded_overfetch_k(top_k: int, extra_count: int, pool_size: int) -> int:
        """Bound candidate over-fetch so dead/cyclic or demoted rows cannot starve live hits."""
        if top_k <= 0 or pool_size <= 0:
            return 0
        if extra_count <= 0:
            return min(pool_size, top_k)
        return min(pool_size, top_k + min(extra_count, max(top_k * 4, 32)))

    def _resolve_superseded_head(
        self, node_id: str, *, historical: set[str] | None = None
    ) -> tuple[str, Any] | None:
        """Follow a bounded, cycle-safe ``superseded_by`` chain to a live head node."""
        visited: set[str] = {node_id}
        current = self._lookup_searchable_node(node_id)
        if current is None:
            return None
        next_id = self._superseded_by_id(current)
        for _ in range(8):
            if not next_id or next_id in visited:
                return None
            visited.add(next_id)
            target = self._lookup_searchable_node(next_id)
            if target is None:
                return None
            if isinstance(target, dict):
                if historical is None:
                    historical = self._historical_source_paragraphs()
                is_non_live = bool(target.get("premise_superseded")) or next_id in historical
            else:
                is_non_live = self._premise_superseded(target) or bool(
                    getattr(target, "invalid_at", None)
                )
            if not is_non_live:
                return next_id, target
            next_id = self._superseded_by_id(target)
        return None

    def _build_search_result_for_node(
        self, node_id: str, node: Any, relevance_score: float
    ) -> SearchResult | None:
        if isinstance(node, Function):
            return SearchResult(
                func_id=node.id,
                name=node.name,
                domain=node.domain or "",
                relevance_score=relevance_score,
                summary=self._function_to_search_text(node),
                source_type=node.source_type,
                created_at=node.created_at,
                updated_at=node.updated_at,
                origin=node.origin_session or "",
                trust_tier=getattr(node, "trust_tier", 3),
            )
        if isinstance(node, (Fact, Preference)):
            node_text = self._fact_pref_to_search_text(node)
            return SearchResult(
                func_id=node.id,
                name=node.name or node_text[:50],
                domain=node.domain or "",
                relevance_score=relevance_score,
                summary=node_text,
                source_type=node.source_type,
                created_at=node.created_at,
                updated_at=node.updated_at,
                origin=node.origin_session or "",
                trust_tier=getattr(node, "trust_tier", 3),
            )
        if isinstance(node, dict) and node.get("raw_text") is not None:
            return SearchResult(
                func_id=node.get("id", node_id),
                name=str(node["raw_text"])[:50],
                domain="",
                relevance_score=relevance_score,
                summary=str(node["raw_text"]),
                source_type=SourceType.WIKI,
                created_at=node.get("created_at"),
                updated_at=node.get("created_at"),
                origin=str(node.get("origin_session") or ""),
                trust_tier=int(node.get("trust_tier", 3)),
            )
        return None

    def _resolve_superseded_results(self, results: list[SearchResult]) -> list[SearchResult]:
        """Drop stale superseded hits, forwarding any with a live ``superseded_by`` head."""
        by_id: dict[str, SearchResult] = {}
        order: list[str] = []
        historical: set[str] | None = None
        for hit in results:
            if not self._premise_superseded_node_id(hit.func_id):
                existing = by_id.get(hit.func_id)
                if existing is None:
                    by_id[hit.func_id] = hit
                    order.append(hit.func_id)
                elif hit.relevance_score > existing.relevance_score:
                    by_id[hit.func_id] = hit
                continue
            if historical is None and self._paragraphs:
                historical = self._historical_source_paragraphs()
            head = self._resolve_superseded_head(hit.func_id, historical=historical)
            if head is None:
                continue
            target_id, target_node = head
            redirected = self._build_search_result_for_node(
                target_id, target_node, hit.relevance_score
            )
            if redirected is None:
                continue
            existing = by_id.get(redirected.func_id)
            if existing is None:
                by_id[redirected.func_id] = redirected
                order.append(redirected.func_id)
            elif redirected.relevance_score > existing.relevance_score:
                by_id[redirected.func_id] = redirected
        return [by_id[fid] for fid in order]

    def _paragraph_semantic_documents(self) -> list[tuple[str, str]]:
        """Non-historical paragraphs eligible for semantic/sparse legs."""
        if not self._paragraphs:
            return []
        historical = self._historical_source_paragraphs()
        return [
            (row["id"], row["raw_text"])
            for row in self._paragraphs.values()
            if (not row.get("premise_superseded") or self._superseded_by_id(row))
            and row["id"] not in historical
        ]

    def _semantic_documents(self) -> list[tuple[str, str]]:
        """Document projection shared by the vector and sparse legs."""
        documents: list[tuple[str, str]] = [
            (func.id, self._function_to_search_text(func))
            for func in self._functions.values()
            if not self._premise_superseded(func) or self._superseded_by_id(func)
        ]
        nodes: dict[str, Any] = {**self._facts, **self._preferences}
        for node in nodes.values():
            if self._premise_superseded(node) and not self._superseded_by_id(node):
                continue
            documents.append((node.id, self._fact_pref_to_search_text(node)))
        # ADR-013 Stage 2: verbatim paragraphs join the semantic leg under
        # mixed/primary fusion; default fallback keeps them out of the
        # ranked pool (top-8 dilution evidence) and fills slots later.
        if self._paragraph_fusion_mode() in {"mixed", "primary"}:
            documents.extend(self._paragraph_semantic_documents())
        return documents

    def _vector_search_leg(
        self, text: str, top_k: int, *, paragraphs_only: bool = False
    ) -> list[SearchResult]:
        """Cosine-search every resident node's embedding for *text*.

        Covers Functions (search-text projection shared with the FTS
        sidecar) plus Facts and Preferences (projection shared with the
        pure-Python BM25 path), so low-lexical-overlap queries can reach
        typed memories the lexical legs structurally miss. Embedding
        failures degrade to an empty leg -- lexical results stand.
        """
        documents = (
            self._paragraph_semantic_documents()
            if paragraphs_only
            else self._semantic_documents()
        )
        if not documents:
            return []

        sup_count = sum(1 for doc_id, _ in documents if self._premise_superseded_node_id(doc_id))
        search_k = self._superseded_overfetch_k(top_k, sup_count, len(documents))
        snapshot = None if self._commit_defer_depth else self._vector_snapshot
        if snapshot is None:
            scores = self._vector_index.search(documents, text, search_k)
        else:
            scores = self._vector_index.search(documents, text, search_k, snapshot=snapshot)
        ranked = [
            (doc_id, sim)
            for doc_id, sim in scores
            if sim > 0.0
        ]
        if not ranked:
            return []
        resolved = self._resolve_superseded_results(self._results_from_ranked(ranked))
        resolved.sort(key=lambda r: (-r.relevance_score, r.func_id))
        return resolved[:top_k]

    def _sparse_search_leg(self, text: str, top_k: int) -> list[SearchResult]:
        """bge-m3 sparse lexical leg (MEMPLEX_SPARSE_LEG=1).

        Learned token-weight overlap complements BM25 (morphology,
        multilingual) without the dense leg's false friends; fails
        closed to an empty leg whenever the sparse backend is absent.
        """
        documents = self._semantic_documents()
        if not documents:
            return []
        sup_count = sum(1 for doc_id, _ in documents if self._premise_superseded_node_id(doc_id))
        search_k = self._superseded_overfetch_k(top_k, sup_count, len(documents))
        ranked = self._vector_index.sparse_search(documents, text, search_k)
        resolved = self._resolve_superseded_results(self._results_from_ranked(ranked))
        resolved.sort(key=lambda r: (-r.relevance_score, r.func_id))
        return resolved[:top_k]

    def _results_from_ranked(
        self, ranked: list[tuple[str, float]]
    ) -> list[SearchResult]:
        """Build SearchResults from (node_id, score) hits across every
        typed collection plus the raw paragraph layer."""
        nodes: dict[str, Any] = {**self._facts, **self._preferences}
        results: list[SearchResult] = []
        for node_id, similarity in ranked:
            func = self._functions.get(node_id)
            if func is not None:
                results.append(
                    SearchResult(
                        func_id=func.id,
                        name=func.name,
                        domain=func.domain or "",
                        relevance_score=similarity,
                        summary=self._function_to_search_text(func),
                        source_type=func.source_type,
                        created_at=func.created_at,
                        updated_at=func.updated_at,
                        origin=func.origin_session or "",
                        trust_tier=getattr(func, "trust_tier", 3),
                    )
                )
                continue
            node = nodes.get(node_id)
            if node is not None:
                node_text = self._fact_pref_to_search_text(node)
                results.append(
                    SearchResult(
                        func_id=node.id,
                        name=node.name or node_text[:50],
                        domain=node.domain or "",
                        relevance_score=similarity,
                        summary=node_text,
                        source_type=node.source_type,
                        created_at=node.created_at,
                        updated_at=node.updated_at,
                        origin=node.origin_session or "",
                        trust_tier=getattr(node, "trust_tier", 3),
                    )
                )
                continue
            para = self._paragraphs.get(node_id)
            if para is not None:
                results.append(
                    SearchResult(
                        func_id=para["id"],
                        name=para["raw_text"][:50],
                        domain="",
                        relevance_score=similarity,
                        summary=para["raw_text"],
                        source_type=SourceType.WIKI,
                        created_at=para.get("created_at"),
                        updated_at=para.get("created_at"),
                        origin="",
                        trust_tier=int(para.get("trust_tier", 3)),
                    )
                )
        return results

    @staticmethod
    def _fuse_search_legs(
        legs: list[list[SearchResult]], top_k: int, *, hashed_lexical: bool = False
    ) -> list[SearchResult]:
        """Confidence-calibrated additive hybrid fusion across retrieval legs.

        Each leg normalizes by its maximum score and scales by a confidence
        factor (``min(1.0, (leg_max / 0.45) ** 2)``) so a weak noisy leg cannot
        tie with or evict a high-confidence lexical match. Documents confirmed
        by multiple legs sum their contributions, rewarding hybrid agreement;
        final scores normalize by the top fused score so rank-1 reaches 1.0,
        and ties break deterministically by ``func_id``.
        """
        best: dict[str, SearchResult] = {}
        best_single: dict[str, float] = {}
        fused: dict[str, float] = {}
        for position, leg in enumerate(legs):
            leg_max = max((r.relevance_score for r in leg), default=0.0)
            if leg_max <= 0.0:
                continue
            confidence = min(1.0, (leg_max / 0.45) ** 2)
            if position == 1 and hashed_lexical and fused:
                confidence *= lexical_hash_weight(hit.domain for pool in legs for hit in pool)
            for result in leg:
                if result.relevance_score <= 0.0:
                    continue
                contribution = confidence * (result.relevance_score / leg_max)
                fid = result.func_id
                fused[fid] = fused.get(fid, 0.0) + contribution
                if contribution > best_single.get(fid, -1.0):
                    best_single[fid] = contribution
                    best[fid] = result
        if not fused:
            return []
        max_fused = max(fused.values())
        norm = max_fused if max_fused > 0.0 else 1.0
        merged = [
            best[func_id]
            for func_id in sorted(fused, key=lambda fid: (-fused[fid], fid))
        ]
        for result in merged:
            result.relevance_score = fused[result.func_id] / norm
        return merged[:top_k]

    @_with_writer_lock
    def fts_search(self, text: str, top_k: int = 10) -> list[SearchResult]:
        """Local full-text search using FTS5 BM25, phrase, and trigram matching.

        Covers Functions (FTS5 sidecar / local fallback) plus Fact and
        Preference content (merged by relevance) and enforces the same
        ADR-013 trust penalty and quota as ``vector_search``.
        """
        self._refresh_for_read()
        fetch_k = top_k * 2 if self._trust_quota() >= 0 else top_k
        results = self._search_with_fallback(text, top_k=fetch_k)
        for result in results:
            result.trust_tier = self._trust_of(result.func_id)
        return self._enforce_trust_quota(
            self._apply_trust_penalty(results), top_k
        )[:top_k]

    @_with_writer_lock
    def filter(self, filters: SearchFilters) -> list[Function]:
        self._refresh_for_read()
        results: list[Function] = []
        for func in self._functions.values():
            if not self._matches_filter(func, filters):
                continue
            results.append(func)
        return copy.deepcopy(results)

    # ── Public: Read ────────────────────────────────────────────────

    @_with_writer_lock
    def get(self, func_id: str) -> Function | None:
        self._refresh_for_read()
        return copy.deepcopy(self._functions.get(func_id))

    @_with_writer_lock
    def read_context_nodes(
        self, memory_ids: Sequence[str]
    ) -> dict[str, MemoryNode | dict[str, Any]]:
        """Resolve committed sources without disturbing an in-flight batch."""
        if self._commit_defer_depth > 0:
            return {}
        self._refresh_for_read()
        nodes: dict[str, MemoryNode | dict[str, Any]] = {}
        historical = self._historical_source_paragraphs() if any(
            memory_id in self._paragraphs for memory_id in memory_ids
        ) else set()
        for memory_id in dict.fromkeys(memory_ids):
            node = (
                self._functions.get(memory_id)
                or self._facts.get(memory_id)
                or self._preferences.get(memory_id)
                or self._observations_by_id.get(memory_id)
                or self._paragraphs.get(memory_id)
            )
            if node is not None:
                snapshot = copy.deepcopy(node)
                if isinstance(snapshot, dict) and memory_id in historical:
                    # Current-body eligibility is separate from source
                    # existence/ACL: dependent nodes still resolve lineage.
                    snapshot["context_historical"] = True
                nodes[memory_id] = snapshot
        return nodes

    def _index_edge(self, edge: GraphEdge) -> None:
        node_ids = (edge.source,) if edge.source == edge.target else (edge.source, edge.target)
        for node_id in node_ids:
            self._edges_by_node.setdefault(node_id, {}).setdefault(edge.edge_type, []).append(
                edge
            )

    def _rebuild_edge_index(self) -> None:
        self._edges_by_node.clear()
        for edge in self._edges:
            self._index_edge(edge)

    @_with_writer_lock
    def get_neighbors(
        self,
        func_id: str,
        edge_types: list[str] | None = None,
        max_hops: int = 1,
        limit: int | None = None,
    ) -> list[Function]:
        self._refresh_for_read()
        if max_hops < 1 or (limit is not None and limit <= 0):
            return []

        # BFS over the maintained adjacency index. Query-time traversal never
        # scans the global edge list and stops as soon as the storage-level
        # candidate limit is reached.
        visited: set = {func_id}
        current_level = [func_id]
        neighbor_ids: list[str] = []

        for _ in range(max_hops):
            next_level: list[str] = []
            for fid in current_level:
                buckets = self._edges_by_node.get(fid, {})
                selected_types = edge_types if edge_types else list(buckets)
                for edge_type in selected_types:
                    for edge in buckets.get(edge_type, []):
                        neighbor_id = edge.target if edge.source == fid else edge.source
                        if neighbor_id in visited:
                            continue
                        visited.add(neighbor_id)
                        next_level.append(neighbor_id)
                        neighbor_ids.append(neighbor_id)
                        if limit is not None and len(neighbor_ids) >= limit:
                            return copy.deepcopy([
                                self._functions[nid]
                                for nid in neighbor_ids
                                if nid in self._functions
                            ])
            current_level = next_level
            if not current_level:
                break

        return copy.deepcopy([self._functions[fid] for fid in neighbor_ids if fid in self._functions])

    @_with_writer_lock
    def get_graph(self, func_ids: list[str] | None = None) -> GraphData:
        self._refresh_for_read()
        if func_ids is None:
            nodes = list(self._functions.values())
            edges = list(self._edges)
        else:
            id_set = set(func_ids)
            nodes = [self._functions[fid] for fid in func_ids if fid in self._functions]
            edges = [e for e in self._edges if e.source in id_set or e.target in id_set]
        return copy.deepcopy(GraphData(nodes=nodes, edges=edges))

    @_with_writer_lock
    def get_timeline(self, func_id: str, limit: int = 20) -> list[ChangelogEvent]:
        self._refresh_for_read()
        return self._changelog.get_timeline(func_id, limit)

    @_with_writer_lock
    def count_functions(self) -> int:
        self._refresh_for_read()
        return len(self._functions)

    @_with_writer_lock
    def list_functions(
        self,
        offset: int = 0,
        limit: int = 1000,
        owner: str | None = None,
    ) -> list[Function]:
        self._refresh_for_read()
        funcs = list(self._functions.values())
        if owner is not None:
            funcs = [f for f in funcs if f.owner == owner]
        return copy.deepcopy(funcs[offset : offset + limit])

    @_with_writer_lock
    def list_changes_since(
        self, since: str | None = None, limit: int = 100000
    ) -> list[Function]:
        """Incremental sync query: filter by updated_at at the dict level.

        Avoids serializing all Functions when only a few changed since the
        last pull. Overrides the base default for the lite in-memory store.
        """
        self._refresh_for_read()
        if since is None:
            return copy.deepcopy(list(self._functions.values())[:limit])
        return copy.deepcopy([f for f in self._functions.values() if (f.updated_at or "") > since][:limit])

    # ── Public: Delete / Merge / Clear ──────────────────────────────

    @_with_writer_lock
    def delete(self, func_id: str) -> None:
        self._reload_for_mutation()
        self._validate_resident_graph()
        removed = self._functions.pop(func_id, None)
        if removed is None:
            return
        self._domain_by_id.pop(func_id, None)
        # Remove from name index
        to_remove = [norm for norm, fid in self._name_index.items() if fid == func_id]
        for norm in to_remove:
            del self._name_index[norm]
        # Remove edges referencing this function
        incident_edges = [
            edge
            for edge in self._edges
            if edge.source == func_id or edge.target == func_id
        ]
        self._edges = [e for e in self._edges if e not in incident_edges]
        self._rebuild_edge_index()
        edge_changes: list[tuple[GraphEdge, Function, SyncOperation]] = []
        for edge in incident_edges:
            scope_node = removed if edge.source == func_id else self._functions.get(edge.source)
            if scope_node is None:
                scope_node = removed
            edge_changes.append((edge, scope_node, SyncOperation.TOMBSTONE))
        self._commit_sync_changes(
            edges=edge_changes,
            nodes=[(removed, SyncNodeType.FUNCTION, SyncOperation.TOMBSTONE)],
        )

    @_with_writer_lock
    def merge(self, sub_graph: GraphData) -> MergeResult:
        # Preflight the complete node set before touching functions, indexes,
        # or edges.  GraphData is a public dataclass and may contain duck
        # objects or Functions whose IDs were mutated after construction.
        self._reload_for_mutation()
        sub_graph = copy.deepcopy(sub_graph)
        self._validate_resident_graph()
        nodes = list(sub_graph.nodes)
        seen_node_ids: set[str] = set()
        for node in nodes:
            if not isinstance(node, Function):
                raise ValueError(_GRAPH_NODES_MUST_BE_FUNCTIONS.format(backend="LiteMemoryStore"))  # noqa: TRY004 - exact-type check is deliberate (blocks bool/int equivalence and subclass bypass)
            validate_func_id(node.id)
            validate_domain(node.domain)
            try:
                _validate_function_for_read(node)
            except ValueError as exc:
                raise LiteStorageIntegrityError(
                    "invalid Lite target payload before durable decision"
                ) from exc
            if node.id in seen_node_ids:
                raise ValueError("LiteMemoryStore merge contains duplicate Function id")
            seen_node_ids.add(node.id)
        seen_edge_keys: set[tuple[str, str, str]] = set()
        for edge in sub_graph.edges:
            try:
                _validate_edge_for_read(edge)
            except ValueError as exc:
                raise LiteStorageIntegrityError(
                    "invalid Lite target payload before durable decision"
                ) from exc
            key = (edge.source, edge.target, edge.edge_type)
            if key in seen_edge_keys:
                raise ValueError("LiteMemoryStore merge contains duplicate GraphEdge key")
            seen_edge_keys.add(key)
        # BELONGS_TO contract over the merged view: new nodes were already
        # id/domain-validated above, resident nodes resolve through the
        # incremental domain index — O(new nodes + new edges) instead of
        # copying and re-auditing the whole corpus per merge.
        incoming_domains = {node.id: (node.domain or "") for node in nodes}
        for edge in sub_graph.edges:
            if edge.edge_type != "BELONGS_TO":
                continue
            domain = incoming_domains.get(
                edge.source, self._domain_by_id.get(edge.source)
            )
            if domain is None:
                raise ValueError("BELONGS_TO source 必须是持久 Function")
            if not domain or edge.target != domain_node_id(domain):
                raise ValueError("BELONGS_TO target 必须匹配 source domain")

        result = MergeResult(merged=True)
        # Merge nodes
        for node in nodes:
            func_id = node.id
            if func_id in self._functions:
                existing = self._functions[func_id]
                existing.trigger = _merge_field_values(existing.trigger, node.trigger)
                existing.condition = _merge_field_values(existing.condition, node.condition)
                existing.action = _merge_field_values(existing.action, node.action)
                existing.benefit = _merge_field_values(existing.benefit, node.benefit)
                existing.updated_at = datetime.now(UTC).isoformat()
                existing.version += 1
                result.updated_functions += 1
            else:
                self._functions[func_id] = node
                norm = _normalize_name(node.name_normalized or node.name)
                if norm:
                    self._name_index[norm] = func_id
                self._index_resident_function(node)
                result.new_functions += 1

        # Merge edges (skip duplicates)
        existing_edge_keys = {(e.source, e.target, e.edge_type) for e in self._edges}
        added_edges: list[GraphEdge] = []
        for edge in sub_graph.edges:
            key = (edge.source, edge.target, edge.edge_type)
            if key not in existing_edge_keys:
                self._edges.append(edge)
                self._index_edge(edge)
                if edge.edge_type == "BELONGS_TO":
                    self._pending_belongs_edges.append(edge)
                existing_edge_keys.add(key)
                added_edges.append(edge)
                result.new_edges += 1

        self._commit_sync_changes(
            edges=[
                (
                    edge,
                    self._functions[edge.source],
                    SyncOperation.UPSERT,
                )
                for edge in added_edges
            ],
            nodes=[
                (
                    self._functions[node.id],
                    SyncNodeType.FUNCTION,
                    SyncOperation.UPSERT,
                )
                for node in nodes
            ],
        )
        return result

    @_with_writer_lock
    def clear(self) -> None:
        self._reload_for_mutation()
        self._validate_resident_graph()
        functions = list(self._functions.values())
        facts = list(self._facts.values())
        preferences = list(self._preferences.values())
        observations = list(self._observations)
        edges = list(self._edges)
        function_by_id = {node.id: node for node in functions}
        self._functions.clear()
        self._name_index.clear()
        self._edges.clear()
        self._edges_by_node.clear()
        self._domain_by_id.clear()
        self._pending_belongs_edges = []
        self._observations.clear()
        self._facts.clear()
        self._preferences.clear()
        self._changelog.clear()
        self._commit_sync_changes(
            edges=[
                (edge, function_by_id[edge.source], SyncOperation.TOMBSTONE)
                for edge in edges
            ],
            nodes=[
                *((node, SyncNodeType.FUNCTION, SyncOperation.TOMBSTONE) for node in functions),
                *((node, SyncNodeType.FACT, SyncOperation.TOMBSTONE) for node in facts),
                *((node, SyncNodeType.PREFERENCE, SyncOperation.TOMBSTONE) for node in preferences),
                *((node, SyncNodeType.OBSERVATION, SyncOperation.TOMBSTONE) for node in observations),
            ],
        )

    @_with_writer_lock
    def update_function_role(
        self, memory_id: str, role: str, new_value: str, *,
        before_persist: Callable[[Function], None] | None = None,
    ) -> tuple[Function, str | None]:
        """Edit the locked current row, retaining concurrent unrelated fields."""
        self._reload_for_mutation()
        if memory_id not in self._functions:
            raise KeyError(memory_id)
        func = copy.deepcopy(self._functions[memory_id])
        old_value = func.update_role(role, new_value)
        if before_persist is not None:
            before_persist(func)
        self.replace_function(func)
        return copy.deepcopy(func), old_value

    @_with_writer_lock
    def replace_function(self, func: Function) -> None:
        """Replace one Function through the durable mutation boundary.

        Unlike ``add()``, this is deliberately not a name-based merge.  It is
        the only service/maintenance API for controlled metadata or field
        replacement of an existing record.
        """
        self._reload_for_mutation()
        func = copy.deepcopy(func)
        if func.id not in self._functions:
            raise KeyError(func.id)
        validate_func_id(func.id)
        validate_domain(func.domain)
        old = self._functions[func.id]
        for norm, identifier in list(self._name_index.items()):
            if identifier == old.id:
                del self._name_index[norm]
        self._functions[func.id] = func
        norm = _normalize_name(func.name_normalized or func.name)
        if norm:
            self._name_index[norm] = func.id
        self._index_resident_function(func)
        self._requeue_outgoing_belongs_edges(func.id)
        self._commit_sync_changes(
            nodes=[(func, SyncNodeType.FUNCTION, SyncOperation.UPSERT)]
        )

    @_with_writer_lock
    def annotate(self, memory_ids: list[str], *, attributes: dict[str, Any] | None = None,
                 needs_review: bool | None = None) -> list[Function]:
        """Atomically apply operator metadata without exposing live objects."""
        self._reload_for_mutation()
        result: list[Function] = []
        for memory_id in memory_ids:
            func = self._functions.get(memory_id)
            if func is None:
                continue
            if attributes:
                func.attributes.update(copy.deepcopy(attributes))
            if needs_review is not None:
                func.needs_review = needs_review
            result.append(copy.deepcopy(func))
        if result:
            self._commit_sync_changes(
                nodes=[
                    (func, SyncNodeType.FUNCTION, SyncOperation.UPSERT)
                    for func in result
                ]
            )
        return result

    @_with_writer_lock
    def annotate_nodes(
        self,
        memory_ids: list[str],
        *,
        attributes: dict[str, Any] | None = None,
        needs_review: bool | None = None,
    ) -> list[Any]:
        """Atomically annotate a mixed Function/Fact/Preference batch."""
        self._reload_for_mutation()
        nodes: list[Any] = []
        # Validate the entire batch before mutating one node.  Service has
        # already performed authorization; this closes partial local commits.
        for memory_id in memory_ids:
            node = self._functions.get(memory_id) or self._facts.get(memory_id) or self._preferences.get(memory_id)
            if node is None:
                raise KeyError(memory_id)
            nodes.append(node)
        for node in nodes:
            if isinstance(node, Function):
                if attributes:
                    node.attributes.update(copy.deepcopy(attributes))
            elif attributes:
                node.namespace.update(
                    {
                        str(key): str(value)
                        for key, value in attributes.items()
                        if str(key).startswith("memplex_") and value is not None
                    }
                )
            if needs_review is not None:
                node.needs_review = needs_review
        if nodes:
            self._commit_sync_changes(
                nodes=[
                    (
                        node,
                        SyncNodeType.FUNCTION
                        if isinstance(node, Function)
                        else SyncNodeType.FACT
                        if isinstance(node, Fact)
                        else SyncNodeType.PREFERENCE,
                        SyncOperation.UPSERT,
                    )
                    for node in nodes
                ]
            )
        return copy.deepcopy(nodes)

    @_with_writer_lock
    def apply_compaction(
        self,
        *,
        replacements: list[Function],
        delete_ids: list[str],
        expected_generation: int | None = None,
    ) -> None:
        """Apply all Lite compaction effects as exactly one pair commit."""
        self._reload_for_mutation()
        if expected_generation is not None and self._generation != expected_generation:
            raise LiteStorageIntegrityError("Lite compaction snapshot is stale; retry from authoritative generation")
        overlap = {item.id for item in replacements}.intersection(delete_ids)
        if overlap:
            raise LiteStorageIntegrityError(
                "Lite compaction replacements and deletes overlap: " + ", ".join(sorted(overlap))
            )
        deleted_functions: list[Function] = []
        deleted_edges: list[GraphEdge] = []
        for identifier in delete_ids:
            deleted = self._functions.pop(identifier, None)
            if deleted is not None:
                deleted_functions.append(deleted)
            for norm, current in list(self._name_index.items()):
                if current == identifier:
                    del self._name_index[norm]
        deleted_edges = [
            edge
            for edge in self._edges
            if edge.source in delete_ids or edge.target in delete_ids
        ]
        self._edges = [edge for edge in self._edges if edge not in deleted_edges]
        for func in replacements:
            candidate = copy.deepcopy(func)
            self._functions[candidate.id] = candidate
            norm = _normalize_name(candidate.name_normalized or candidate.name)
            if norm:
                self._name_index[norm] = candidate.id
        self._rebuild_edge_index()
        self._commit_sync_changes(
            edges=[
                (
                    edge,
                    next(
                        (
                            node
                            for node in deleted_functions
                            if node.id in {edge.source, edge.target}
                        ),
                    ),
                    SyncOperation.TOMBSTONE,
                )
                for edge in deleted_edges
            ],
            nodes=[
                *((node, SyncNodeType.FUNCTION, SyncOperation.TOMBSTONE) for node in deleted_functions),
                *((node, SyncNodeType.FUNCTION, SyncOperation.UPSERT) for node in replacements),
            ],
        )

    @_with_writer_lock
    def rebuild_search_index(self) -> None:
        """Rebuild FTS only after a verified published snapshot."""
        self._load()
        self._fts_index.rebuild()

    # ── Persistence ─────────────────────────────────────────────────

    @_with_writer_lock
    def add_typed_batch(self, nodes: Sequence[Fact | Preference]) -> bool:
        """Commit a document's typed upserts together under the writer lock.

        False permits the caller's existing per-row, best-effort path.
        Only failures before the durable decision may take that fallback.
        """
        if self._commit_defer_depth or not nodes:
            return False
        self._reload_for_mutation()
        staged = False
        self._commit_defer_depth += 1
        try:
            for node in nodes:
                _validate_node_for_read(node)
                if isinstance(node, Fact):
                    _validate_raw_fact(node.to_dict(), legacy=False)
                    self.add_fact(node)
                else:
                    _validate_raw_preference(node.to_dict(), legacy=False)
                    self.add_preference(node)
            staged = True
        except Exception:
            logger.debug("typed batch staging failed", exc_info=True)
            return False
        finally:
            self._commit_defer_depth -= 1
            if not staged:
                self._reload_for_mutation(force=True)
        self._commit_current_state()
        return True

    @contextmanager
    def deferred_commit(self) -> Iterator[None]:
        """Batch many mutators into one durable pair.

        While the outermost scope is active, each mutator still validates
        the resident graph in memory, but the expensive full
        serialize→validate→fsync chain runs once at scope exit.  This is
        the seeding fast path: per-write cost drops from O(state) to
        O(delta) plus one amortized commit.  An exception propagates after
        the best-effort final commit, so the consistent prefix of the batch
        survives when finalization succeeds. Failed finalization invalidates
        cached commit proof so the next read recovers authoritative state;
        its error replaces the original body error.
        """
        self._commit_defer_depth += 1
        try:
            yield
        finally:
            # Keep the last batch transition and its durable publication in
            # the same lock scope as context reads. Otherwise depth reaches
            # zero while pending resident nodes are still uncommitted.
            with self._durability.writer_lock():
                self._commit_defer_depth -= 1
                if self._commit_defer_depth == 0:
                    try:
                        self._commit_current_state()
                    except BaseException:
                        # Validation/serialization may fail before the commit
                        # helper's recovery blocks. Never let speculative
                        # residents survive a freshness short-circuit, and
                        # never restore a stale base after an ambiguous write.
                        self._pair_fingerprint = None
                        self._committed_pair = None
                        self._committed_record = None
                        raise

    def _raw_memory(self) -> dict[str, Any]:
        """Serialize the complete resident state, never a partial sidecar."""
        return {
            "schema_version": 2,
            "functions": [f.to_dict() for f in self._functions.values()],
            "edges": [_serialize_edge(e) for e in self._edges],
            "observations": [o.to_dict() for o in self._observations],
            # Fact/Preference keys added under the same schema_version:
            # readers tolerate their absence (older files) via .get(..., []).
            "facts": [f.to_dict() for f in self._facts.values()],
            "preferences": [p.to_dict() for p in self._preferences.values()],
            # ADR-013 Stage 2 raw-text authoritative layer; same absence
            # tolerance as facts/preferences for older pairs.
            "paragraphs": [dict(row) for row in self._paragraphs.values()],
            "sync": copy.deepcopy(self._sync_state),
        }

    def _raw_changelog(self) -> list[dict[str, Any]]:
        return [self._changelog._serialize_event(event) for event in self._changelog.snapshot()]

    def _fold_missing_from_base(self, base_memory: dict[str, Any]) -> None:
        """Fold peer nodes absent from the resident collections (by id).

        Only called on the commit path's stale-base branch: the resident
        is the local truth (it carries the in-flight mutation), and the
        base contributes anything the pre-mutation reload missed.
        Additive by id, local wins; edges dedupe on
        (source, target, edge_type).
        """
        for row in base_memory.get("functions", []):
            node = Function.from_dict(row)
            if node.id not in self._functions and node.id not in self._name_index:
                self._functions[node.id] = node
                self._name_index.setdefault(node.name_normalized, node.id)
        for row in base_memory.get("facts", []):
            fact = Fact.from_dict(row)
            self._facts.setdefault(fact.id, fact)
        for row in base_memory.get("preferences", []):
            pref = Preference.from_dict(row)
            self._preferences.setdefault(pref.id, pref)
        for row in base_memory.get("observations", []):
            observation = Observation.from_dict(row)
            if all(existing.id != observation.id for existing in self._observations):
                self._observations.append(observation)
        for row in base_memory.get("paragraphs", []):
            validated = _validate_raw_paragraph(row)
            self._paragraphs.setdefault(validated["id"], validated)
        existing_edges = {
            (e.source, e.target, e.edge_type) for e in self._edges
        }
        for edge in (_deserialize_edge(e) for e in base_memory.get("edges", [])):
            key = (edge.source, edge.target, edge.edge_type)
            if key not in existing_edges:
                existing_edges.add(key)
                self._edges.append(edge)

    def _commit_current_state(self) -> None:
        """Commit one complete pair.

        Public mutators call this only after all in-memory validation.  The
        authoritative base is the last published pair: the flock is held
        continuously from reload to commit, so a fingerprint-verified
        resident base cannot be stale and the O(N) disk reload is skipped.
        A failed pre-decision commit republishes that pair and a
        post-decision failure is recovered/republished before its exception
        escapes.
        """
        if self._commit_defer_depth > 0:
            # Batching: validate the resident invariants now, but let the
            # outermost deferred_commit() exit pay the durable pair once.
            self._validate_resident_graph()
            return
        self._validate_resident_graph()
        try:
            with self._durability.writer_lock():
                base = self._committed_pair
                base_verified = base is not None and self._pair_files_unchanged()
                if base is None or not base_verified:
                    base = self._durability._load_authoritative_locked()
                    base_verified = False
                    # TOCTOU guard: the pre-mutation reload short-circuited
                    # while the files were unchanged, and a peer committed
                    # in between. The reloaded base now holds nodes this
                    # resident never saw; fold them in by id (local
                    # mutations win) or this commit would silently drop
                    # the peer's writes.
                    self._fold_missing_from_base(base.memory)
                target = LitePair(
                    memory=self._raw_memory(),
                    changelog=self._raw_changelog(),
                    generation=base.generation + 1,
                    transaction_id=uuid.uuid4().hex,
                )
                try:
                    # Full pre-durable decode audits are periodic, not
                    # per-commit: unchanged objects passed the identical
                    # serialize→decode chain in the commit that introduced
                    # them, the durability digest covers the canonical
                    # bytes of every pair, and a load-side full decode
                    # stays fail-closed.  A reload (base_verified=False),
                    # the first commit of a process, and every
                    # _FULL_DECODE_AUDIT_INTERVAL-th commit still pay the
                    # complete double decode so a serializer regression
                    # cannot survive an audit window undetected.
                    full_decode_audit = (
                        not base_verified
                        or self._commits_since_full_decode_audit >= _FULL_DECODE_AUDIT_INTERVAL
                    )
                    if full_decode_audit:
                        # Validate the raw serializers before JSON can coerce a
                        # non-string mapping key (for example provenance {1: x})
                        # into a different durable key.
                        self._decode_pair(target)
                        # Same audit cadence re-runs the whole-graph
                        # BELONGS_TO contract, keeping the incremental
                        # resident validation honest.
                        self._validate_resident_graph(full=True)
                    # Full JSON round trip is the type boundary for the
                    # mutable dataclasses before a durable decision is made.
                    target = LitePair(
                        memory=json.loads(
                            json.dumps(
                                target.memory, default=_json_serializer, allow_nan=False
                            )
                        ),
                        changelog=json.loads(
                            json.dumps(
                                target.changelog, default=_json_serializer, allow_nan=False
                            )
                        ),
                        generation=target.generation,
                        transaction_id=target.transaction_id,
                    )
                    # JSON syntax is not sufficient: this is the same full
                    # model/changelog deserialization used by publication and
                    # must succeed before a journal can become durable.
                    if full_decode_audit:
                        self._decode_pair(target)
                        self._commits_since_full_decode_audit = 0
                    else:
                        self._commits_since_full_decode_audit += 1
                except Exception as exc:
                    self._publish_pair(base)
                    raise LiteStorageIntegrityError(
                        "invalid Lite target payload before durable decision"
                    ) from exc
                try:
                    # Canonical-byte validation (NaN/Infinity rejection)
                    # happens inside commit_locked via the digest encodes,
                    # still strictly before any journal can be published.
                    if _sqlite_write_authority():
                        # B2: SQLite is the write authority - run the identical
                        # pre-commit semantic guard that commit_locked runs when
                        # full_decode_audit was skipped, then apply one immediate
                        # transaction; the JSON pair degrades to an N-generation
                        # snapshot below.
                        if not full_decode_audit:
                            self._durability._validate_semantics(target)
                        self._sqlite_authoritative_commit(base, target)
                        if target.generation % _SQLITE_SNAPSHOT_EVERY == 0:
                            # Snapshot export: under rw authority the
                            # in-memory base IS the durable base (just
                            # proven by the SQLite commit under this
                            # lock), so the reload defense is trusted
                            # rather than re-derived from the lagging
                            # JSON pair.
                            committed = self._durability.commit_locked(
                                base,
                                target,
                                base_verified=True,
                                base_record=None,
                                target_validated=full_decode_audit,
                            )
                        else:
                            committed = target
                        self._publish_committed_locally(committed)
                        return
                    committed = self._durability.commit_locked(
                        base,
                        target,
                        base_verified=base_verified,
                        base_record=self._committed_record if base_verified else None,
                        # ``target_validated`` is only claimed when the full
                        # pre-durable decode audit actually ran on this
                        # payload — the same callable registered as the
                        # durability semantic validator — so the in-commit
                        # revalidation is never skipped without it.
                        target_validated=full_decode_audit,
                    )
                except Exception:
                    # Never retain a speculative state after a failed write.
                    self._publish_pair(self._durability._load_authoritative_locked())
                    raise
                self._publish_committed_locally(committed)
                self._shadow_flush_if_enabled()
        except PermissionError as exc:
            raise PermissionError(
                f"Cannot write to storage path {self._path.parent}. "
                f"Set MEMPLEX_STORAGE_PATH to a writable directory. "
                f"Original error: {exc}"
            ) from exc

    def close_sqlite_writers(self) -> None:
        """Release lazy handles after draining. Each writer locks against concurrent commits."""
        for name in ("_authority_writer", "_shadow_writer"):
            writer = getattr(self, name, None)
            if writer is not None:
                writer.close()

    def _sqlite_authoritative_commit(
        self, base: LitePair, target: LitePair, *, replace_all: bool = False
    ) -> None:
        """B2: apply base -> target into SQLite as the durable decision."""
        from memplex.storage.lite.sqlite_v2 import AuthoritativeWriter, sqlite_v2_path_for

        writer = getattr(self, "_authority_writer", None)
        if writer is None:
            writer = AuthoritativeWriter(sqlite_v2_path_for(self._path))
            self._authority_writer = writer
        try:
            ok = writer.commit(
                base.memory,
                base.changelog,
                target.memory,
                target.changelog,
                target.generation,
                base_generation=base.generation,
                replace_all=replace_all,
            )
        except Exception as exc:
            # A failed SQLite decision must never leave a speculative
            # resident state: republish the last durable pair and raise.
            self._publish_pair(self._durability._load_authoritative_locked())
            raise LiteStorageIntegrityError(
                "sqlite authoritative commit failed"
            ) from exc
        if not ok:
            raise LiteStorageIntegrityError("sqlite authoritative commit returned False")

    def _shadow_flush_if_enabled(self) -> None:
        """ADR-012 Phase A: mirror the committed state into SQLite.

        Behind ``MEMPLEX_LITE_SQLITE_SHADOW=1`` only; every failure —
        including collector failures outside the writer's own guard —
        is logged and swallowed (zero behavior change by contract). The
        JSON pair remains authoritative until Phase B flips authority.
        """
        try:
            from memplex.storage.lite.sqlite_v2 import (
                ShadowSqliteWriter,
                collect_changelog_events,
                collect_nodes_by_kind,
                shadow_enabled,
                sqlite_v2_path_for,
            )

            if not shadow_enabled():
                return
            writer = getattr(self, "_shadow_writer", None)
            if writer is None:
                writer = ShadowSqliteWriter(sqlite_v2_path_for(self._path))
                self._shadow_writer = writer
            writer.flush_state(
                collect_nodes_by_kind(self),
                collect_changelog_events(self),
                generation=getattr(self, "_generation", 0),
                edges=[_serialize_edge(edge) for edge in self._edges],
                sync_state=copy.deepcopy(self._sync_state),
            )
        except Exception as exc:  # noqa: BLE001 - log-only by ADR-012 contract
            logger.warning("sqlite shadow flush skipped: %s", exc)

    def _pair_files_unchanged(self) -> bool:
        """Stat-based check: both pair files unchanged since the last publish."""
        if self._pair_fingerprint is None:
            return False
        if self._pair_fingerprint is _PAIR_FILES_ABSENT:
            # Legacy sentinel (pre-uniform fingerprints): unchanged logic.
            try:
                self._path.stat()
                self._durability._changelog_path.stat()
            except OSError:
                # Still absent: the resident state published from the same
                # emptiness stays authoritative (no peer pair can exist).
                return True
            return False
        current: list[int] = []
        for candidate in (self._path, self._durability._changelog_path):
            try:
                stat = candidate.stat()
                current.extend((stat.st_mtime_ns, stat.st_size))
            except OSError:
                current.extend((0, 0))
        current.extend(self._authority_stat())
        return tuple(current) == self._pair_fingerprint

    def _reload_for_mutation(self, *, force: bool = False) -> None:
        """Refresh a pre-opened instance before it derives a write target.

        Short-circuits when both files are unchanged since the last publish
        (same fingerprint contract as ``_refresh_for_read``): the resident
        state is already the authoritative base, so the O(N) reload is
        skipped.  ``force=True`` is used by rollback paths that must discard
        a speculative resident state even when the files are unchanged.
        """
        if not force and self._committed_pair is not None and self._pair_files_unchanged():
            return
        with self._durability.writer_lock():
            self._publish_pair(self._durability._load_authoritative_locked())

    def _refresh_for_read(self) -> None:
        """Observe a peer's committed pair before returning a public value.

        Short-circuits when both files are unchanged since the last
        publish (stat-based fingerprint), so a scope=ALL query that
        triggers 6-10 read calls performs 1 full load instead of 6-10.
        """
        if self._pair_files_unchanged():
            return
        with self._durability.writer_lock():
            self._publish_pair(self._durability._load_authoritative_locked())

    def _canonical_historical_pair(
        self,
        decoded: tuple[
            dict[str, Function],
            dict[str, str],
            list[Observation],
            dict[str, Fact],
            dict[str, Preference],
            list[GraphEdge],
            list[ChangelogEvent],
            dict[str, Any],
        ],
        generation: int,
        transaction_id: str,
    ) -> LitePair:
        """Serialize a recognized historical decode into the complete v2 shape."""
        (
            functions,
            _name_index,
            observations,
            facts,
            preferences,
            edges,
            changelog,
            _sync_state,
        ) = decoded
        return LitePair(
            memory={
                "schema_version": 2,
                "functions": [function.to_dict() for function in functions.values()],
                "edges": [_serialize_edge(edge) for edge in edges],
                "observations": [observation.to_dict() for observation in observations],
                "facts": [fact.to_dict() for fact in facts.values()],
                "preferences": [preference.to_dict() for preference in preferences.values()],
                "sync": durability_module._empty_sync_state(),
            },
            changelog=[self._changelog._serialize_event(event) for event in changelog],
            generation=generation,
            transaction_id=transaction_id,
        )

    def _load(self) -> None:
        try:
            with self._durability.writer_lock():
                pair = self._durability._load_authoritative_locked()
                # A legacy raw pair is only upgraded after the exact same model
                # decode that guards all normal publication has succeeded.
                decoded = self._decode_pair(pair)
                schema_version = pair.memory.get("schema_version")
                needs_inbound_cursor_upgrade = (
                    schema_version == 2
                    and type(pair.memory.get("sync")) is dict
                    and "inbound_cursors" not in pair.memory["sync"]
                )
                if (
                    pair.transaction_id == "legacy"
                    or schema_version == 1
                    or _is_recognized_g002_enveloped_v1(pair.memory)
                ):
                    target = self._canonical_historical_pair(
                        decoded, pair.generation + 1, uuid.uuid4().hex
                    )
                    self._decode_pair(target)
                    pair = self._durability.commit_locked(pair, target, base_verified=True)
                elif needs_inbound_cursor_upgrade:
                    # Cursor direction was not persisted by early v2 pairs.
                    # Existing rows are deliberately retained as outbound
                    # retention pins (the only lossless interpretation); a
                    # new, empty inbound namespace is added atomically.
                    target_memory = copy.deepcopy(pair.memory)
                    target_memory["sync"]["inbound_cursors"] = []
                    target = LitePair(
                        memory=target_memory,
                        changelog=copy.deepcopy(pair.changelog),
                        generation=pair.generation + 1,
                        transaction_id=uuid.uuid4().hex,
                    )
                    self._decode_pair(target)
                    pair = self._durability.commit_locked(pair, target, base_verified=True)
                self._publish_pair(pair)
        except (LiteStorageIntegrityError, SQLiteAuthorityError):
            raise
        except Exception as exc:
            raise LiteStorageIntegrityError("invalid Lite authoritative payload") from exc


    @staticmethod
    def _decode_typed_collections(raw: dict, legacy: bool) -> tuple[list[Observation], dict[str, Fact], dict[str, Preference]]:
        """Decode + validate Observation/Fact/Preference collections in isolation."""
        loaded_observations: list[Observation] = []
        loaded_facts: dict[str, Fact] = {}
        loaded_preferences: dict[str, Preference] = {}
        for observation_row in raw.get("observations", []):
            od = _with_legacy_trust_tier(observation_row)
            _validate_raw_observation(od, legacy=legacy)
            observation = Observation.from_dict(od)
            _validate_node_for_read(observation)
            for name in ("event", "context", "actor", "category"):
                _require_exact_string(getattr(observation, name), f"Observation {name}")
            _require_exact_string(observation.observed_at, "Observation observed_at", optional=True)
            if any(existing.id == observation.id for existing in loaded_observations):
                raise ValueError(_DUPLICATE_OBSERVATION_ID)
            loaded_observations.append(observation)

        # Older files (schema_version 1 without these keys) load as empty.
        for fact_row in raw.get("facts", []):
            fd = _with_legacy_trust_tier(fact_row)
            _validate_raw_fact(fd, legacy=legacy)
            fact = Fact.from_dict(fd)
            _validate_node_for_read(fact)
            for name in ("subject", "predicate", "object_"):
                _require_exact_string(getattr(fact, name), f"Fact {name}")
            _require_exact_string(fact.valid_until, "Fact valid_until", optional=True)
            if fact.id in loaded_facts:
                raise ValueError(_DUPLICATE_FACT_ID)
            loaded_facts[fact.id] = fact

        for preference_row in raw.get("preferences", []):
            pd = _with_legacy_trust_tier(preference_row)
            _validate_raw_preference(pd, legacy=legacy)
            pref = Preference.from_dict(pd)
            _validate_node_for_read(pref)
            for name in ("aspect", "preference"):
                _require_exact_string(getattr(pref, name), f"Preference {name}")
            _require_exact_string(pref.subject_id, "Preference subject_id", optional=True)
            if pref.id in loaded_preferences:
                raise ValueError(_DUPLICATE_PREFERENCE_ID)
            loaded_preferences[pref.id] = pref
        return loaded_observations, loaded_facts, loaded_preferences

    @staticmethod
    def _decode_g002_typed_entry(
        fd: dict[str, Any],
        memory_type: str,
        loaded_facts: dict[str, Fact],
        loaded_preferences: dict[str, Preference],
        loaded_observations: list[Observation],
        loaded_observation_ids: set[str],
    ) -> None:
        if memory_type == "fact":
            _validate_raw_fact(fd, legacy=False, g002_historical=True)
            fact = Fact.from_dict(fd)
            _validate_node_for_read(fact)
            for name in ("subject", "predicate", "object_"):
                _require_exact_string(getattr(fact, name), f"Fact {name}")
            _require_exact_string(fact.valid_until, "Fact valid_until", optional=True)
            if fact.id in loaded_facts:
                raise ValueError(_DUPLICATE_FACT_ID)
            loaded_facts[fact.id] = fact
            return
        if memory_type == "preference":
            _validate_raw_preference(fd, legacy=False, g002_historical=True)
            pref = Preference.from_dict(fd)
            _validate_node_for_read(pref)
            for name in ("aspect", "preference"):
                _require_exact_string(getattr(pref, name), f"Preference {name}")
            _require_exact_string(pref.subject_id, "Preference subject_id", optional=True)
            if pref.id in loaded_preferences:
                raise ValueError(_DUPLICATE_PREFERENCE_ID)
            loaded_preferences[pref.id] = pref
            return
        _validate_raw_observation(fd, legacy=False, g002_historical=True)
        observation = Observation.from_dict(fd)
        _validate_node_for_read(observation)
        for name in ("event", "context", "actor", "category"):
            _require_exact_string(getattr(observation, name), f"Observation {name}")
        _require_exact_string(observation.observed_at, "Observation observed_at", optional=True)
        if observation.id in loaded_observation_ids:
            raise ValueError(_DUPLICATE_OBSERVATION_ID)
        loaded_observation_ids.add(observation.id)
        loaded_observations.append(observation)

    def _merge_decoded_typed_collections(
        self,
        raw: dict[str, Any],
        legacy: bool,
        loaded_observations: list[Observation],
        loaded_facts: dict[str, Fact],
        loaded_preferences: dict[str, Preference],
    ) -> None:
        dec_obs, dec_facts, dec_prefs = self._decode_typed_collections(raw, legacy)
        seen_obs_ids = {existing.id for existing in loaded_observations}
        for observation in dec_obs:
            if observation.id in seen_obs_ids:
                raise ValueError(_DUPLICATE_OBSERVATION_ID)
            seen_obs_ids.add(observation.id)
            loaded_observations.append(observation)
        for fact_id, fact in dec_facts.items():
            if fact_id in loaded_facts:
                raise ValueError(_DUPLICATE_FACT_ID)
            loaded_facts[fact_id] = fact
        for pref_id, pref in dec_prefs.items():
            if pref_id in loaded_preferences:
                raise ValueError(_DUPLICATE_PREFERENCE_ID)
            loaded_preferences[pref_id] = pref

    @staticmethod
    def _decode_pair_sync_state(
        raw: dict[str, Any],
        loaded_functions: dict[str, Function],
        loaded_facts: dict[str, Fact],
        loaded_preferences: dict[str, Preference],
        loaded_observations: list[Observation],
    ) -> dict[str, Any]:
        loaded_sync_state = copy.deepcopy(
            raw.get("sync", durability_module._empty_sync_state())
        )
        loaded_sync_state.setdefault("inbound_cursors", [])
        tenant_binding = loaded_sync_state["tenant_binding"]
        if tenant_binding is not None:
            loaded_nodes = (
                *loaded_functions.values(),
                *loaded_facts.values(),
                *loaded_preferences.values(),
                *loaded_observations,
            )
            if any(node.tenant_id != tenant_binding for node in loaded_nodes):
                raise ValueError("Lite sync tenant binding conflicts with business state")
        return loaded_sync_state

    def _decode_pair(
        self, pair: LitePair
    ) -> tuple[
        dict[str, Function],
        dict[str, str],
        list[Observation],
        dict[str, Fact],
        dict[str, Preference],
        list[GraphEdge],
        list[ChangelogEvent],
        dict[str, Any],
    ]:
        """Fully deserialize a pair without touching published resident state."""
        raw = pair.memory
        loaded_functions: dict[str, Function] = {}
        loaded_name_index: dict[str, str] = {}
        loaded_edges: list[GraphEdge] = []
        loaded_edge_keys: set[tuple[str, str, str]] = set()
        legacy = pair.transaction_id == "legacy"
        g002_historical = not legacy and _is_recognized_g002_enveloped_v1(raw)
        loaded_observations: list[Observation] = []
        loaded_observation_ids: set[str] = set()
        loaded_facts: dict[str, Fact] = {}
        loaded_preferences: dict[str, Preference] = {}

        for fd in raw.get("functions", []):
            memory_type = fd.get("memory_type") if type(fd) is dict else None
            if g002_historical and memory_type in {"fact", "preference", "observation"}:
                self._decode_g002_typed_entry(
                    fd,
                    memory_type,
                    loaded_facts,
                    loaded_preferences,
                    loaded_observations,
                    loaded_observation_ids,
                )
                continue

            if not g002_historical:
                fd = _with_legacy_trust_tier(fd)
            _validate_raw_function(fd, legacy=legacy, g002_historical=g002_historical)
            func = Function.from_dict(fd)
            validate_func_id(func.id)
            validate_domain(func.domain)
            _validate_function_for_read(func)
            if func.id in loaded_functions:
                raise ValueError("duplicate Lite Function id")
            loaded_functions[func.id] = func
            norm = _normalize_name(func.name_normalized or func.name)
            if norm:
                loaded_name_index[norm] = func.id

        for ed in raw.get("edges", []):
            _validate_raw_edge(ed, legacy=legacy)
            edge = _deserialize_edge(ed)
            _validate_edge_for_read(edge)
            edge_key = (edge.source, edge.target, edge.edge_type)
            if edge_key in loaded_edge_keys:
                raise ValueError("duplicate Lite GraphEdge key")
            loaded_edges.append(edge)
            loaded_edge_keys.add(edge_key)

        validate_belongs_to_edges(loaded_functions.values(), loaded_edges)
        self._merge_decoded_typed_collections(
            raw, legacy, loaded_observations, loaded_facts, loaded_preferences
        )
        loaded_changelog = [
            self._changelog._deserialize_event(event) for event in pair.changelog
        ]
        loaded_sync_state = self._decode_pair_sync_state(
            raw, loaded_functions, loaded_facts, loaded_preferences, loaded_observations
        )
        return (
            loaded_functions,
            loaded_name_index,
            loaded_observations,
            loaded_facts,
            loaded_preferences,
            loaded_edges,
            loaded_changelog,
            loaded_sync_state,
        )

    def _publish_pair(self, pair: LitePair) -> None:
        """Publish only a fully detached, already-valid decoded pair."""
        (
            loaded_functions,
            loaded_name_index,
            loaded_observations,
            loaded_facts,
            loaded_preferences,
            loaded_edges,
            loaded_changelog,
            loaded_sync_state,
        ) = self._decode_pair(pair)
        self._functions = loaded_functions
        if self._pending_access_deltas:
            self._apply_pending_access_deltas()
        self._name_index = loaded_name_index
        self._observations = loaded_observations
        self._rebuild_observation_index()
        self._facts = loaded_facts
        self._preferences = loaded_preferences
        # ADR-013 Stage 2: raw paragraphs ride the same publish boundary;
        # dict-native rows validated independently of the typed tuple.
        self._paragraphs = {
            row["id"]: row
            for row in (_validate_raw_paragraph(r) for r in pair.memory.get("paragraphs", []))
        }
        self._edges = loaded_edges
        self._rebuild_edge_index()
        self._changelog.replace(loaded_changelog)
        self._sync_state = loaded_sync_state
        # The index keeps a reference to the old dict; rebind it whenever a
        # peer commit, recovery, or local commit publishes a new snapshot.
        self._fts_index._functions = self._functions
        self._fts_index._facts = self._facts
        self._fts_index._preferences = self._preferences
        # Only invalidate the FTS signature when the generation actually
        # advanced (a write); a read-observation of the same generation
        # keeps the incremental index warm.
        if pair.generation != getattr(self, "_generation", 0):
            self._content_version += 1
            self._fts_index._signature = None
            self._fts_index._typed_signature = None
            self._fts_index._cached_generation = None
            self._fts_index._typed_cached_generation = None
        self._generation = pair.generation
        # The decoded collections passed the full belongs-to audit inside
        # _decode_pair; rebuild the incremental index from them.
        self._rebuild_belongs_incremental_state()
        self._refresh_fingerprint()
        # Every published pair is the durable on-disk state at this moment;
        # the commit path reuses it as the authoritative base while the
        # fingerprint confirms the files are untouched.  The digest record
        # is only valid for a locally committed pair, so it is cleared here
        # and rebound by the commit path after a successful commit.
        self._committed_pair = pair
        self._committed_record = None

    def sqlite_authority_status(self, *, quick_check: bool = False) -> dict[str, Any]:
        """Return non-mutating ADR-012 SQLite authority/shadow telemetry & WAL health."""
        from memplex.storage.lite.sqlite_v2 import (
            inspect_sqlite_authority,
            read_authority_metrics,
            shadow_enabled,
            sqlite_v2_path_for,
        )

        raw_authority = os.environ.get("MEMPLEX_LITE_SQLITE_AUTHORITY", "")
        if raw_authority == "rw":
            mode = "rw"
        elif raw_authority == "read":
            mode = "read"
        elif shadow_enabled():
            mode = "shadow"
        else:
            mode = "json"
        db_path = sqlite_v2_path_for(self._path)
        writer = getattr(self, "_authority_writer", None)
        writer_diag = writer.diagnostics() if writer is not None else None
        return {
            "mode": mode,
            "default_authority": "json",
            "writer": writer_diag,
            "reader": read_authority_metrics(),
            "inspection": inspect_sqlite_authority(db_path, quick_check=quick_check),
        }

    def _authority_stat(self) -> tuple[int, ...]:
        """(mtime_ns, size) of the SQLite authority DB, or (0, 0).

        Under rw authority most commits change only SQLite: a freshness
        fingerprint over the JSON pair alone cannot see a peer's commit,
        and a second instance would keep serving its stale resident state
        (or overwrite the peer's write). Included in the fingerprint so
        peer rw commits invalidate the cache like JSON writes do.
        """
        from memplex.storage.lite.sqlite_v2 import sqlite_v2_path_for

        db_path = sqlite_v2_path_for(self._path)
        parts: list[int] = []
        for candidate in (db_path, db_path.with_name(f"{db_path.name}-wal")):
            try:
                stat = candidate.stat()
                parts.extend((stat.st_mtime_ns, stat.st_size))
            except OSError:
                parts.extend((0, 0))
        return tuple(parts)

    def _refresh_fingerprint(self) -> None:
        """Record the (mtime, size) fingerprint so unchanged reads skip reload.

        Uniform shape: absent files record (0, 0) - an rw-authority store
        legitimately has no JSON pair, and its authoritative surface (the
        SQLite DB, WAL included in the stat) must fingerprint like the
        JSON pair does, or a peer's SQLite-only commit stays invisible to
        the unchanged-files short-circuit.
        """
        stats: list[int] = []
        for candidate in (self._path, self._durability._changelog_path):
            try:
                stat = candidate.stat()
                stats.extend((stat.st_mtime_ns, stat.st_size))
            except OSError:
                stats.extend((0, 0))
        stats.extend(self._authority_stat())
        self._pair_fingerprint = tuple(stats)


    def _rebuild_observation_index(self) -> None:
        """Derive a first-ID-wins lookup at an existing publication boundary.

        This is a resident accelerator, not commit proof. Both fresh loads and
        successful local publication rebuild it under the existing writer lock;
        failed finalization invalidates freshness and forces an authoritative
        reload before it can be used. Rebuilding costs O(observations) per
        publication; repeated stable context/lineage reads then avoid scans.
        """
        self._observations_by_id = {}
        for observation in self._observations:
            self._observations_by_id.setdefault(observation.id, observation)

    def _publish_committed_locally(self, committed: LitePair) -> None:
        """Bind commit results without re-decoding the freshly written pair.

        The resident models are exactly what ``_raw_memory`` /
        ``_raw_changelog`` serialized into ``committed``, and that payload
        passed the full decode validation twice before the durable decision,
        so re-decoding it here would rebuild equivalent objects at O(N) cost
        per write.  Only the commit metadata and caches need updating.
        """
        self._rebuild_edge_index()
        self._rebuild_observation_index()
        # The index keeps a reference to the functions dict; the resident
        # dict identity is unchanged, but keep the rebind for parity with
        # ``_publish_pair``.
        self._fts_index._functions = self._functions
        self._fts_index._facts = self._facts
        self._fts_index._preferences = self._preferences
        # Access-count-only commits do not modify searchable text, so keep the
        # FTS5 sidecar warm; content commits advance _content_version and drop
        # cached signatures so the next read incrementally refreshes once.
        if not self._skip_fts_invalidation:
            discard_projection(self._path)
            self._content_version += 1
            self._pending_access_deltas.clear()
            self._pending_access_queries = 0
            self._fts_index._signature = None
            self._fts_index._typed_signature = None
            self._fts_index._cached_generation = None
            self._fts_index._typed_cached_generation = None
        self._generation = committed.generation
        self._refresh_fingerprint()
        self._committed_pair = committed
        # The record of the pair just committed becomes the next commit's
        # journal base_record without re-encoding the base digests.
        self._committed_record = self._durability._last_commit_target_record

    @property
    def generation(self) -> int:
        """Generation of the last verified published pair."""
        self._refresh_for_read()
        return self._generation

    @_with_writer_lock
    def compaction_snapshot(self) -> tuple[int, list[Function]]:
        """Return one detached function snapshot bound to its generation."""
        self._refresh_for_read()
        return self._generation, copy.deepcopy(list(self._functions.values()))

    def _validate_resident_graph(self, *, full: bool = False) -> None:
        """Reject mutable Function/domain or virtual-edge drift before saving.

        Incremental by default: only BELONGS_TO edges queued since the last
        pass (new edges, plus edges re-queued when a function's domain
        changed or its record was removed) are checked against the resident
        id→domain index, so a mutator pays O(delta) instead of O(graph).
        ``full=True`` runs the original whole-graph audit — publishes,
        reloads, and the periodic commit audit keep that safety net.
        """
        if full:
            validate_belongs_to_edges(self._functions.values(), self._edges)
            self._pending_belongs_edges = []
            return
        if not self._pending_belongs_edges:
            return
        for edge in self._pending_belongs_edges:
            domain = self._domain_by_id.get(edge.source)
            if domain is None:
                raise ValueError("BELONGS_TO source 必须是持久 Function")
            if not domain or edge.target != domain_node_id(domain):
                raise ValueError("BELONGS_TO target 必须匹配 source domain")
        self._pending_belongs_edges = []

    def _index_resident_function(self, func: Function) -> None:
        """Track one resident Function in the incremental domain index."""
        self._domain_by_id[func.id] = func.domain or ""

    def _requeue_outgoing_belongs_edges(self, func_id: str) -> None:
        """Re-validate a function's BELONGS_TO out-edges after a change."""
        node_edges = self._edges_by_node.get(func_id)
        if not node_edges:
            return
        for edges in node_edges.values():
            self._pending_belongs_edges.extend(
                edge for edge in edges if edge.edge_type == "BELONGS_TO"
            )

    def _rebuild_belongs_incremental_state(self) -> None:
        """Rebuild the incremental index after a full publish/audit."""
        self._domain_by_id = {
            func_id: (func.domain or "") for func_id, func in self._functions.items()
        }
        self._pending_belongs_edges = []

    # ── Internal helpers ────────────────────────────────────────────

    def _search_with_fallback(self, text: str, top_k: int) -> list[SearchResult]:
        """Search with SQLite FTS5 first, then pure-Python local search.

        Facts and preferences are always searched with the pure-Python
        BM25 path (they have no FTS5 sidecar rows) and merged with the
        Function hits by relevance score.
        """
        fn_sup_count = sum(1 for func in self._functions.values() if self._premise_superseded(func))
        fn_fetch_k = (
            self._superseded_overfetch_k(top_k, fn_sup_count, len(self._functions))
            if self._functions
            else top_k
        )
        try:
            results = self._sqlite_fts_search(text, top_k=fn_fetch_k)
        except sqlite3.Error as exc:
            logger.debug("SQLite FTS5 search unavailable: %s", exc)
            results = []

        if not results:
            results = self._local_search(text, top_k=fn_fetch_k)

        # B1 inference-level resolution: resolve superseded hits (forwarding
        # live ``superseded_by`` chains to the current replacement head, and
        # dropping unlinked stale entries) across both Functions and typed nodes.
        typed_pool_size = len(self._facts) + len(self._preferences)
        typed_sup_count = (
            sum(1 for node in self._facts.values() if self._premise_superseded(node))
            + sum(1 for node in self._preferences.values() if self._premise_superseded(node))
        )
        typed_fetch_k = (
            self._superseded_overfetch_k(top_k, typed_sup_count, typed_pool_size)
            if typed_pool_size
            else top_k
        )
        extra = self._search_facts_preferences(text, top_k=typed_fetch_k)
        merged = self._resolve_superseded_results(results + extra)
        if self._paragraph_fusion_mode() == "mixed":
            merged = self._resolve_superseded_results(
                merged + self._search_paragraphs(text, top_k=top_k)
            )
        if not merged:
            return []
        merged.sort(key=lambda r: (-r.relevance_score, r.func_id))
        return merged[:top_k]

    @staticmethod
    def _paragraph_fusion_mode() -> str:
        """ADR-013 S2 fusion policy: fallback (default), mixed, primary, or off."""
        return _shared_paragraph_fusion_mode()

    def _search_paragraphs(self, text: str, top_k: int) -> list[SearchResult]:
        """Pure-Python BM25 over the raw-paragraph layer (ADR-013 S2).

        Same ``score / (score + 1)`` normalization as the fact/preference
        leg so hits merge cleanly with Function results. Superseded
        paragraphs (stamped by the premise-resolution maintenance pass)
        are excluded from the pool.
        """
        historical = self._historical_source_paragraphs()
        pool = {
            pid: row
            for pid, row in self._paragraphs.items()
            if (not row.get("premise_superseded") or self._superseded_by_id(row))
            and pid not in historical
        }
        if not pool:
            return []
        demoted_count = sum(
            1
            for row in pool.values()
            if row.get("premise_superseded") or row.get("consolidated_into")
        )
        search_k = self._superseded_overfetch_k(top_k, demoted_count, len(pool))
        # local_bm25_search is duck-typed over (id -> text-source) maps;
        # raw rows participate through the same call as typed nodes.
        ranked = local_bm25_search(
            text=text,
            functions=cast(dict[str, Function], pool),
            text_factory=lambda row: cast(dict, row)["raw_text"],
            top_k=search_k,
        )
        results: list[SearchResult] = []
        for row, _para_text, score in ranked:
            para = cast(dict, row)
            relevance = score / (score + 1.0)
            # F3 hierarchy: a paragraph whose pattern was promoted into a
            # sustained node is evidence, not the canonical surface - its
            # promoted node (carrying the synthesized cadence) must be
            # able to outrank it for aggregate questions. Demote, never
            # filter: verbatim-recall queries still surface the mention.
            if para.get("consolidated_into"):
                relevance *= 0.5
            results.append(
                SearchResult(
                    func_id=para["id"],
                    name=para["raw_text"][:50],
                    domain="",
                    relevance_score=relevance,
                    summary=para["raw_text"],
                    source_type=SourceType.WIKI,
                    created_at=para.get("created_at"),
                    updated_at=para.get("created_at"),
                    origin=str(para.get("origin_session") or ""),
                    trust_tier=int(para.get("trust_tier", 3)),
                ),
            )
        resolved = self._resolve_superseded_results(results)
        resolved.sort(key=lambda r: (-r.relevance_score, r.func_id))
        return resolved[:top_k]

    @_with_writer_lock
    def search_session_evidence(
        self, text: str, top_k: int, eligible: Callable[[dict[str, Any]], bool], *, conversations_only: bool = False,
    ) -> list[SearchResult]:
        """Rank eligible captures as documents and return one supporting passage from each."""
        if (top_k < 1 or self._commit_defer_depth or self._paragraph_fusion_mode() == "off"
                or os.environ.get("MEMPLEX_RAW_PARAGRAPH_LAYER", "1") == "0"):
            return []
        self._refresh_for_read()
        if conversations_only and not has_dialogue(self._paragraphs.values()):
            return []
        historical = self._historical_source_paragraphs()
        rows = (row for pid, row in self._paragraphs.items()
                if pid not in historical and not row.get("premise_superseded") and not row.get("consolidated_into")
                and row.get("trust_tier", 3) >= 3 and eligible(row))
        return rank_session_passages(
            text,
            rows,
            top_k,
            conversations_only=conversations_only,
            embedder=getattr(self, "_embedder", None),
        )

    def _search_facts_preferences(self, text: str, top_k: int) -> list[SearchResult]:
        """Search Fact/Preference content via SQLite FTS5 with BM25 fallback.

        Uses the shared FTS5 sidecar (O(log N) inverted index) to avoid
        per-query pure-Python scans over large typed corpora, falling back
        to ``local_bm25_search`` if SQLite FTS5 is unavailable.
        """
        if not self._facts and not self._preferences:
            return []
        fts_failed = False
        try:
            ranked_fts = self._fts_index.search_typed(text, top_k=top_k)
        except sqlite3.Error as exc:
            logger.debug("SQLite FTS5 typed search unavailable: %s", exc)
            ranked_fts = []
            fts_failed = True
        if ranked_fts:
            fts_results: list[SearchResult] = []
            for node_id, score in ranked_fts:
                node = self._facts.get(node_id) or self._preferences.get(node_id)
                if node is None:
                    continue
                node_text = self._fact_pref_to_search_text(node)
                fts_results.append(
                    SearchResult(
                        func_id=node.id,
                        name=node.name or node_text[:50],
                        domain=node.domain or "",
                        relevance_score=score / (score + 1.0),
                        summary=node_text,
                        source_type=node.source_type,
                        trust_tier=getattr(node, "trust_tier", 3),
                        created_at=node.created_at,
                        updated_at=node.updated_at,
                        origin=node.origin_session or "",
                    )
                )
            if fts_results:
                return fts_results
        if (
            not fts_failed
            and not self._fts_index._disabled
            and len(text.strip()) >= 3
            and (len(self._facts) + len(self._preferences)) > 200
        ):
            return []
        nodes: dict[str, Any] = {**self._facts, **self._preferences}
        ranked = local_bm25_search(
            text=text,
            functions=nodes,
            text_factory=self._fact_pref_to_search_text,
            top_k=top_k,
        )
        results: list[SearchResult] = []
        for node, node_text, score in ranked:
            relevance = score / (score + 1.0)
            results.append(
                SearchResult(
                    func_id=node.id,
                    name=node.name or node_text[:50],
                    domain=node.domain or "",
                    relevance_score=relevance,
                    summary=node_text,
                    source_type=node.source_type,
                    trust_tier=getattr(node, "trust_tier", 3),
                    created_at=node.created_at,
                    updated_at=node.updated_at,
                    origin=node.origin_session or "",
                )
            )
        return results

    @staticmethod
    def _fact_pref_to_search_text(node: Any) -> str:
        """Flatten a Fact/Preference into concise, non-redundant searchable text."""
        if isinstance(node, Fact):
            triple = " ".join(p for p in (node.subject, node.predicate, node.object_) if p)
            parts: list[str] = []
            if node.name and not triple.startswith(node.name):
                parts.append(node.name)
            if node.domain:
                parts.append(node.domain)
            if triple:
                parts.append(triple)
            return " ".join(parts)
        pref_body = node.preference or ""
        parts = []
        if node.name and not pref_body.startswith(node.name):
            parts.append(node.name)
        if node.domain:
            parts.append(node.domain)
        if node.aspect and node.aspect != node.name and not pref_body.startswith(node.aspect):
            parts.append(node.aspect)
        if pref_body:
            parts.append(pref_body)
        return " ".join(parts)

    def _sqlite_fts_search(self, text: str, top_k: int) -> list[SearchResult]:
        """Search the SQLite FTS5 sidecar using bm25() plus trigram overlap."""
        ranked = self._fts_index.search(text, top_k=top_k)
        results: list[SearchResult] = []
        for func_id, score in ranked:
            func = self._functions.get(func_id)
            if func is None:
                continue
            func_text = self._function_to_search_text(func)
            relevance = score / (score + 1.0)
            results.append(
                SearchResult(
                    func_id=func.id,
                    name=func.name,
                    domain=func.domain or "",
                    relevance_score=relevance,
                    summary=func_text,
                    source_type=func.source_type,
                    trust_tier=getattr(func, "trust_tier", 3),
                    created_at=func.created_at,
                    updated_at=func.updated_at,
                    origin=func.origin_session or "",
                )
            )
        return results

    def _local_search(self, text: str, top_k: int) -> list[SearchResult]:
        """Search Functions with local BM25 and fuzzy character overlap."""
        ranked = local_bm25_search(
            text=text,
            functions=self._functions,
            text_factory=self._function_to_search_text,
            top_k=top_k,
        )
        results: list[SearchResult] = []
        for func, func_text, score in ranked:
            relevance = score / (score + 1.0)
            results.append(
                SearchResult(
                    func_id=func.id,
                    name=func.name,
                    domain=func.domain or "",
                    relevance_score=relevance,
                    summary=func_text,
                    source_type=func.source_type,
                    trust_tier=getattr(func, "trust_tier", 3),
                    created_at=func.created_at,
                    updated_at=func.updated_at,
                    origin=func.origin_session or "",
                )
            )
        return results

    @staticmethod
    def _function_to_search_text(func: Function) -> str:
        parts = [func.name, func.domain or ""]
        for role in (func.trigger, func.condition, func.action, func.benefit):
            parts.extend(fv.desc for fv in role if fv.status == "active")
        return " ".join(parts)

    @staticmethod
    def _matches_filter(func: Function, filters: SearchFilters) -> bool:
        if filters.domain and func.domain not in filters.domain:
            return False
        if filters.source_type and func.source_type not in filters.source_type:
            return False
        if filters.confidence_min is not None and func.confidence < filters.confidence_min:
            return False
        if filters.owner is not None and func.owner != filters.owner:
            return False
        if filters.needs_review is not None and func.needs_review != filters.needs_review:
            return False
        # Datetime filters: compare ISO strings lexicographically
        if filters.updated_after is not None:
            after = (
                filters.updated_after.isoformat()
                if hasattr(filters.updated_after, "isoformat")
                else str(filters.updated_after)
            )
            if func.updated_at and func.updated_at < after:
                return False
        if filters.updated_before is not None:
            before = (
                filters.updated_before.isoformat()
                if hasattr(filters.updated_before, "isoformat")
                else str(filters.updated_before)
            )
            if func.updated_at and func.updated_at > before:
                return False
        return True
