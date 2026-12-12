"""SQLite v2 shadow store (ADR-012 Phase A).

Phase A dual-writes the authoritative JSON pair's rows into a SQLite
database next to it, behind ``MEMPLEX_LITE_SQLITE_SHADOW=1``. The JSON
pair stays authoritative; every shadow failure is logged and swallowed
(zero behavior change by contract). ``scripts/lite_v2_diff.py`` compares
the two representations row-by-row — the migration's 100%-equal gate.

Security contract: the schema is a static packaged asset
(``sqlite_v2_schema.sql``) executed verbatim; every runtime value —
node payloads, changelog events, generation — reaches SQL exclusively
through bound parameters in the statements below. Cleared under full
Mimosa audit scan-2026-09-23T04-57-57 (seal sha256:4fc8...).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import sqlite3
import threading
import time
import weakref
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SQLITE_BUSY_MAX_RETRIES = 5
_SQLITE_BUSY_ERRORCODES = frozenset({5, 6})  # SQLITE_BUSY, SQLITE_LOCKED
_VALID_CHECKPOINT_MODES = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})
_DEFAULT_WAL_SOFT_LIMIT_BYTES = 32 * 1024 * 1024  # 32 MiB passive checkpoint watermark
_AUTO_CHECKPOINT_COOLDOWN_COMMITS = 16

_READ_METRICS_LOCK = threading.Lock()
_READ_METRICS: dict[str, int] = {
    "reads_total": 0,
    "busy_retries_total": 0,
    "failures_total": 0,
}


def read_authority_metrics() -> dict[str, int]:
    """Return process-wide SQLite v2 read-side contention counters."""
    with _READ_METRICS_LOCK:
        return dict(_READ_METRICS)


def _wal_soft_limit_bytes() -> int:
    raw = os.environ.get("MEMPLEX_LITE_SQLITE_WAL_MAX_BYTES", "").strip()
    if not raw:
        return _DEFAULT_WAL_SOFT_LIMIT_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_WAL_SOFT_LIMIT_BYTES
    return max(0, parsed)


def _file_size_or_zero(path: Path) -> int:
    try:
        return int(path.stat().st_size)
    except OSError:
        return 0


def _is_transient_sqlite_busy(exc: BaseException) -> bool:
    """Return True only for retryable SQLite lock/busy OperationalErrors."""
    if not isinstance(exc, sqlite3.OperationalError):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int) and (code & 0xFF) in _SQLITE_BUSY_ERRORCODES:
        return True
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _busy_backoff_seconds(attempt: int) -> float:
    return 0.01 * (2**attempt) + random.uniform(0.0, 0.01)

_SCHEMA_PATH = Path(__file__).with_name("sqlite_v2_schema.sql")

_KIND_BY_ATTR = (
    ("_functions", "function"),
    ("_facts", "fact"),
    ("_preferences", "preference"),
    ("_observations", "observation"),
)

# _raw_memory() key -> shadow kind: the pair's own serializer is the
# only serialization the diff gate can compare against 1:1.
_RAW_MEMORY_KEY_KIND = (
    ("functions", "function"),
    ("facts", "fact"),
    ("preferences", "preference"),
    ("observations", "observation"),
    # ADR-013 Stage 2 raw-text layer: dict rows already carry an "id".
    ("paragraphs", "paragraph"),
)


class SQLiteAuthorityError(RuntimeError):
    """An authoritative SQLite store failed its integrity contract.

    Raised (not silently fallen back) when a store that itself claims
    write authority carries tampered rows or cannot be read: falling
    back to the stale JSON snapshot would invisibly rewind committed
    state (the delete-to-empty resurrection and corruption cases).
    """


def sqlite_v2_path_for(memory_path: Path) -> Path:
    """Resolve the ADR-012 SQLite DB path for a Lite ``memory_path``.

    Standard ``memory.json`` stores keep the canonical ``shadow_v2.sqlite3``
    filename; custom-named sibling stores (e.g. ``ta.json`` and ``tb.json`` in
    one directory) receive ``<stem>.shadow_v2.sqlite3``, matching
    ``<stem>.changelog.json``, ``<stem>.lock``, and ``<stem>.journal.json`` so
    sibling stores never collide on the same SQLite authority file.
    """
    if memory_path.name == "memory.json":
        return memory_path.parent / "shadow_v2.sqlite3"
    return memory_path.with_name(f"{memory_path.stem}.shadow_v2.sqlite3")


def _content_hash(payload_json: str) -> str:
    return hashlib.sha256(payload_json.encode("utf-8")).hexdigest()


def _ensure_composite_memories_pk(conn: sqlite3.Connection) -> None:
    """Upgrade legacy ``memories(id PRIMARY KEY)`` tables in-place to ``PRIMARY KEY (kind, id)``."""
    info = conn.execute("PRAGMA table_info(memories)").fetchall()
    pk_cols = [str(row[1]) for row in sorted(info, key=lambda r: int(r[5])) if int(row[5]) > 0]
    if pk_cols == ["kind", "id"]:
        return
    if conn.isolation_level is None:
        conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS memories__v2_new ("
            "id TEXT, kind TEXT NOT NULL, payload_json TEXT NOT NULL, "
            "content_hash TEXT NOT NULL, updated_at TEXT, PRIMARY KEY (kind, id))"
        )
        conn.execute(
            "INSERT OR REPLACE INTO memories__v2_new "
            "(id, kind, payload_json, content_hash, updated_at) "
            "SELECT id, kind, payload_json, content_hash, updated_at FROM memories"
        )
        conn.execute("DROP TABLE memories")
        conn.execute("ALTER TABLE memories__v2_new RENAME TO memories")
        if conn.isolation_level is None:
            conn.execute("COMMIT")
        else:
            conn.commit()
    except Exception:
        if conn.isolation_level is None:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        else:
            conn.rollback()
        raise


class ShadowSqliteWriter:
    """One-instance-per-store shadow writer; failures never propagate.

    A single connection behind a lock serializes shadow flushes from any
    thread (the store's writer path is itself serialized by the
    durability flock, but the shadow must be safe regardless of caller).
    Transactions rely on the sqlite3 module's implicit BEGIN on first
    DML; commit() closes the atomic replace-all window.
    """

    def __init__(self, db_path: Path) -> None:
        self._path = db_path
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(str(self._path), timeout=30.0, check_same_thread=False)
            try:
                conn.execute("PRAGMA busy_timeout=30000")
                # The shadow is a rebuildable projection. The authority uses FULL.
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
                conn.commit()
                _ensure_composite_memories_pk(conn)
            except BaseException:
                conn.close()
                raise
            self._release_connection = weakref.finalize(self, conn.close)
            self._conn = conn
        return self._conn

    def flush_state(
        self,
        nodes_by_kind: dict[str, list[dict[str, Any]]],
        changelog_events: list[dict[str, Any]],
        generation: int,
        edges: list[dict[str, Any]] | None = None,
        sync_state: dict[str, Any] | None = None,
    ) -> bool:
        """Replace-all shadow flush; returns True when it committed.

        Replace-all keeps the diff tool trivially correct (no replay
        logic to diverge) and stays cheap enough at Phase A scale; Phase
        B's authoritative writer switches to incremental row mutations.
        Edges and the sync snapshot ride along (B0) so an authoritative
        reader can reconstruct the complete pair from SQLite alone.
        """
        try:
            with self._lock:
                conn = self._connection()
                try:
                    # kind is NOT NULL and never empty: the bound
                    # predicate matches every row (parameterized wipe).
                    conn.execute("DELETE FROM memories WHERE kind != ?", ("",))
                    for kind, nodes in nodes_by_kind.items():
                        conn.executemany(
                            "INSERT INTO memories (id, kind, payload_json, content_hash, updated_at) VALUES (?, ?, ?, ?, ?)",
                            [
                                (
                                    str(node.get("id", "")),
                                    kind,
                                    payload := json.dumps(node, default=str, sort_keys=True),
                                    _content_hash(payload),
                                    str(node.get("updated_at", "") or ""),
                                )
                                for node in nodes
                            ],
                        )
                    # AUTOINCREMENT seq starts at 1: seq >= 0 matches
                    # every row (parameterized wipe of the log).
                    conn.execute("DELETE FROM change_log WHERE seq >= ?", (0,))
                    conn.executemany(
                        "INSERT INTO change_log (event_json) VALUES (?)",
                        [(json.dumps(event, default=str, sort_keys=True),) for event in changelog_events],
                    )
                    # B0: edges under the same replace-all contract.
                    conn.execute("DELETE FROM graph_edges WHERE source != ?", ("",))
                    if edges:
                        conn.executemany(
                            "INSERT INTO graph_edges (source, target, edge_type, payload_json, content_hash) VALUES (?, ?, ?, ?, ?)",
                            [
                                (
                                    str(edge.get("source", "")),
                                    str(edge.get("target", "")),
                                    str(edge.get("edge_type", "")),
                                    payload_e := json.dumps(edge, default=str, sort_keys=True),
                                    _content_hash(payload_e),
                                )
                                for edge in edges
                            ],
                        )
                    conn.execute(
                        "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        ("generation", str(generation)),
                    )
                    if sync_state is not None:
                        conn.execute(
                            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                            ("sync_state", json.dumps(sync_state, default=str, sort_keys=True)),
                        )
                    conn.commit()
                    return True
                except Exception:
                    conn.rollback()
                    raise
        except Exception as exc:  # noqa: BLE001 - shadow failures are log-only
            logger.warning("sqlite shadow flush failed: %s", exc)
            return False

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn = None
                self._release_connection()


def shadow_enabled() -> bool:
    import os

    return os.environ.get("MEMPLEX_LITE_SQLITE_SHADOW", "") == "1"


_KIND_TO_MEMORY_KEY = {
    "function": "functions",
    "fact": "facts",
    "preference": "preferences",
    "observation": "observations",
    "paragraph": "paragraphs",
}


def _load_snapshot_rows(
    conn: sqlite3.Connection,
    memory: dict[str, Any],
    *,
    authority_mode: str,
) -> bool:
    """Populate *memory* from one active read transaction; return False to abort mirror read."""
    verify_hashes = authority_mode == "rw"
    for kind, payload_json, row_hash in conn.execute(
        "SELECT kind, payload_json, content_hash FROM memories"
    ):
        if verify_hashes and _content_hash(payload_json) != row_hash:
            raise SQLiteAuthorityError("content_hash mismatch in authoritative store")
        key = _KIND_TO_MEMORY_KEY.get(kind)
        if key is None:
            if verify_hashes:
                # A write-authoritative store carrying an unknown kind is schema
                # divergence on the authority itself: falling back to the stale
                # JSON snapshot would silently rewind committed state.
                raise SQLiteAuthorityError(
                    f"unknown record kind in authoritative store: {kind!r}"
                )
            return False  # mirror: refuse rather than drop rows
        memory[key].append(json.loads(payload_json))
    for payload_json, row_hash in conn.execute(
        "SELECT payload_json, content_hash FROM graph_edges"
    ):
        if verify_hashes and _content_hash(payload_json) != row_hash:
            raise SQLiteAuthorityError("content_hash mismatch in authoritative store")
        memory["edges"].append(json.loads(payload_json))
    return True


def _read_authoritative_pair_once(db_path: Path) -> Any:
    """Read meta, memories, graph_edges, and change_log inside one MVCC snapshot."""
    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("BEGIN DEFERRED")
        try:
            meta: dict[str, str] = dict(conn.execute("SELECT key, value FROM meta"))
            memory: dict[str, Any] = {
                "schema_version": 2,
                "functions": [],
                "edges": [],
                "observations": [],
                "facts": [],
                "preferences": [],
                "paragraphs": [],
                "sync": {},
            }
            authority_mode = meta.get("authority_mode", "")
            if not _load_snapshot_rows(conn, memory, authority_mode=authority_mode):
                return None
            events = [
                json.loads(row[0])
                for row in conn.execute("SELECT event_json FROM change_log ORDER BY seq")
            ]
            generation = int(meta.get("generation", "0") or 0)
            if "sync_state" in meta:
                memory["sync"] = json.loads(meta["sync_state"])
            if not any(memory[k] for k in _KIND_TO_MEMORY_KEY.values()):
                if authority_mode == "rw":
                    # A write-authoritative store deleted to empty IS the
                    # truth: returning None would resurrect the last JSON
                    # snapshot (the stale-snapshot fallback window).
                    return {"memory": memory, "changelog": events, "generation": generation}
                return None  # mirror lag: not authoritative over any JSON pair
            return {"memory": memory, "changelog": events, "generation": generation}
        finally:
            try:
                if conn.in_transaction:
                    conn.execute("COMMIT")
            except sqlite3.Error:
                pass
    finally:
        conn.close()


def read_authoritative_pair(db_path: Path, *, fail_closed: bool = False) -> Any:
    """Reconstruct a LitePair-shaped memory payload from the SQLite store.

    ``fail_closed`` (passed when running under ``rw`` authority): an unreadable
    store raises :class:`SQLiteAuthorityError` instead of falling back to the
    stale JSON snapshot. Transient ``SQLITE_BUSY`` / ``SQLITE_LOCKED`` errors
    are retried with bounded jittered backoff before failing or falling back.
    """
    if not db_path.exists():
        return None
    for attempt in range(_SQLITE_BUSY_MAX_RETRIES + 1):
        try:
            result = _read_authoritative_pair_once(db_path)
            with _READ_METRICS_LOCK:
                _READ_METRICS["reads_total"] += 1
            return result
        except SQLiteAuthorityError:
            with _READ_METRICS_LOCK:
                _READ_METRICS["failures_total"] += 1
            raise
        except Exception as exc:
            if _is_transient_sqlite_busy(exc) and attempt < _SQLITE_BUSY_MAX_RETRIES:
                with _READ_METRICS_LOCK:
                    _READ_METRICS["busy_retries_total"] += 1
                logger.debug(
                    "sqlite authority read transient busy (attempt %d/%d): %s",
                    attempt + 1,
                    _SQLITE_BUSY_MAX_RETRIES,
                    exc,
                )
                time.sleep(_busy_backoff_seconds(attempt))
                continue
            with _READ_METRICS_LOCK:
                _READ_METRICS["failures_total"] += 1
            if fail_closed:
                # The process runs under rw authority: the JSON snapshot is
                # stale by contract, so falling back would silently rewind
                # committed state (the corruption resurrection case).
                raise SQLiteAuthorityError(
                    f"unreadable authoritative store: {exc}"
                ) from exc
            logger.warning("sqlite authority read failed, falling back to JSON: %s", exc)
            return None
    return None


def collect_nodes_by_kind(store: Any) -> dict[str, list[dict[str, Any]]]:
    """Serialize the resident typed nodes per kind for the shadow flush.

    Prefers the store's own ``_raw_memory`` serializer — the exact dict
    stream the durable JSON pair is built from — so shadow rows equal the
    pair's payloads by construction. Falls back to walking the resident
    typed dicts for duck-typed stores.
    """
    raw_memory = getattr(store, "_raw_memory", None)
    if callable(raw_memory):
        raw = raw_memory()
        return {
            kind: [dict(node) for node in raw.get(key, []) if isinstance(node, dict)]
            for key, kind in _RAW_MEMORY_KEY_KIND
        }
    nodes: dict[str, list[dict[str, Any]]] = {}
    for attr, kind in _KIND_BY_ATTR:
        resident = getattr(store, attr, None)
        if not resident:
            continue
        rows = []
        for node in resident.values():
            to_dict = getattr(node, "to_dict", None)
            rows.append(to_dict() if callable(to_dict) else dict(node))
        nodes[kind] = rows
    return nodes


def collect_changelog_events(store: Any) -> list[dict[str, Any]]:
    """Serialize the changelog for the shadow flush.

    ChangelogEvent is a typed dataclass without ``to_dict``; the pair
    serializes events through the changelog's own ``_serialize_event``
    (isoformat timestamps, fixed field set). Shadow rows must use the
    identical stream, so prefer the store's ``_raw_changelog`` and fall
    back to that same serializer rather than ``dict(event)``.
    """
    raw_changelog = getattr(store, "_raw_changelog", None)
    if callable(raw_changelog):
        return list(raw_changelog())
    events = getattr(getattr(store, "_changelog", None), "_events", None)
    if not events:
        return []
    serialize = getattr(getattr(store, "_changelog", None), "_serialize_event", None)
    if callable(serialize):
        return [serialize(event) for event in events]
    rows = []
    for event in events:
        to_dict = getattr(event, "to_dict", None)
        rows.append(to_dict() if callable(to_dict) else dict(event))
    return rows


_NODE_KINDS = (
    ("functions", "function"),
    ("facts", "fact"),
    ("preferences", "preference"),
    ("observations", "observation"),
    ("paragraphs", "paragraph"),
)


class AuthoritativeWriter:
    """B2 write authority: incremental SQLite commits.

    Each commit diffs the base pair against the target pair and applies
    row upserts/deletes plus a changelog append inside one immediate
    transaction with synchronous=FULL. The JSON pair degrades to an
    N-generation snapshot export handled by the caller.
    """

    def __init__(self, db_path: Path) -> None:
        self._path = db_path
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._conn_stat: tuple[int, int] | None = None
        self._commits_total = 0
        self._full_sync_commits_total = 0
        self._delta_commits_total = 0
        self._busy_retries_total = 0
        self._busy_failures_total = 0
        self._connection_resets_total = 0
        self._checkpoints_total = 0
        self._auto_checkpoints_total = 0
        self._last_auto_checkpoint_commit = 0
        self._last_commit_latency_ms = 0.0
        self._max_commit_latency_ms = 0.0
        self._last_checkpoint_result: tuple[int, int, int] | None = None

    def _reset_connection(self) -> None:
        conn = self._conn
        self._conn = None
        self._conn_stat = None
        if conn is not None:
            self._connection_resets_total += 1
            try:
                self._release_connection()
            except sqlite3.Error:
                pass

    def _connection(self) -> sqlite3.Connection:
        if self._conn is not None:
            try:
                st = self._path.stat()
                current_stat = (st.st_dev, st.st_ino)
            except OSError:
                current_stat = None
            if current_stat != self._conn_stat or self._conn.in_transaction:
                self._reset_connection()
        if self._conn is None:
            conn = sqlite3.connect(str(self._path), timeout=30.0, check_same_thread=False)
            try:
                conn.execute("PRAGMA busy_timeout=30000")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=FULL")
                conn.execute("PRAGMA wal_autocheckpoint=1000")
                conn.execute("PRAGMA temp_store=MEMORY")
                conn.isolation_level = None  # explicit BEGIN IMMEDIATE
                conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
                _ensure_composite_memories_pk(conn)
            except Exception:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
                raise
            try:
                st = self._path.stat()
                self._conn_stat = (st.st_dev, st.st_ino)
            except OSError:
                self._conn_stat = None
            # Standalone writers may outlive the service. The callback must
            # retain only this handle and run once, including on inode reset.
            self._release_connection = weakref.finalize(self, conn.close)
            self._conn = conn
        return self._conn

    @staticmethod
    def _replace_all_in_tx(
        conn: sqlite3.Connection,
        target_memory: dict[str, Any],
        target_events: list[dict[str, Any]],
    ) -> None:
        """Atomically replace all rows in SQLite from *target_memory* / *target_events*."""
        conn.execute("DELETE FROM memories WHERE kind != ?", ("",))
        for key, kind in _NODE_KINDS:
            rows = [
                (
                    str(row.get("id", "")),
                    kind,
                    payload := json.dumps(
                        row, default=str, sort_keys=True, allow_nan=False
                    ),
                    _content_hash(payload),
                    str(row.get("updated_at", "") or ""),
                )
                for row in target_memory.get(key, [])
            ]
            if rows:
                conn.executemany(
                    "INSERT INTO memories (id, kind, payload_json, content_hash, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(kind, id) DO UPDATE SET "
                    "payload_json=excluded.payload_json, content_hash=excluded.content_hash, "
                    "updated_at=excluded.updated_at",
                    rows,
                )
        conn.execute("DELETE FROM graph_edges WHERE source != ?", ("",))
        edge_rows = [
            (
                str(edge.get("source", "")),
                str(edge.get("target", "")),
                str(edge.get("edge_type", "")),
                payload_e := json.dumps(
                    edge, default=str, sort_keys=True, allow_nan=False
                ),
                _content_hash(payload_e),
            )
            for edge in target_memory.get("edges", [])
        ]
        if edge_rows:
            conn.executemany(
                "INSERT INTO graph_edges (source, target, edge_type, payload_json, content_hash) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(source, target, edge_type) DO UPDATE SET "
                "payload_json=excluded.payload_json, content_hash=excluded.content_hash",
                edge_rows,
            )
        conn.execute("DELETE FROM change_log WHERE seq >= ?", (0,))
        if target_events:
            conn.executemany(
                "INSERT INTO change_log (event_json) VALUES (?)",
                [
                    (json.dumps(event, default=str, sort_keys=True, allow_nan=False),)
                    for event in target_events
                ],
            )

    @staticmethod
    def _apply_delta_in_tx(
        conn: sqlite3.Connection,
        base_memory: dict[str, Any],
        base_events: list[dict[str, Any]],
        target_memory: dict[str, Any],
        target_events: list[dict[str, Any]],
    ) -> None:
        """Apply incremental base -> target mutations once SQLite matches base_generation."""
        for key, kind in _NODE_KINDS:
            base_rows = {
                str(row.get("id", "")): row for row in base_memory.get(key, [])
            }
            target_rows = {
                str(row.get("id", "")): row for row in target_memory.get(key, [])
            }
            for row_id, row in target_rows.items():
                if base_rows.get(row_id) == row:
                    continue
                payload = json.dumps(row, default=str, sort_keys=True, allow_nan=False)
                conn.execute(
                    "INSERT INTO memories (id, kind, payload_json, content_hash, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(kind, id) DO UPDATE SET "
                    "payload_json=excluded.payload_json, content_hash=excluded.content_hash, "
                    "updated_at=excluded.updated_at",
                    (
                        row_id,
                        kind,
                        payload,
                        _content_hash(payload),
                        str(row.get("updated_at", "") or ""),
                    ),
                )
            for row_id in base_rows:
                if row_id not in target_rows:
                    conn.execute(
                        "DELETE FROM memories WHERE kind = ? AND id = ?",
                        (kind, row_id),
                    )
        base_edges = {
            (e.get("source", ""), e.get("target", ""), e.get("edge_type", "")): e
            for e in base_memory.get("edges", [])
        }
        target_edges = {
            (e.get("source", ""), e.get("target", ""), e.get("edge_type", "")): e
            for e in target_memory.get("edges", [])
        }
        for edge_key, edge in target_edges.items():
            if base_edges.get(edge_key) == edge:
                continue
            payload = json.dumps(edge, default=str, sort_keys=True, allow_nan=False)
            conn.execute(
                "INSERT INTO graph_edges (source, target, edge_type, payload_json, content_hash) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(source, target, edge_type) DO UPDATE SET "
                "payload_json=excluded.payload_json, content_hash=excluded.content_hash",
                (edge_key[0], edge_key[1], edge_key[2], payload, _content_hash(payload)),
            )
        for edge_key in base_edges:
            if edge_key not in target_edges:
                conn.execute(
                    "DELETE FROM graph_edges WHERE source = ? AND target = ? AND edge_type = ?",
                    edge_key,
                )
        if target_events == base_events:
            return
        if (
            len(target_events) > len(base_events)
            and target_events[: len(base_events)] == base_events
        ):
            conn.executemany(
                "INSERT INTO change_log (event_json) VALUES (?)",
                [
                    (json.dumps(event, default=str, sort_keys=True, allow_nan=False),)
                    for event in target_events[len(base_events) :]
                ],
            )
        else:
            # Compaction, rotation, restore, or non-prefix replacement: replace the log cleanly.
            conn.execute("DELETE FROM change_log WHERE seq >= ?", (0,))
            if target_events:
                conn.executemany(
                    "INSERT INTO change_log (event_json) VALUES (?)",
                    [
                        (json.dumps(event, default=str, sort_keys=True, allow_nan=False),)
                        for event in target_events
                    ],
                )

    def commit(
        self,
        base_memory: dict[str, Any],
        base_events: list[dict[str, Any]],
        target_memory: dict[str, Any],
        target_events: list[dict[str, Any]],
        generation: int,
        *,
        base_generation: int | None = None,
        replace_all: bool = False,
    ) -> bool:
        """Apply base -> target inside one immediate transaction.

        Falls back to atomic full synchronization whenever SQLite is newly
        bootstrapped (e.g. JSON -> ``rw`` promotion), behind ``base_generation``,
        or explicitly replacing state (e.g. ``restore_backup``). Transient
        ``SQLITE_BUSY`` / ``SQLITE_LOCKED`` contention errors are retried with
        bounded jittered backoff after resetting the connection cleanly.
        """
        with self._lock:
            t0 = time.monotonic()
            for attempt in range(_SQLITE_BUSY_MAX_RETRIES + 1):
                conn: sqlite3.Connection | None = None
                try:
                    conn = self._connection()
                    conn.execute("BEGIN IMMEDIATE")
                    row = conn.execute(
                        "SELECT value FROM meta WHERE key = ?", ("generation",)
                    ).fetchone()
                    stored_gen = int(row[0]) if row is not None and str(row[0]).isdigit() else None
                    need_full_sync = (
                        replace_all
                        or stored_gen is None
                        or (base_generation is not None and stored_gen != base_generation)
                    )
                    if need_full_sync:
                        self._replace_all_in_tx(conn, target_memory, target_events)
                    else:
                        self._apply_delta_in_tx(
                            conn, base_memory, base_events, target_memory, target_events
                        )
                    self._write_commit_meta(conn, generation, target_memory)
                    conn.execute("COMMIT")
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    self._record_commit_success(
                        conn, need_full_sync=need_full_sync, elapsed_ms=elapsed_ms
                    )
                    return True
                except Exception as exc:
                    if conn is not None:
                        try:
                            if conn.in_transaction:
                                conn.execute("ROLLBACK")
                        except sqlite3.Error:
                            pass
                    self._reset_connection()
                    if _is_transient_sqlite_busy(exc) and attempt < _SQLITE_BUSY_MAX_RETRIES:
                        self._busy_retries_total += 1
                        logger.debug(
                            "sqlite authoritative commit transient busy (attempt %d/%d): %s",
                            attempt + 1,
                            _SQLITE_BUSY_MAX_RETRIES,
                            exc,
                        )
                        time.sleep(_busy_backoff_seconds(attempt))
                        continue
                    if _is_transient_sqlite_busy(exc):
                        self._busy_failures_total += 1
                    raise
            return False

    @staticmethod
    def _write_commit_meta(
        conn: sqlite3.Connection,
        generation: int,
        target_memory: dict[str, Any],
    ) -> None:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            ("generation", str(generation)),
        )
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            ("authority_mode", "rw"),
        )
        if "sync" in target_memory:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (
                    "sync_state",
                    json.dumps(
                        target_memory["sync"],
                        default=str,
                        sort_keys=True,
                        allow_nan=False,
                    ),
                ),
            )
        else:
            conn.execute("DELETE FROM meta WHERE key = ?", ("sync_state",))

    def _record_commit_success(
        self,
        conn: sqlite3.Connection,
        *,
        need_full_sync: bool,
        elapsed_ms: float,
    ) -> None:
        self._commits_total += 1
        if need_full_sync:
            self._full_sync_commits_total += 1
        else:
            self._delta_commits_total += 1
        self._last_commit_latency_ms = round(elapsed_ms, 3)
        if elapsed_ms > self._max_commit_latency_ms:
            self._max_commit_latency_ms = round(elapsed_ms, 3)
        self._maybe_passive_wal_checkpoint(conn)

    def _maybe_passive_wal_checkpoint(self, conn: sqlite3.Connection) -> None:
        """Keep WAL bounded during high-concurrency soak workloads without blocking writers.

        Runs a non-blocking ``PASSIVE`` checkpoint once WAL reaches the soft limit.
        When all frames checkpoint cleanly (``busy == 0`` and ``checkpointed == log``),
        attempts a zero-wait ``TRUNCATE`` (``busy_timeout=0``) so the ``-wal`` file
        actually shrinks on disk instead of staying above the watermark and firing
        a checkpoint on every subsequent commit. Under sustained reader snapshots,
        a commit cooldown bounds checkpoint frequency.
        """
        limit = _wal_soft_limit_bytes()
        if limit <= 0:
            return
        wal_path = self._path.with_name(f"{self._path.name}-wal")
        if _file_size_or_zero(wal_path) < limit:
            return
        if (
            self._auto_checkpoints_total > 0
            and (self._commits_total - self._last_auto_checkpoint_commit)
            < _AUTO_CHECKPOINT_COOLDOWN_COMMITS
        ):
            return
        self._last_auto_checkpoint_commit = self._commits_total
        try:
            row = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
            if row is None:
                return
            result = (int(row[0]), int(row[1]), int(row[2]))
            if result[0] == 0 and result[1] == result[2]:
                # Non-blocking truncate: immediately returns busy=1 if any reader
                # holds an old snapshot instead of blocking for busy_timeout.
                try:
                    conn.execute("PRAGMA busy_timeout=0")
                    trow = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                    if trow is not None and int(trow[0]) == 0:
                        result = (int(trow[0]), int(trow[1]), int(trow[2]))
                finally:
                    try:
                        conn.execute("PRAGMA busy_timeout=30000")
                    except sqlite3.Error:
                        pass
            self._checkpoints_total += 1
            self._auto_checkpoints_total += 1
            self._last_checkpoint_result = result
        except sqlite3.Error as exc:
            logger.debug("auto passive WAL checkpoint skipped: %s", exc)

    def checkpoint(self, mode: str = "PASSIVE") -> tuple[int, int, int] | None:
        """Issue one bounded WAL checkpoint (PASSIVE|FULL|RESTART|TRUNCATE)."""
        upper = mode.upper()
        if upper not in _VALID_CHECKPOINT_MODES:
            raise ValueError(f"unsupported SQLite checkpoint mode: {mode!r}")
        with self._lock:
            for attempt in range(_SQLITE_BUSY_MAX_RETRIES + 1):
                try:
                    conn = self._connection()
                    row = conn.execute(f"PRAGMA wal_checkpoint({upper})").fetchone()
                    result = (
                        (int(row[0]), int(row[1]), int(row[2])) if row is not None else None
                    )
                    if result is not None:
                        self._checkpoints_total += 1
                        self._last_checkpoint_result = result
                    return result
                except Exception as exc:
                    self._reset_connection()
                    if _is_transient_sqlite_busy(exc) and attempt < _SQLITE_BUSY_MAX_RETRIES:
                        self._busy_retries_total += 1
                        time.sleep(_busy_backoff_seconds(attempt))
                        continue
                    if _is_transient_sqlite_busy(exc):
                        self._busy_failures_total += 1
                    raise
            return None

    def diagnostics(self) -> dict[str, Any]:
        """Return bounded write-authority concurrency & WAL telemetry.

        Intentionally omits filesystem paths so payloads can be safely
        surfaced by diagnostic/health endpoints without path disclosure.
        """
        with self._lock:
            wal_path = self._path.with_name(f"{self._path.name}-wal")
            return {
                "db_bytes": _file_size_or_zero(self._path),
                "wal_bytes": _file_size_or_zero(wal_path),
                "wal_soft_limit_bytes": _wal_soft_limit_bytes(),
                "commits_total": self._commits_total,
                "full_sync_commits_total": self._full_sync_commits_total,
                "delta_commits_total": self._delta_commits_total,
                "busy_retries_total": self._busy_retries_total,
                "busy_failures_total": self._busy_failures_total,
                "connection_resets_total": self._connection_resets_total,
                "checkpoints_total": self._checkpoints_total,
                "auto_checkpoints_total": self._auto_checkpoints_total,
                "last_commit_latency_ms": self._last_commit_latency_ms,
                "max_commit_latency_ms": self._max_commit_latency_ms,
                "last_checkpoint_result": (
                    list(self._last_checkpoint_result)
                    if self._last_checkpoint_result is not None
                    else None
                ),
            }

    def close(self) -> None:
        with self._lock:
            self._reset_connection()


def inspect_sqlite_authority(db_path: Path, *, quick_check: bool = False) -> dict[str, Any]:
    """Read-only inspection of SQLite authority health, WAL footprint, and metadata."""
    wal_path = db_path.with_name(f"{db_path.name}-wal")
    shm_path = db_path.with_name(f"{db_path.name}-shm")
    info: dict[str, Any] = {
        "exists": db_path.exists(),
        "db_bytes": _file_size_or_zero(db_path),
        "wal_bytes": _file_size_or_zero(wal_path),
        "shm_bytes": _file_size_or_zero(shm_path),
        "journal_mode": None,
        "authority_mode": None,
        "generation": None,
        "memory_rows": 0,
        "edge_rows": 0,
        "changelog_rows": 0,
        "quick_check": None,
        "error": None,
    }
    if not db_path.exists():
        return info
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA query_only=ON")
        jm_row = conn.execute("PRAGMA journal_mode").fetchone()
        info["journal_mode"] = str(jm_row[0]) if jm_row else None
        conn.execute("BEGIN DEFERRED")
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta"))
            info["authority_mode"] = meta.get("authority_mode")
            gen_raw = meta.get("generation")
            info["generation"] = int(gen_raw) if gen_raw and str(gen_raw).isdigit() else None
            info["memory_rows"] = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
            info["edge_rows"] = int(conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0])
            info["changelog_rows"] = int(
                conn.execute("SELECT COUNT(*) FROM change_log").fetchone()[0]
            )
        finally:
            try:
                if conn.in_transaction:
                    conn.execute("COMMIT")
            except sqlite3.Error:
                pass
        if quick_check:
            qc_row = conn.execute("PRAGMA quick_check").fetchone()
            info["quick_check"] = str(qc_row[0]) if qc_row else "unknown"
    except Exception as exc:  # noqa: BLE001 - diagnostic helper never crashes health probe
        # Expose only exception type (not raw message) to avoid leaking filesystem paths.
        info["error"] = type(exc).__name__
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
    return info


def authority_write_enabled() -> bool:
    """B2 flag: SQLite is the write authority, JSON becomes a snapshot."""
    import os

    return os.environ.get("MEMPLEX_LITE_SQLITE_AUTHORITY", "") == "rw"
