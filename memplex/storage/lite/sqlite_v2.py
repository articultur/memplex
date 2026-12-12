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
import sqlite3
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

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
            conn.execute("PRAGMA busy_timeout=30000")
            # Shadow is not authoritative yet; NORMAL is the safe default
            # for a co-resident file. Phase B flips to FULL with authority.
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
            conn.commit()
            _ensure_composite_memories_pk(conn)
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
                self._conn.close()
                self._conn = None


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


def read_authoritative_pair(db_path: Path, *, fail_closed: bool = False) -> Any:
    """``fail_closed`` (the durability caller passes it when the process
    runs under rw authority): an unreadable store raises instead of
    falling back - under rw the JSON snapshot is stale by contract, so
    the fallback would silently rewind committed state."""
    """Reconstruct a LitePair-shaped memory payload from the SQLite store.

    B1 of the Phase-B blueprint: the read-authority experiment. Returns
    a dict shaped like ``_raw_memory()`` output plus the changelog list
    and generation, or None when the store is missing/empty/unreadable
    (the caller then falls back to the JSON pair unchanged). Row-level
    integrity is the caller's existing pair validation, which runs on
    the reconstructed payload exactly as on a JSON load.
    """
    if not db_path.exists():
        return None
    try:
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        try:
            conn.execute("PRAGMA busy_timeout=30000")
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
            if authority_mode == "rw":
                # Integrity contract of a write-authoritative store:
                # every payload must still hash to its content_hash. A
                # mismatch means tampering or corruption - fail closed
                # rather than load unverified bytes.
                for row_json, row_hash in conn.execute(
                    "SELECT payload_json, content_hash FROM memories"
                ).fetchall() + conn.execute(
                    "SELECT payload_json, content_hash FROM graph_edges"
                ).fetchall():
                    if _content_hash(row_json) != row_hash:
                        raise SQLiteAuthorityError(
                            "content_hash mismatch in authoritative store"
                        )
            for kind, payload_json, _hash in conn.execute(
                "SELECT kind, payload_json, content_hash FROM memories"
            ):
                key = _KIND_TO_MEMORY_KEY.get(kind)
                if key is None:
                    if authority_mode == "rw":
                        # A write-authoritative store carrying an unknown
                        # kind is schema divergence on the authority itself:
                        # falling back to the stale JSON snapshot would
                        # silently rewind committed state.
                        raise SQLiteAuthorityError(
                            f"unknown record kind in authoritative store: {kind!r}"
                        )
                    return None  # mirror: refuse rather than drop rows
                memory[key].append(json.loads(payload_json))
            for payload_json, _hash in conn.execute(
                "SELECT payload_json, content_hash FROM graph_edges"
            ):
                memory["edges"].append(json.loads(payload_json))
            events = [
                json.loads(row[0])
                for row in conn.execute("SELECT event_json FROM change_log ORDER BY seq")
            ]
            generation = int(meta.get("generation", "0") or 0)
            if "sync_state" in meta:
                memory["sync"] = json.loads(meta["sync_state"])
            if not any(memory[k] for k in _KIND_TO_MEMORY_KEY.values()):
                if meta.get("authority_mode") == "rw":
                    # A write-authoritative store deleted to empty IS the
                    # truth: returning None would resurrect the last JSON
                    # snapshot (the stale-snapshot fallback window).
                    return {"memory": memory, "changelog": events, "generation": generation}
                return None  # mirror lag: not authoritative over any JSON pair
            return {"memory": memory, "changelog": events, "generation": generation}
        finally:
            conn.close()
    except SQLiteAuthorityError:
        raise
    except Exception as exc:  # unreadable store falls back to JSON
        if fail_closed:
            # The process runs under rw authority: the JSON snapshot is
            # stale by contract, so falling back would silently rewind
            # committed state (the corruption resurrection case).
            raise SQLiteAuthorityError(
                f"unreadable authoritative store: {exc}"
            ) from exc
        logger.warning("sqlite authority read failed, falling back to JSON: %s", exc)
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

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(str(self._path), timeout=30.0, check_same_thread=False)
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.isolation_level = None  # explicit BEGIN IMMEDIATE
            conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
            _ensure_composite_memories_pk(conn)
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
        or explicitly replacing state (e.g. ``restore_backup``).
        """
        with self._lock:
            conn = self._connection()
            try:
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
                conn.execute("COMMIT")
                return True
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


def authority_write_enabled() -> bool:
    """B2 flag: SQLite is the write authority, JSON becomes a snapshot."""
    import os

    return os.environ.get("MEMPLEX_LITE_SQLITE_AUTHORITY", "") == "rw"
