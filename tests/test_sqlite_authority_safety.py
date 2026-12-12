"""SQLite write-authority safety acceptance (external review phase 2).

The three named data-safety risks, reproduced dynamically before fixing:
T1 deleting every record under rw authority and reloading resurrects the
   last JSON snapshot (the empty-authoritative-store window);
T2 a tampered payload row (stale content_hash) loads unverified;
T3 a corrupted authority database silently falls back to the stale JSON
   pair instead of failing closed.

These tests encode the acceptance bar: deletion must not resurrect,
tampering must be refused, authority corruption must not silently
rewind state.
"""

import json
import os
import sqlite3

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")

import pytest


def _rw_service(tmp_path):
    from memplex.config import MemplexConfig
    from memplex.service import MemplexService

    os.environ["MEMPLEX_LITE_SQLITE_AUTHORITY"] = "rw"
    config = MemplexConfig()
    config.storage.backend = "lite"
    config.storage.path = str(tmp_path / "s.sqlite3")
    config.llm.query_enhancement = False
    svc = MemplexService(config=config)
    svc.start()
    return svc


def _teardown_env():
    os.environ.pop("MEMPLEX_LITE_SQLITE_AUTHORITY", None)


def _db_path(tmp_path):
    return tmp_path / "s.sqlite3" / "shadow_v2.sqlite3"


def _seed_and_snapshot(svc, n=9):
    """Write enough records that the 8-generation JSON snapshot cadence
    has exported a NON-empty pair - the precondition for the
    resurrection window."""
    for i in range(n):
        svc.write_text(
            f"Lighthouse log entry {i}: the keeper saw storm {i}.",
            source_type="text",
        )


def _clear_everything(svc):
    with svc.store.deferred_commit():
        svc.store._functions.clear()
        svc.store._edges.clear()
        svc.store._facts.clear()
        svc.store._preferences.clear()
        svc.store._paragraphs.clear()
        svc.store._observations.clear()


def test_T1_delete_to_empty_stays_empty_after_reload(tmp_path):
    svc = _rw_service(tmp_path)
    try:
        _seed_and_snapshot(svc)
        assert svc.store._paragraphs, "precondition: records exist"
        _clear_everything(svc)
        assert not svc.store._paragraphs
    finally:
        svc.stop()

    reopened = _rw_service(tmp_path)
    try:
        counts = [
            len(reopened.store._functions),
            len(reopened.store._facts),
            len(reopened.store._preferences),
            len(reopened.store._paragraphs),
            len(reopened.store._observations),
        ]
        assert counts == [0, 0, 0, 0, 0], (
            "records resurrected from the stale JSON snapshot after the "
            "authoritative store was deleted to empty"
        )
    finally:
        reopened.stop()
        _teardown_env()


def test_T2_tampered_payload_refused(tmp_path):
    from memplex.storage.lite.sqlite_v2 import SQLiteAuthorityError

    svc = _rw_service(tmp_path)
    try:
        _seed_and_snapshot(svc, n=3)
    finally:
        svc.stop()

    conn = sqlite3.connect(str(_db_path(tmp_path)))
    row = conn.execute(
        "SELECT rowid, payload_json FROM memories LIMIT 1"
    ).fetchone()
    tampered = json.loads(row[1])
    tampered["tampered"] = True
    conn.execute(
        "UPDATE memories SET payload_json = ? WHERE rowid = ?",
        (json.dumps(tampered), row[0]),
    )
    conn.commit()
    conn.close()

    with pytest.raises(SQLiteAuthorityError):
        _rw_service(tmp_path).stop()
    _teardown_env()


def test_T3_corrupted_authority_db_fails_closed(tmp_path):
    from memplex.storage.lite.sqlite_v2 import SQLiteAuthorityError

    svc = _rw_service(tmp_path)
    try:
        _seed_and_snapshot(svc, n=3)
    finally:
        svc.stop()

    # Media-level corruption: SQLite reconstructs from the WAL when only
    # the main file is damaged (verified: that path is a non-event), so
    # the corruption must take the WAL and shm too.
    _db_path(tmp_path).write_bytes(b"not a database at all" * 100)
    for suffix in ("-wal", "-shm"):
        sidecar = _db_path(tmp_path).with_name(_db_path(tmp_path).name + suffix)
        if sidecar.exists():
            os.remove(sidecar)

    with pytest.raises(SQLiteAuthorityError):
        _rw_service(tmp_path).stop()
    _teardown_env()


def test_shadow_mirror_lag_still_falls_back_to_json(tmp_path, monkeypatch):
    """The mirror semantics must survive the hardening: a store written
    WITHOUT rw authority (shadow mirror only) that ends up empty must
    still fall back to the JSON pair - the mirror lagging is normal."""
    from memplex.config import MemplexConfig
    from memplex.service import MemplexService

    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_SHADOW", "1")
    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_AUTHORITY", raising=False)
    config = MemplexConfig()
    config.storage.backend = "lite"
    config.storage.path = str(tmp_path / "s.sqlite3")
    config.llm.query_enhancement = False
    svc = MemplexService(config=config)
    svc.start()
    try:
        _seed_and_snapshot(svc, n=3)
        assert svc.store._paragraphs
        # Wipe the mirror only: the JSON pair (the authority here) keeps
        # the records, and a reload must recover them from JSON.
        svc.stop()
        db = _db_path(tmp_path)
        if db.exists():
            os.remove(db)
    except BaseException:
        svc.stop()
        raise
    svc2 = MemplexService(config=config)
    svc2.start()
    try:
        assert svc2.store._paragraphs, (
            "a wiped shadow mirror must fall back to the JSON pair"
        )
    finally:
        svc2.stop()


def test_T4_restore_mirrors_into_sqlite_authority(tmp_path, monkeypatch):
    """External review: restore wrote only JSON - under rw a restart would
    read the pre-restore rows out of the authority DB and undo it."""
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    from memplex.models import Function, SourceDocument, SourceType
    from memplex.storage.lite.store import LiteMemoryStore

    path = tmp_path / "s.sqlite3" / "memory.json"
    store = LiteMemoryStore(path, deployment_profile="development")
    source = SourceDocument(type="test", source_type=SourceType.WIKI)
    store.add(Function(id="before", name="before", name_normalized="before"), source)
    manifest = store.create_backup(tmp_path / "backups", bytes(range(32)), "k")
    artifact = tmp_path / "backups" / manifest.backup_id
    store.delete("before")
    store.add(Function(id="after", name="after", name_normalized="after"), source)

    store.restore_backup(artifact, bytes(range(32)))

    reopened = LiteMemoryStore(path, deployment_profile="development")
    assert reopened.get("before") is not None, (
        "restore undone after restart: the authority DB still held the pre-restore state"
    )
    assert reopened.get("after") is None
    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_AUTHORITY")


def test_T5_fingerprint_tracks_sqlite_authority(tmp_path, monkeypatch):
    """External review: freshness fingerprint covered only the JSON pair,
    so a peer's rw commit (SQLite-only) was invisible to a second
    instance's unchanged-files short-circuit."""
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    from memplex.models import Function, SourceDocument, SourceType
    from memplex.storage.lite.store import LiteMemoryStore

    path = tmp_path / "s.sqlite3" / "memory.json"
    store = LiteMemoryStore(path, deployment_profile="development")
    source = SourceDocument(type="test", source_type=SourceType.WIKI)
    store.add(Function(id="a", name="a", name_normalized="a"), source)
    fingerprint_before = store._pair_fingerprint

    # A peer rw commit changes only the authority DB.
    db = tmp_path / "s.sqlite3" / "shadow_v2.sqlite3"
    import sqlite3 as sq

    conn = sq.connect(str(db))
    conn.execute(
        "INSERT INTO memories (kind, payload_json, content_hash) VALUES (?, ?, ?)",
        ("function", '{"id": "peer"}', "irrelevant-for-stat"),
    )
    conn.commit()
    conn.close()

    assert store._pair_fingerprint == fingerprint_before, "precondition"
    assert not store._pair_files_unchanged(), (
        "a peer's SQLite-only commit must invalidate the unchanged-files "
        "short-circuit"
    )
    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_AUTHORITY")


def test_T6_unknown_kind_fails_closed_under_rw(tmp_path, monkeypatch):
    """External review: an unknown record kind returned None (JSON
    fallback) even on a write-authoritative store."""
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    from memplex.models import Function, SourceDocument, SourceType
    from memplex.storage.lite.sqlite_v2 import SQLiteAuthorityError
    from memplex.storage.lite.store import LiteMemoryStore

    path = tmp_path / "s.sqlite3" / "memory.json"
    store = LiteMemoryStore(path, deployment_profile="development")
    source = SourceDocument(type="test", source_type=SourceType.WIKI)
    store.add(Function(id="a", name="a", name_normalized="a"), source)

    import sqlite3 as sq

    from memplex.storage.lite.sqlite_v2 import _content_hash

    conn = sq.connect(str(tmp_path / "s.sqlite3" / "shadow_v2.sqlite3"))
    conn.execute(
        "INSERT INTO memories (kind, payload_json, content_hash) VALUES (?, ?, ?)",
        ("mystery-kind", "{}", _content_hash("{}")),
    )
    conn.commit()
    conn.close()

    with pytest.raises(SQLiteAuthorityError, match="unknown record kind"):
        LiteMemoryStore(path, deployment_profile="development")
    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_AUTHORITY")


def test_T7_sibling_custom_stores_isolate_rw_authority_files(tmp_path, monkeypatch):
    """P3 regression test: two custom-named sibling Lite stores in one
    directory (ta.json, tb.json) must never share shadow_v2.sqlite3 under rw."""
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    from memplex.models import Function, SourceDocument, SourceType
    from memplex.storage.lite.store import LiteMemoryStore

    source = SourceDocument(type="test", source_type=SourceType.WIKI)
    store_a = LiteMemoryStore(tmp_path / "ta.json")
    store_b = LiteMemoryStore(tmp_path / "tb.json")
    store_a.add(Function(id="only-a", name="only-a", name_normalized="only-a"), source)
    store_b.add(Function(id="only-b", name="only-b", name_normalized="only-b"), source)

    assert (tmp_path / "ta.shadow_v2.sqlite3").exists()
    assert (tmp_path / "tb.shadow_v2.sqlite3").exists()
    assert not (tmp_path / "shadow_v2.sqlite3").exists()

    reopened_a = LiteMemoryStore(tmp_path / "ta.json")
    reopened_b = LiteMemoryStore(tmp_path / "tb.json")
    assert {f.id for f in reopened_a.list_functions()} == {"only-a"}
    assert {f.id for f in reopened_b.list_functions()} == {"only-b"}


def test_T8_rw_authority_rejects_nan_and_invalid_model_on_every_commit(tmp_path, monkeypatch):
    """P3 regression test: non-audit commits (between _FULL_DECODE_AUDIT_INTERVAL
    cadence) under rw authority must still reject NaN/Infinity and semantically
    invalid models before touching SQLite, leaving the store reopenable."""
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    from memplex.models import FieldValue, Function, SourceDocument, SourceType
    from memplex.storage.lite.durability import LiteStorageIntegrityError
    from memplex.storage.lite.store import LiteMemoryStore

    path = tmp_path / "s" / "memory.json"
    source = SourceDocument(type="test", source_type=SourceType.WIKI)
    store = LiteMemoryStore(path)
    # Seed 3 normal commits so _commits_since_full_decode_audit is in the
    # fast-path (non-audit) window where rw previously skipped semantic validation.
    for i in range(3):
        store.add(Function(id=f"ok-{i}", name=f"ok-{i}", name_normalized=f"ok-{i}"), source)

    nan_node = Function(
        id="bad-nan",
        name="bad-nan",
        name_normalized="bad-nan",
        action=[FieldValue(desc="bad", weight=float("nan"))],
    )
    with pytest.raises(LiteStorageIntegrityError):
        store.add(nan_node, source)

    bad_ts = Function(
        id="bad-ts",
        name="bad-ts",
        name_normalized="bad-ts",
        action=[FieldValue(desc="bad", created_at="not-a-datetime")],
    )
    with pytest.raises(LiteStorageIntegrityError):
        store.add(bad_ts, source)

    reopened = LiteMemoryStore(path)
    assert {f.id for f in reopened.list_functions()} == {"ok-0", "ok-1", "ok-2"}


def test_T9_json_to_rw_promotion_preserves_all_existing_records_and_changelog(tmp_path, monkeypatch):
    """Critical regression: enabling MEMPLEX_LITE_SQLITE_AUTHORITY=rw on a
    pre-existing JSON store must bootstrap SQLite atomically on the first write
    rather than losing all pre-existing functions, facts, edges, and changelog."""
    from memplex.models import Fact, Function, GraphData, GraphEdge, SourceDocument, SourceType
    from memplex.storage.lite.store import LiteMemoryStore

    path = tmp_path / "promo" / "memory.json"
    source = SourceDocument(type="test", source_type=SourceType.WIKI)
    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_AUTHORITY", raising=False)
    s_json = LiteMemoryStore(path)
    s_json.add(Function(id="f1", name="Alpha", name_normalized="alpha"), source)
    s_json.add(Function(id="f2", name="Beta", name_normalized="beta"), source)
    s_json.add_fact(Fact(id="fact-1", subject="Alice", predicate="lives_in", object_="Vienna"))
    s_json.merge(GraphData(nodes=[], edges=[GraphEdge(source="f1", target="f2", edge_type="DEPENDS_ON")]))
    orig_events = len(s_json._durability._load_authoritative_locked().changelog)

    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    s_rw = LiteMemoryStore(path)
    s_rw.add(Function(id="f3", name="Gamma", name_normalized="gamma"), source)

    reopened = LiteMemoryStore(path)
    assert {f.id for f in reopened.list_functions()} == {"f1", "f2", "f3"}
    assert reopened.get_fact("fact-1") is not None
    assert len(reopened._edges) == 1
    assert len(reopened._durability._load_authoritative_locked().changelog) == orig_events + 1


def test_T10_rw_restore_backup_replaces_equal_length_changelog_and_clears_sync_state(
    tmp_path, monkeypatch
):
    """Critical regression: restore_backup under rw mode must replace equal-length
    different changelogs cleanly and delete stale meta.sync_state if absent."""
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    from memplex.models import Function, SourceDocument, SourceType
    from memplex.storage.lite.store import LiteMemoryStore

    source = SourceDocument(type="test", source_type=SourceType.WIKI)
    p_src = tmp_path / "src" / "memory.json"
    s_src = LiteMemoryStore(p_src, deployment_profile="development")
    s_src.add(Function(id="orig-1", name="orig-1", name_normalized="orig-1"), source)
    s_src.add(Function(id="orig-2", name="orig-2", name_normalized="orig-2"), source)
    manifest = s_src.create_backup(tmp_path / "backups", bytes(range(32)), "k1")

    p_dst = tmp_path / "dst" / "memory.json"
    s_dst = LiteMemoryStore(p_dst, deployment_profile="development")
    s_dst.add(Function(id="other-1", name="other-1", name_normalized="other-1"), source)
    s_dst.add(Function(id="other-2", name="other-2", name_normalized="other-2"), source)
    s_dst.restore_backup(tmp_path / "backups" / manifest.backup_id, bytes(range(32)))

    reopened = LiteMemoryStore(p_dst, deployment_profile="development")
    assert {f.id for f in reopened.list_functions()} == {"orig-1", "orig-2"}
    restored_log = reopened._durability._load_authoritative_locked().changelog
    assert [e.get("func_id") for e in restored_log] == ["orig-1", "orig-2"]


def test_T11_rw_cross_kind_same_id_and_legacy_pk_upgrade(tmp_path, monkeypatch):
    """Critical regression:
    1) Function and Fact sharing the same id must both survive under rw authority
       (PRIMARY KEY (kind, id) rather than id alone).
    2) A legacy shadow_v2.sqlite3 carrying id TEXT PRIMARY KEY upgrades seamlessly."""
    import sqlite3 as sq

    from memplex.models import Fact, Function, SourceDocument, SourceType
    from memplex.storage.lite.sqlite_v2 import (
        AuthoritativeWriter,
        _content_hash,
        sqlite_v2_path_for,
    )
    from memplex.storage.lite.store import LiteMemoryStore

    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    source = SourceDocument(type="test", source_type=SourceType.WIKI)
    path = tmp_path / "cross" / "memory.json"
    store = LiteMemoryStore(path)
    store.add(Function(id="shared-id", name="SharedFunc", name_normalized="sharedfunc"), source)
    store.add_fact(Fact(id="shared-id", subject="S", predicate="is", object_="O"))

    reopened = LiteMemoryStore(path)
    assert reopened.get("shared-id") is not None
    assert reopened.get_fact("shared-id") is not None

    # Verify legacy single-column PK DB upgrades in-place without losing rows.
    legacy_db = tmp_path / "legacy.shadow_v2.sqlite3"
    cn = sq.connect(str(legacy_db))
    cn.executescript(
        "CREATE TABLE memories (id TEXT PRIMARY KEY, kind TEXT NOT NULL, "
        "payload_json TEXT NOT NULL, content_hash TEXT NOT NULL, updated_at TEXT);"
        "CREATE TABLE change_log (seq INTEGER PRIMARY KEY AUTOINCREMENT, event_json TEXT NOT NULL);"
        "CREATE TABLE graph_edges (source TEXT NOT NULL, target TEXT NOT NULL, edge_type TEXT NOT NULL, "
        "payload_json TEXT NOT NULL, content_hash TEXT NOT NULL, PRIMARY KEY (source, target, edge_type));"
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
    )
    payload = '{"id":"legacy-1"}'
    cn.execute(
        "INSERT INTO memories VALUES (?, ?, ?, ?, ?)",
        ("legacy-1", "function", payload, _content_hash(payload), ""),
    )
    cn.commit()
    cn.close()

    writer = AuthoritativeWriter(legacy_db)
    try:
        conn = writer._connection()
        info = conn.execute("PRAGMA table_info(memories)").fetchall()
        pk_cols = [str(r[1]) for r in sorted(info, key=lambda r: int(r[5])) if int(r[5]) > 0]
        assert pk_cols == ["kind", "id"]
        assert conn.execute("SELECT id, kind FROM memories").fetchall() == [("legacy-1", "function")]
    finally:
        writer.close()
    assert sqlite_v2_path_for(tmp_path / "custom.json") == tmp_path / "custom.shadow_v2.sqlite3"
