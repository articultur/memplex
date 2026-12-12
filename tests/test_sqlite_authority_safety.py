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


def test_T12_rw_transient_busy_retry_stale_inode_and_checkpoint(tmp_path, monkeypatch):
    """Hardened AuthoritativeWriter & read_authoritative_pair:
    1) Transient SQLITE_BUSY OperationalError retries with bounded backoff and succeeds.
    2) External file replacement (inode change) invalidates cached connection cleanly.
    3) WAL checkpoint executes cleanly and rejects invalid modes."""
    import sqlite3 as sq

    from memplex.storage.lite import sqlite_v2 as sv2

    monkeypatch.setattr(sv2, "_busy_backoff_seconds", lambda _attempt: 0.0)
    db_path = tmp_path / "hardened.sqlite3"
    writer = sv2.AuthoritativeWriter(db_path)
    try:
        base = {"schema_version": 2, "functions": [], "edges": [], "observations": [], "facts": [], "preferences": [], "paragraphs": [], "sync": {}}
        target1 = {
            **base,
            "functions": [{"id": "fn-1", "name": "One", "updated_at": "2026-01-01T00:00:00Z"}],
        }
        assert writer.commit(base, [], target1, [], generation=1, replace_all=True)

        # 1. Inject 2 transient SQLITE_BUSY errors into commit -> must retry and succeed.
        orig_conn = writer._connection
        attempts = {"n": 0}

        def _flaky_conn():
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise sq.OperationalError("database is locked")
            return orig_conn()

        monkeypatch.setattr(writer, "_connection", _flaky_conn)
        target2 = {
            **base,
            "functions": [
                {"id": "fn-1", "name": "One", "updated_at": "2026-01-01T00:00:00Z"},
                {"id": "fn-2", "name": "Two", "updated_at": "2026-01-02T00:00:00Z"},
            ],
        }
        assert writer.commit(target1, [], target2, [], generation=2, base_generation=1)
        assert attempts["n"] == 3
        monkeypatch.setattr(writer, "_connection", orig_conn)

        # 2. Inject 2 transient SQLITE_BUSY errors into read_authoritative_pair(fail_closed=True).
        read_attempts = {"n": 0}
        orig_read_once = sv2._read_authoritative_pair_once

        def _flaky_read(path):
            read_attempts["n"] += 1
            if read_attempts["n"] <= 2:
                raise sq.OperationalError("database is locked")
            return orig_read_once(path)

        monkeypatch.setattr(sv2, "_read_authoritative_pair_once", _flaky_read)
        loaded = sv2.read_authoritative_pair(db_path, fail_closed=True)
        assert read_attempts["n"] == 3
        assert loaded["generation"] == 2
        assert {f["id"] for f in loaded["memory"]["functions"]} == {"fn-1", "fn-2"}
        monkeypatch.setattr(sv2, "_read_authoritative_pair_once", orig_read_once)

        # 3. External atomic file replacement (new inode) must not write into unlinked inode.
        old_conn = writer._connection()
        replacement = tmp_path / "replacement.sqlite3"
        replacement.write_bytes(db_path.read_bytes())
        replacement.replace(db_path)
        new_conn = writer._connection()
        assert new_conn is not old_conn

        # 4. WAL checkpoint succeeds and validates mode.
        ckpt = writer.checkpoint("PASSIVE")
        assert ckpt is not None and len(ckpt) == 3
        with pytest.raises(ValueError, match="unsupported SQLite checkpoint mode"):
            writer.checkpoint("INVALID")

        # 5. Extended SQLite busy error code (SQLITE_BUSY_RECOVERY=261) is classified transient.
        ext_err = sq.OperationalError("custom message")
        ext_err.sqlite_errorcode = 261
        assert sv2._is_transient_sqlite_busy(ext_err) is True

        # 6. Concurrent WAL writer + MVCC reader never observes a torn (generation, rows, changelog) pair.
        import threading

        stop = threading.Event()
        writer_errors: list[BaseException] = []
        torn_reads: list[tuple[int, int, int]] = []

        def _commit_loop():
            try:
                prev_mem = target2
                prev_ev: list[dict] = []
                for gen in range(3, 35):
                    next_mem = {
                        **base,
                        "functions": [
                            {
                                "id": f"fn-{i}",
                                "name": f"N{i}",
                                "updated_at": f"2026-01-01T00:00:{i:02d}Z",
                            }
                            for i in range(1, gen + 1)
                        ],
                    }
                    next_ev = [{"id": i, "action": "add"} for i in range(1, gen + 1)]
                    writer.commit(prev_mem, prev_ev, next_mem, next_ev, generation=gen, base_generation=gen - 1)
                    prev_mem = next_mem
                    prev_ev = next_ev
            except BaseException as exc:  # noqa: BLE001
                writer_errors.append(exc)
            finally:
                stop.set()

        t = threading.Thread(target=_commit_loop)
        t.start()
        try:
            while not stop.is_set():
                snap = sv2.read_authoritative_pair(db_path, fail_closed=True)
                assert snap is not None
                gen = snap["generation"]
                fn_count = len(snap["memory"]["functions"])
                ev_count = len(snap["changelog"])
                # For gen >= 3, fn_count == gen and ev_count == gen atomically in the MVCC snapshot.
                if gen >= 3 and (fn_count != gen or ev_count != gen):
                    torn_reads.append((gen, fn_count, ev_count))
        finally:
            t.join()
        assert not writer_errors
        assert not torn_reads
    finally:
        writer.close()


def test_T11_rw_authority_diagnostics_wal_watermark_and_service_health(tmp_path, monkeypatch):
    """ADR-012 soak readiness instrumentation: AuthoritativeWriter tracks
    commits/retries/resets/latencies, enforces soft WAL auto-checkpoint watermark,
    and LiteMemoryStore / MemplexService.health expose non-mutating diagnostics
    while leaving default JSON authority untouched."""
    from memplex.config import MemplexConfig
    from memplex.models import Function, SourceDocument, SourceType
    from memplex.service import MemplexService
    from memplex.storage.lite import sqlite_v2 as sv2
    from memplex.storage.lite.store import LiteMemoryStore

    # 1. Default JSON mode remains untouched and does not inject sqlite_authority into health.
    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_AUTHORITY", raising=False)
    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_SHADOW", raising=False)
    cfg_json = MemplexConfig()
    cfg_json.storage.backend = "lite"
    cfg_json.storage.path = str(tmp_path / "json_default")
    cfg_json.llm.query_enhancement = False
    svc_json = MemplexService(config=cfg_json)
    try:
        assert svc_json.store.sqlite_authority_status()["mode"] == "json"
        assert "sqlite_authority" not in svc_json.health()
    finally:
        svc_json.stop()

    # 2. Under rw + tiny WAL watermark, writes record delta/full-sync telemetry and auto-checkpoint.
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_WAL_MAX_BYTES", "1")
    cfg_rw = MemplexConfig()
    cfg_rw.storage.backend = "lite"
    cfg_rw.storage.path = str(tmp_path / "rw_diag")
    cfg_rw.llm.query_enhancement = False
    svc_rw = MemplexService(config=cfg_rw)
    try:
        src = SourceDocument(type="diag", source_type=SourceType.WIKI)
        for i in range(4):
            svc_rw.store.add(
                Function(id=f"d-{i}", name=f"Diag {i}", name_normalized=f"diag_{i}"),
                src,
            )
        status = svc_rw.store.sqlite_authority_status(quick_check=True)
        assert status["mode"] == "rw"
        assert status["default_authority"] == "json"
        writer_diag = status["writer"]
        assert writer_diag is not None
        assert writer_diag["commits_total"] >= 4
        assert writer_diag["full_sync_commits_total"] >= 1
        assert writer_diag["delta_commits_total"] >= 3
        assert writer_diag["auto_checkpoints_total"] >= 1
        assert writer_diag["checkpoints_total"] >= 1
        assert writer_diag["max_commit_latency_ms"] >= 0.0
        insp = status["inspection"]
        assert insp["exists"] is True
        assert insp["authority_mode"] == "rw"
        assert insp["journal_mode"] == "wal"
        assert insp["memory_rows"] >= 4
        assert insp["quick_check"] == "ok"
        assert insp["error"] is None

        health = svc_rw.health()
        assert "sqlite_authority" in health
        assert health["sqlite_authority"]["mode"] == "rw"
        assert str(tmp_path) not in json.dumps(status)
        assert str(tmp_path) not in json.dumps(health)

        # 3. Direct read_authority_metrics tracks reads cleanly.
        reopened = LiteMemoryStore(tmp_path / "rw_diag" / "memory.json")
        assert len(reopened.list_functions()) == 4
        assert sv2.read_authority_metrics()["reads_total"] >= 1
    finally:
        svc_rw.stop()


def test_T12_rw_wal_checkpoint_truncates_without_storm_and_mode_matches_env(tmp_path, monkeypatch):
    """Auto-checkpoint truncates WAL cleanly (avoiding per-commit checkpoint storms)
    and sqlite_authority_status agrees with exact authority_write_enabled() semantics."""
    from memplex.models import Function, SourceDocument, SourceType
    from memplex.storage.lite.store import LiteMemoryStore

    # Uppercase 'RW' is NOT active under authority_write_enabled() -> telemetry must report 'json'.
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "RW")
    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_SHADOW", raising=False)
    store_uc = LiteMemoryStore(tmp_path / "uc_mode.json")
    assert store_uc.sqlite_authority_status()["mode"] == "json"

    # Under rw with a modest WAL watermark, 40 commits must NOT fire 40 checkpoints.
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw")
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_WAL_MAX_BYTES", "16384")
    store_rw = LiteMemoryStore(tmp_path / "wal_storm.json")
    src = SourceDocument(type="storm", source_type=SourceType.WIKI)
    for i in range(40):
        store_rw.add(
            Function(id=f"s-{i}", name=f"Storm {i}", name_normalized=f"storm_{i}"),
            src,
        )
    diag = store_rw.sqlite_authority_status(quick_check=True)
    writer_diag = diag["writer"]
    assert writer_diag is not None
    assert writer_diag["commits_total"] == 40
    assert 1 <= writer_diag["auto_checkpoints_total"] < 10
    assert diag["inspection"]["quick_check"] == "ok"
    assert diag["inspection"]["generation"] == 40
    assert diag["inspection"]["memory_rows"] == 40
