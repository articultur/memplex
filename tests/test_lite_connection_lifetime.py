"""Connections owned by Lite are released on stop and on forgotten close."""

import gc
import sqlite3
import weakref

import pytest

from memplex.config import MemplexConfig
from memplex.service import MemplexService
from memplex.storage.feedback import SQLiteFeedbackStore
from memplex.storage.lite.sqlite_v2 import AuthoritativeWriter, ShadowSqliteWriter


def _closed(conn):
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")


@pytest.mark.parametrize("authority", [False, True])
def test_stop_closes_writer_after_drain_and_reuse_can_reconnect(tmp_path, monkeypatch, authority):
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", "rw" if authority else "")
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_SHADOW", "0" if authority else "1")
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "db")
    cfg.llm.query_enhancement = False
    service = MemplexService(config=cfg)
    service.start()
    try:
        service.write_text("The lighthouse was painted red on Friday.", source_type="text")
        store = service.store
        writer = store._authority_writer if authority else store._shadow_writer
        conn = writer._conn
        assert conn is not None
    finally:
        service.stop()
    _closed(conn)
    assert writer._conn is None
    count = len(store._paragraphs)
    assert count
    service.write_text("The hatch was repainted on Monday.", source_type="text")
    try:
        assert len(store._paragraphs) > count
        assert writer._conn is not None and writer._conn is not conn
        assert writer._conn.execute("PRAGMA quick_check").fetchone() == ("ok",)
    finally:
        writer.close()


@pytest.mark.parametrize("writer_type", [AuthoritativeWriter, ShadowSqliteWriter, SQLiteFeedbackStore])
def test_collection_closes_standalone_writer_even_in_a_cycle(tmp_path, writer_type):
    path = tmp_path / "writer.db"
    obj = writer_type(str(path)) if writer_type is SQLiteFeedbackStore else writer_type(path)
    if writer_type is SQLiteFeedbackStore:
        obj.get_pending()
    else:
        obj._connection()
    conn = obj._conn
    assert conn.execute("SELECT 1").fetchone() == (1,)
    owner = weakref.ref(obj)
    obj.cycle = obj
    del obj
    gc.collect()
    assert owner() is None
    _closed(conn)


def test_feedback_close_can_be_repeated_and_setup_failure_does_not_poison_retry(tmp_path):
    path = tmp_path / "feedback.db"
    path.write_bytes(b"bad database" * 100)
    owner = SQLiteFeedbackStore(str(path))
    with pytest.raises(sqlite3.DatabaseError):
        owner.get_pending()
    assert owner._conn is None
    path.unlink()
    assert owner.get_pending() == []
    conn = owner._conn
    owner.close()
    owner.close()
    _closed(conn)
    assert owner.get_pending() == []
    owner.close()


def test_shadow_initialization_failure_closes_unpublished_handle(tmp_path, monkeypatch):
    path = tmp_path / "shadow.db"
    path.write_bytes(b"bad database" * 100)
    writer = ShadowSqliteWriter(path)
    opened = []
    connect = sqlite3.connect

    def tracked(*args, **kwargs):
        handle = connect(*args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(sqlite3, "connect", tracked)
    with pytest.raises(sqlite3.DatabaseError):
        writer._connection()
    assert writer._conn is None
    assert len(opened) == 1
    _closed(opened[0])
