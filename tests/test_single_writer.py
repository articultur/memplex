"""ADR-012 Phase B B4: single-writer queue contract tests.

Covers: submission serialization (one mutation at a time), reentrant
inline execution, exception propagation to the caller, close draining,
and the store-level integration - concurrent writer threads plus a
querying reader thread running without deadlock while mutations land
durably.
"""

import os
import threading
import time

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")

from pathlib import Path

import pytest

from memplex.storage.lite.single_writer import (
    SingleWriterQueue,
    single_writer_enabled,
)


def test_submissions_serialize():
    q = SingleWriterQueue()
    try:
        active = 0
        peak = 0
        lock = threading.Lock()

        def job(i):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.01)
            with lock:
                active -= 1
            return i * 2

        results = [q.submit(lambda i=i: job(i)) for i in range(8)]
        assert results == [i * 2 for i in range(8)]
        assert peak == 1, "mutations must never overlap"
    finally:
        q.close()


def test_reentrancy_runs_inline():
    q = SingleWriterQueue()
    try:
        def outer():
            # From inside the writer thread, submit must run inline
            # (same thread ident) or this would deadlock.
            return q.submit(lambda: "inner")

        assert q.submit(outer) == "inner"
    finally:
        q.close()


def test_exception_propagates_to_caller():
    q = SingleWriterQueue()
    try:
        with pytest.raises(ValueError, match="boom"):
            q.submit(lambda: (_ for _ in ()).throw(ValueError("boom")))
        # Queue survives the failure and serves the next job.
        assert q.submit(lambda: "ok") == "ok"
    finally:
        q.close()


def test_close_drains_pending_jobs():
    q = SingleWriterQueue()
    executed = []

    def slow(i):
        time.sleep(0.02)
        executed.append(i)

    for i in range(5):
        # enqueue without waiting: run the puts from a helper thread
        pass
    # submit one directly first to start the writer
    q.submit(lambda: executed.append(-1))
    th = threading.Thread(
        target=lambda: [q.submit(lambda i=i: slow(i)) for i in range(5)]
    )
    th.start()
    th.join()
    q.close(drain=True)
    assert sorted(executed) == [-1, 0, 1, 2, 3, 4]


def test_flag_defaults_on():
    assert single_writer_enabled() is True


def test_store_mutations_through_queue_with_concurrent_reader(tmp_path):
    """Store-level: writer threads mutate through the single writer while
    a reader queries; no deadlock, all writes durable at reopen."""
    from memplex.config import MemplexConfig
    from memplex.service import MemplexService

    config = MemplexConfig()
    config.storage.backend = "lite"
    config.storage.path = str(tmp_path / "s.sqlite3")
    config.llm.query_enhancement = False
    svc = MemplexService(config=config)
    svc.start()

    stop = threading.Event()
    errors: list[BaseException] = []

    def writer_thread(n: int) -> None:
        try:
            for i in range(15):
                svc.write_text(
                    f"Writer {n} record {i}: the ledger notes entry {n}-{i}.",
                    source_type="text",
                )
        except BaseException as exc:  # noqa: BLE001 - collected by assertion
            errors.append(exc)

    def reader_thread() -> None:
        try:
            while not stop.is_set():
                svc.query("ledger notes entry", top_k=5, orchestrated=False, explain=False)
                time.sleep(0.01)
        except BaseException as exc:  # noqa: BLE001 - collected by assertion
            errors.append(exc)

    readers = [threading.Thread(target=reader_thread) for _ in range(2)]
    writers = [threading.Thread(target=writer_thread, args=(n,)) for n in range(3)]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join(timeout=120)
        assert not t.is_alive(), "writer thread deadlocked"
    stop.set()
    for t in readers:
        t.join(timeout=30)
        assert not t.is_alive(), "reader thread deadlocked"
    assert not errors, f"concurrent errors: {errors}"
    svc.stop()

    # Everything written must be durable.
    svc = MemplexService(config=config)
    svc.start()
    try:
        paragraphs = svc.store._paragraphs
        assert any("Writer 2 record 14" in r["raw_text"] for r in paragraphs.values())
    finally:
        svc.stop()


def test_drain_timeout_semantics():
    """drain(timeout) honours its deadline: False while the writer is
    occupied, True once the queue empties; None keeps the old
    indefinite wait. submit() blocks for its result, so the stuck job
    rides in from a helper thread."""
    q = SingleWriterQueue()
    release = threading.Event()
    try:
        started = threading.Event()

        def blocker():
            started.set()
            release.wait(5)
            return "done"

        holder = threading.Thread(target=lambda: q.submit(blocker))
        holder.start()
        try:
            assert started.wait(2), "blocker never started"
            assert q.drain(0.05) is False, "drain must report False while a job is in flight"
            release.set()
            holder.join(5)
            assert not holder.is_alive(), "holder thread stuck"
            assert q.drain(0.05) is True, "drain must report True once emptied"
            assert q.drain() is True
        finally:
            release.set()
            holder.join(5)
    finally:
        release.set()
        q.close(drain=True)


def test_unused_writer_releases_thread_and_last_job_closure():
    """An idle writer must not root the last mutation, its owner or itself."""
    import gc
    import weakref

    def start_writer():
        writer = SingleWriterQueue()
        thread = writer.submit(lambda owner=writer: (threading.current_thread(), owner.depth)[0])
        return weakref.ref(writer), thread

    ref, thread = start_writer()
    gc.collect()
    thread.join(timeout=2)
    assert ref() is None
    assert not thread.is_alive()


def test_close_before_first_job_drains_and_never_accepts_work():
    writer = SingleWriterQueue()
    writer.close()
    assert writer.drain(timeout=0)
    with pytest.raises(RuntimeError, match="closed"):
        writer.submit(lambda: None)


def test_simultaneous_first_writes_share_a_single_worker(monkeypatch):
    """Exercise the first-use race across two different decorated methods."""
    import contextlib
    from concurrent.futures import ThreadPoolExecutor

    from memplex.storage.lite import single_writer
    from memplex.storage.lite.store import _with_writer_lock

    started = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()
    queues = []

    def create_queue():
        writer = SingleWriterQueue()
        queues.append(writer)
        started.set()
        release.wait(3)
        return writer

    class Durability:
        writer_lock = staticmethod(contextlib.nullcontext)

    class Owner:
        _durability = Durability()

        @_with_writer_lock
        def first(self):
            return threading.current_thread()

        @_with_writer_lock
        def second(self):
            return threading.current_thread()

    monkeypatch.setenv("MEMPLEX_LITE_SINGLE_WRITER", "1")
    monkeypatch.setattr(single_writer, "SingleWriterQueue", create_queue)
    owner = Owner()

    def other():
        second_entered.set()
        return owner.second()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(owner.first)
            assert started.wait(2)
            second = pool.submit(other)
            assert second_entered.wait(2)
            release.set()
            assert first.result(timeout=5) is second.result(timeout=5)
            assert len(queues) == 1
    finally:
        release.set()
        for writer in queues:
            writer.close()
