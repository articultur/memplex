"""Single-writer queue for the lite store (ADR-012 Phase B B4).

All store mutations execute on one dedicated writer thread; embedding,
extraction, and graph computation stay on the caller thread and only the
final row mutation enters the queue. This constructively ends the
worker-vs-main-thread durability deadlock class (v13.1: two threads
entering the same write path from different lock orders): with a single
writer there is no interleaving to order incorrectly.

Reads never enter the queue (WAL readers do not block the writer).
Reentrant submissions from the writer thread itself run inline, so a
mutation that triggers another mutation cannot deadlock the queue.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
import weakref
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


def single_writer_enabled() -> bool:
    """Kill-switch: MEMPLEX_LITE_SINGLE_WRITER=0 restores direct mutation."""
    return os.environ.get("MEMPLEX_LITE_SINGLE_WRITER", "1") not in {"0", "false", "False"}


class _Job:
    __slots__ = ("done", "error", "fn", "result")

    def __init__(self, fn: Callable[[], Any]) -> None:
        self.fn = fn
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None


class SingleWriterQueue:
    """One dedicated mutation thread; submit() blocks for the result."""

    def __init__(self) -> None:
        self._queue: queue.Queue[_Job | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self._closed = False
        # The thread owns only the mailbox. Keeping a bound self._run as
        # its target would pin the owner (and the last store) forever.
        self._stop_writer = weakref.finalize(self, self._queue.put, None)

    def _ensure_thread(self, job: _Job) -> None:
        with self._start_lock:
            if self._closed:
                raise RuntimeError("single-writer queue is closed")
            if self._thread is None or not self._thread.is_alive():
                thread = threading.Thread(
                    target=self._run, args=(self._queue,), name="lite-single-writer", daemon=True
                )
                thread.start()
                self._thread = thread
            # Enqueue under the same lock as the close sentinel. A caller
            # accepted just before close must never wait behind the sentinel.
            self._queue.put(job)

    @staticmethod
    def _run(mailbox: queue.Queue[_Job | None]) -> None:
        while True:
            job = mailbox.get()
            if job is None:  # shutdown sentinel
                mailbox.task_done()
                return
            try:
                job.result = job.fn()
            except BaseException as exc:  # noqa: BLE001 - propagated to submitter
                job.error = exc
            finally:
                job.done.set()
                # Mutation closures normally retain the entire store.
                del job
                mailbox.task_done()

    def submit(self, fn: Callable[[], Any]) -> Any:
        """Run *fn* on the writer thread and return its result.

        Raises whatever *fn* raised, on the calling thread. Submissions
        from the writer thread itself execute inline (reentrancy).
        """
        if threading.current_thread() is self._thread:
            return fn()
        job = _Job(fn)
        self._ensure_thread(job)
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.result

    def drain(self, timeout: float | None = None) -> bool:
        """Wait for queued jobs to finish; the queue stays usable.

        Returns True when the queue emptied, or False when *timeout*
        seconds elapsed first (pending jobs keep running; callers decide
        whether to retry or escalate). timeout=None waits indefinitely -
        the previous, and still default, behavior.
        """
        if timeout is None:
            self._queue.join()
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        # unfinished_tasks is the authoritative pending count (queued +
        # in-flight); all_tasks_done is notified on every task_done.
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._queue.all_tasks_done.wait(remaining)
        return True

    def close(self, drain: bool = True) -> None:
        """Stop the writer; queued jobs finish first when *drain*.

        Use only when the owning store will never mutate again (process
        teardown). Service stop() uses drain() instead so the CLI's
        service-reuse pattern keeps working.
        """
        with self._start_lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
            if thread is None:
                self._stop_writer.detach()
                return
            self._stop_writer()
        if thread is threading.current_thread():
            return
        if drain:
            self._queue.join()
        thread.join(timeout=30)

    @property
    def depth(self) -> int:
        return self._queue.qsize()
