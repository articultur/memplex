"""BackgroundWorker -- async task processor for long-running operations.

Runs tasks (index builds, wiki compilation, vector refresh, compaction)
on a daemon thread so the main session is never blocked.

Task state is persisted to a lightweight JSON file so that pending/running
tasks survive process crashes and can be recovered on restart.

Usage::

    worker = BackgroundWorker()
    worker.start()
    task_id = worker.submit(BackgroundTask.BUILD_INDEX, {"func_id": "abc"})
    ...
    status = worker.get_status(task_id)
    worker.stop()
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import os
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, RLock, Thread
from typing import Any, Optional, cast

from memplex.compaction import CompactionPipeline, CompactionScope
from memplex.models import BackgroundTask, CompactionResult, TaskInfo, TaskStatus, WorkerDrainResult
from memplex.task_repository import TaskRepository, WorkerQueueFull

logger = logging.getLogger(__name__)


class TaskStoreIntegrityError(RuntimeError):
    """Raised when durable worker state cannot be decoded or committed."""


def _generate_uuid() -> str:
    return uuid.uuid4().hex


def _normalise_json_value(value: Any) -> Any:
    """Return a detached exact-JSON value without coercing mapping keys."""
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non-finite JSON number")
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _normalise_json_value(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return _normalise_json_value(asdict(value))
    if type(value) in {list, tuple}:
        return [_normalise_json_value(item) for item in value]
    if type(value) is dict:
        result: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("JSON object keys must be exact strings")
            result[key] = _normalise_json_value(item)
        return result
    raise TypeError(f"Object of type {type(value)} is not JSON serializable")


# ── TaskStore: lightweight JSON persistence ────────────────────────────


class TaskStore(TaskRepository):
    """Persist task state to a single JSON file.

    File format::

        {
            "tasks": {
                "<task_id>": { ... TaskInfo dict ... },
                ...
            }
        }
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock_path = path.with_name(f"{path.name}.lock")
        self._tasks: dict[str, dict[str, Any]] = {}
        self._lock = RLock()
        self._poisoned = False
        # mkdir-once cache for _disk_lock: the poll cadence paid a mkdir
        # syscall per poll; invalidated on any lock failure so an
        # externally deleted directory heals on the next call.
        self._lock_dir_ready = False
        self._load()

    def _assert_healthy(self) -> None:
        if self._poisoned:
            raise TaskStoreIntegrityError("worker task store requires reopen")

    # ── Persistence ─────────────────────────────────────────────────

    @contextmanager
    def _disk_lock(self) -> Iterator[None]:
        if not self._lock_dir_ready:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._lock_dir_ready = True
        try:
            self._lock_path.touch(exist_ok=True)
            # The handle is context-managed at the `with lock_file:` below;
            # the linter cannot track the assignment-through-retry flow.
            lock_file = open(self._lock_path, "r+b")  # noqa: SIM115
        except OSError:
            # The cached directory vanished (external deletion): rebuild
            # once and retry before surfacing the failure.
            self._lock_dir_ready = False
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._lock_dir_ready = True
            self._lock_path.touch(exist_ok=True)
            lock_file = open(self._lock_path, "r+b")  # noqa: SIM115
        with lock_file:
            try:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            except ImportError as exc:  # pragma: no cover - production is POSIX
                raise TaskStoreIntegrityError("worker file locking is unavailable") from exc
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _read_tasks_file(self) -> dict[str, dict[str, Any]]:
        if not self._path.exists():
            return {}
        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if type(data) is not dict or set(data) != {"tasks"}:
                raise ValueError("invalid worker task store root")
            tasks = data["tasks"]
            if type(tasks) is not dict or any(
                type(task_id) is not str or not task_id or type(item) is not dict
                for task_id, item in tasks.items()
            ):
                raise ValueError("invalid worker task store tasks")
            for task_id, item in tasks.items():
                info = self._dict_to_info(item)
                if info.task_id != task_id:
                    raise ValueError("worker task identity mismatch")
            return tasks
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
            raise TaskStoreIntegrityError("worker task store is invalid") from exc

    def _load(self) -> None:
        """Load exact durable state, preserving corrupt bytes in place."""
        with self._disk_lock():
            self._tasks = self._read_tasks_file()

    def _save_candidate(
        self, candidate: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        """Durably replace the complete task state or raise without publication."""
        self._assert_healthy()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        try:
            root = _normalise_json_value({"tasks": candidate})
            normalised = root["tasks"]
            for task_id, item in normalised.items():
                info = self._dict_to_info(item)
                if info.task_id != task_id:
                    raise ValueError("worker task identity mismatch")
            serialized = json.dumps(
                root,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except TypeError as exc:
            raise TaskStoreIntegrityError("worker task state is not serializable") from exc
        except ValueError as exc:
            raise TaskStoreIntegrityError("worker task state is invalid") from exc
        tmp_fd: int | None = None
        tmp_path: str | None = None
        replaced = False
        try:
            tmp_fd, tmp_path = tempfile.mkstemp(
                dir=str(self._path.parent),
                prefix=f".{self._path.name}.",
                suffix=".tmp",
            )
            fh = os.fdopen(tmp_fd, "w", encoding="utf-8")
            tmp_fd = None
            with fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self._path)
            replaced = True
            dir_fd = os.open(self._path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except BaseException as exc:
            if tmp_fd is not None:
                try:
                    os.close(tmp_fd)
                except OSError:
                    pass
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            if replaced:
                self._poisoned = True
            if isinstance(exc, OSError):
                raise TaskStoreIntegrityError("worker task state commit failed") from exc
            raise
        return normalised

    # ── CRUD ────────────────────────────────────────────────────────

    def save(self, info: TaskInfo) -> None:
        """Save or update a TaskInfo."""
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            candidate = copy.deepcopy(self._tasks)
            candidate[info.task_id] = self._info_to_dict(info)
            self._tasks = self._save_candidate(candidate)

    def admit_pending(self, info: TaskInfo, *, capacity: int) -> TaskInfo:
        """Atomically reserve durable capacity and persist one new pending task."""
        if type(capacity) is not int:
            raise TypeError("capacity must be an exact int")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            if info.task_id in self._tasks:
                raise TaskStoreIntegrityError("worker task identity already exists")
            active = sum(
                item.get("status")
                in {TaskStatus.PENDING.value, TaskStatus.RUNNING.value}
                for item in self._tasks.values()
            )
            if active >= capacity:
                raise WorkerQueueFull("worker_queue_full")
            candidate = copy.deepcopy(self._tasks)
            candidate[info.task_id] = self._info_to_dict(info)
            self._tasks = self._save_candidate(candidate)
            return copy.deepcopy(self._dict_to_info(self._tasks[info.task_id]))

    def replay_failed_atomic(
        self,
        task_id: str,
        *,
        capacity: int,
        now: datetime | None = None,
    ) -> TaskInfo | None:
        """Atomically reserve capacity while resetting one durable dead letter."""
        if type(capacity) is not int:
            raise TypeError("capacity must be an exact int")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        effective_now = now or datetime.now(UTC)
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            data = self._tasks.get(task_id)
            if data is None or data.get("status") != TaskStatus.FAILED.value:
                return None
            active = sum(
                item.get("status")
                in {TaskStatus.PENDING.value, TaskStatus.RUNNING.value}
                for item in self._tasks.values()
            )
            if active >= capacity:
                raise WorkerQueueFull("worker_queue_full")
            info = self._dict_to_info(copy.deepcopy(data))
            info.status = TaskStatus.PENDING
            info.retry_count = 0
            info.completed_at = None
            info.error = None
            info.last_error_code = None
            info.lease_until = None
            info.lease_id = None
            info.next_attempt_at = effective_now
            candidate = copy.deepcopy(self._tasks)
            candidate[task_id] = self._info_to_dict(info)
            self._tasks = self._save_candidate(candidate)
            return copy.deepcopy(info)

    def cancel_pending(self, task_id: str) -> bool:
        """Atomically cancel only a task that has not been leased."""
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            data = self._tasks.get(task_id)
            if data is None or data.get("status") != TaskStatus.PENDING.value:
                return False
            info = self._dict_to_info(copy.deepcopy(data))
            info.status = TaskStatus.CANCELLED
            info.next_attempt_at = None
            candidate = copy.deepcopy(self._tasks)
            candidate[task_id] = self._info_to_dict(info)
            self._tasks = self._save_candidate(candidate)
            return True

    def get(self, task_id: str) -> TaskInfo | None:
        """Retrieve a TaskInfo by ID, or ``None``."""
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            data = self._tasks.get(task_id)
            if data is None:
                return None
            return self._dict_to_info(copy.deepcopy(data))

    def list_by_status(self, *statuses: TaskStatus) -> list[TaskInfo]:
        """Return all tasks matching any of the given statuses."""
        status_values = {s.value for s in statuses}
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            result: list[TaskInfo] = []
            for data in self._tasks.values():
                if data.get("status") in status_values:
                    result.append(self._dict_to_info(copy.deepcopy(data)))
            return result

    def count_by_status(self, *statuses: TaskStatus) -> int:
        return len(self.list_by_status(*statuses))

    @staticmethod
    def _parse_ts(raw: object, *, field: str) -> datetime | None:
        """Parse an ISO timestamp, wrapping corruption as a store integrity error."""
        if raw is None:
            return None
        try:
            return datetime.fromisoformat(str(raw))
        except (TypeError, ValueError) as exc:
            raise TaskStoreIntegrityError(
                f"task store is invalid: unparseable {field} timestamp"
            ) from exc

    def due_task_ids(
        self, now: datetime | None = None, *, limit: int
    ) -> list[str]:
        effective_now = now or datetime.now(UTC)
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            due: list[tuple[datetime, str]] = []
            for task_id, data in self._tasks.items():
                status = TaskStatus(data["status"])
                if status is TaskStatus.RUNNING:
                    # A RUNNING task with no lease_until is a legacy artifact
                    # (the claim path always writes one); it is treated as due
                    # so the next claim heals it with a fresh lease.  This
                    # recovery is pinned by test_worker_recovers_legacy_running_task_without_lease.
                    lease_until = self._parse_ts(data.get("lease_until"), field="lease_until")
                    if lease_until is not None and lease_until > effective_now:
                        continue
                elif status is not TaskStatus.PENDING:
                    continue
                due_at = self._parse_ts(data.get("next_attempt_at"), field="next_attempt_at") or effective_now
                if due_at <= effective_now:
                    due.append((due_at, task_id))
            due.sort(key=lambda item: (item[0], item[1]))
            return [task_id for _due_at, task_id in due[:limit]]

    def claim(
        self,
        task_id: str,
        now: datetime | None = None,
        *,
        lease_seconds: int,
    ) -> TaskInfo | None:
        if type(lease_seconds) is not int or lease_seconds <= 0:
            raise ValueError("lease_seconds must be a positive exact int")
        effective_now = now or datetime.now(UTC)
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            data = self._tasks.get(task_id)
            if data is None:
                return None
            status = TaskStatus(data["status"])
            if status is TaskStatus.RUNNING:
                lease_until = self._parse_ts(data.get("lease_until"), field="lease_until")
                if lease_until is not None and lease_until > effective_now:
                    return None
            elif status is not TaskStatus.PENDING:
                return None
            due_at = self._parse_ts(data.get("next_attempt_at"), field="next_attempt_at")
            if due_at is not None and due_at > effective_now:
                return None
            info = self._dict_to_info(copy.deepcopy(data))
            info.status = TaskStatus.RUNNING
            info.lease_id = _generate_uuid()
            info.lease_until = effective_now + timedelta(seconds=lease_seconds)
            info.next_attempt_at = None
            candidate = copy.deepcopy(self._tasks)
            candidate[task_id] = self._info_to_dict(info)
            self._tasks = self._save_candidate(candidate)
            return info

    def claim_due(
        self,
        *,
        limit: int,
        lease_seconds: int,
        now: datetime | None = None,
    ) -> list[TaskInfo]:
        if type(limit) is not int or limit <= 0:
            raise ValueError("limit must be a positive exact int")
        effective_now = now or datetime.now(UTC)
        claimed: list[TaskInfo] = []
        for task_id in self.due_task_ids(effective_now, limit=limit):
            info = self.claim(
                task_id,
                effective_now,
                lease_seconds=lease_seconds,
            )
            if info is not None:
                claimed.append(info)
        return claimed

    @staticmethod
    def _lease_matches(data: dict[str, Any], lease_id: str, now: datetime) -> bool:
        if (
            data.get("status") != TaskStatus.RUNNING.value
            or data.get("lease_id") != lease_id
        ):
            return False
        lease_raw = data.get("lease_until")
        try:
            return bool(
                lease_raw and datetime.fromisoformat(str(lease_raw)) > now
            )
        except (TypeError, ValueError):
            # An unparseable lease timestamp can never authenticate a completion.
            return False

    def complete(
        self,
        task_id: str,
        lease_id: str,
        result: Any,
        *,
        now: datetime | None = None,
    ) -> TaskInfo | None:
        if type(lease_id) is not str or not lease_id:
            raise ValueError("lease_id must be a non-empty exact str")
        effective_now = now or datetime.now(UTC)
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            data = self._tasks.get(task_id)
            if data is None or not self._lease_matches(data, lease_id, effective_now):
                return None
            info = self._dict_to_info(copy.deepcopy(data))
            info.status = TaskStatus.COMPLETED
            info.completed_at = effective_now
            info.result = result
            info.error = None
            info.last_error_code = None
            info.next_attempt_at = None
            info.lease_until = None
            info.lease_id = None
            candidate = copy.deepcopy(self._tasks)
            candidate[task_id] = self._info_to_dict(info)
            self._tasks = self._save_candidate(candidate)
            return copy.deepcopy(self._dict_to_info(self._tasks[task_id]))

    def fail(
        self,
        task_id: str,
        lease_id: str,
        *,
        error_code: str,
        retry_delay_seconds: int,
        now: datetime | None = None,
    ) -> TaskInfo | None:
        if type(lease_id) is not str or not lease_id:
            raise ValueError("lease_id must be a non-empty exact str")
        if type(error_code) is not str or not error_code:
            raise ValueError("error_code must be a non-empty exact str")
        if type(retry_delay_seconds) is not int or retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds must be a non-negative exact int")
        effective_now = now or datetime.now(UTC)
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            data = self._tasks.get(task_id)
            if data is None or not self._lease_matches(data, lease_id, effective_now):
                return None
            info = self._dict_to_info(copy.deepcopy(data))
            info.retry_count += 1
            info.result = None
            info.error = error_code
            info.last_error_code = error_code
            info.lease_until = None
            info.lease_id = None
            if info.retry_count <= info.max_retries:
                info.status = TaskStatus.PENDING
                info.next_attempt_at = effective_now + timedelta(
                    seconds=retry_delay_seconds
                )
            else:
                info.status = TaskStatus.FAILED
                info.next_attempt_at = None
            candidate = copy.deepcopy(self._tasks)
            candidate[task_id] = self._info_to_dict(info)
            self._tasks = self._save_candidate(candidate)
            return copy.deepcopy(self._dict_to_info(self._tasks[task_id]))

    def status_counts(self) -> dict[TaskStatus, int]:
        with self._lock, self._disk_lock():
            self._assert_healthy()
            self._tasks = self._read_tasks_file()
            counts = {status: 0 for status in TaskStatus}
            for data in self._tasks.values():
                counts[TaskStatus(data["status"])] += 1
            return counts

    # ── Serialisation helpers ───────────────────────────────────────

    @staticmethod
    def _info_to_dict(info: TaskInfo) -> dict[str, Any]:
        return {
            "task_id": info.task_id,
            "task_type": info.task_type.value,
            "status": info.status.value,
            "created_at": info.created_at.isoformat() if info.created_at else None,
            "completed_at": info.completed_at.isoformat() if info.completed_at else None,
            "payload": info.payload,
            "result": info.result,
            "error": info.error,
            "retry_count": info.retry_count,
            "max_retries": info.max_retries,
            "next_attempt_at": (
                info.next_attempt_at.isoformat() if info.next_attempt_at else None
            ),
            "lease_until": info.lease_until.isoformat() if info.lease_until else None,
            "lease_id": info.lease_id,
            "last_error_code": info.last_error_code,
        }

    @staticmethod
    def _dict_to_info(data: dict[str, Any]) -> TaskInfo:
        required = {
            "task_id",
            "task_type",
            "status",
            "created_at",
            "completed_at",
            "payload",
            "result",
            "error",
            "retry_count",
            "max_retries",
        }
        optional = {"next_attempt_at", "lease_until", "lease_id", "last_error_code"}
        if type(data) is not dict or not required <= set(data) <= required | optional:
            raise ValueError("invalid worker task record schema")
        if type(data["task_id"]) is not str or not data["task_id"]:
            raise ValueError("invalid worker task id")
        if data["payload"] is not None and type(data["payload"]) is not dict:
            raise ValueError("invalid worker task payload")
        for name in ("retry_count", "max_retries"):
            if type(data[name]) is not int or data[name] < 0:
                raise ValueError("invalid worker task retry state")
        for name in ("error", "lease_id", "last_error_code"):
            if data.get(name) is not None and type(data[name]) is not str:
                raise ValueError("invalid worker task error state")
        return TaskInfo(
            task_id=data["task_id"],
            task_type=BackgroundTask(data["task_type"]),
            status=TaskStatus(data["status"]),
            created_at=datetime.fromisoformat(data["created_at"])
            if data.get("created_at")
            else datetime.now(UTC),
            completed_at=datetime.fromisoformat(data["completed_at"])
            if data.get("completed_at")
            else None,
            payload=data.get("payload"),
            result=data.get("result"),
            error=data.get("error"),
            retry_count=data.get("retry_count", 0),
            max_retries=data.get("max_retries", 3),
            next_attempt_at=(
                datetime.fromisoformat(data["next_attempt_at"])
                if data.get("next_attempt_at")
                else None
            ),
            lease_until=(
                datetime.fromisoformat(data["lease_until"])
                if data.get("lease_until")
                else None
            ),
            lease_id=data.get("lease_id"),
            last_error_code=data.get("last_error_code"),
        )


# ── BackgroundWorker ──────────────────────────────────────────────────


class BackgroundWorker:
    """Background task processor.

    Parameters
    ----------
    storage_path:
        Path to the JSON file used for task persistence.
        Defaults to ``~/.memplex/tasks.json``.
    """

    def __init__(
        self,
        storage_path: Path | None = None,
        compaction_pipeline: CompactionPipeline | None = None,
        store: Any | None = None,
        engine: Any | None = None,
        embedding_service: Any | None = None,
        config: Any | None = None,
        *,
        queue_capacity: int | None = None,
        claim_size: int | None = None,
        max_attempts: int | None = None,
        lease_seconds: int | None = None,
        clock: Callable[[], datetime] | None = None,
        task_repository: TaskRepository | None = None,
    ) -> None:
        worker_config = getattr(config, "worker", None)
        queue_capacity = cast(
            int,
            queue_capacity
            if queue_capacity is not None
            else getattr(worker_config, "queue_capacity", 1000),
        )
        claim_size = cast(
            int,
            claim_size if claim_size is not None else getattr(worker_config, "claim_size", 32),
        )
        max_attempts = cast(
            int,
            max_attempts
            if max_attempts is not None
            else getattr(worker_config, "max_attempts", 3),
        )
        lease_seconds = cast(
            int,
            lease_seconds
            if lease_seconds is not None
            else getattr(worker_config, "lease_seconds", 60),
        )
        for name, value in (
            ("queue_capacity", queue_capacity),
            ("claim_size", claim_size),
            ("max_attempts", max_attempts),
            ("lease_seconds", lease_seconds),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be an exact int")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if task_repository is not None and not isinstance(
            task_repository, TaskRepository
        ):
            raise TypeError("task_repository must implement TaskRepository")
        if task_repository is None:
            storage_path = storage_path or Path("~/.memplex/tasks.json").expanduser()
            self._task_store: TaskRepository = TaskStore(storage_path)
        else:
            self._task_store = task_repository
        self._queue_capacity = queue_capacity
        self._claim_size = min(claim_size, queue_capacity)
        self._max_attempts = max_attempts
        self._lease_seconds = lease_seconds
        self._clock = clock or (lambda: datetime.now(UTC))
        self._queue: Queue[str] = Queue(maxsize=queue_capacity)
        self._queued_ids: set[str] = set()
        self._state_lock = RLock()
        self._wake = Event()
        self._accepting = True
        self._running: bool = False
        self._generation: int = 0
        self._worker_thread: Thread | None = None
        self._active_task_id: str | None = None
        self._completed_since_start = 0
        self._callbacks: dict[str, Callable] = {}
        self._compaction_pipeline = compaction_pipeline
        self._store = store
        self._engine = engine
        self._embedding_service = embedding_service
        self._config = config
        self._last_compaction: datetime | None = None
        self._recover_pending_tasks()

    @property
    def queue_depth(self) -> int:
        """Return the number of tasks currently in the queue."""
        return self._queue.qsize()

    @property
    def task_repository(self) -> TaskRepository:
        """Return the durable repository used by this worker instance."""
        return self._task_store

    @property
    def last_compaction(self) -> datetime | None:
        """Return the timestamp of the last compaction run, or None."""
        return self._last_compaction

    def dead_letters_pending(self) -> int:
        """Return the count of failed tasks that may need manual intervention."""
        return len(self._task_store.list_by_status(TaskStatus.FAILED))

    def persisted_pending_count(self) -> int:
        """Return durable pending plus leased work, independent of queue hints."""
        return self._task_store.count_by_status(TaskStatus.PENDING, TaskStatus.RUNNING)

    # ── Lifecycle ───────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background worker daemon thread."""
        with self._state_lock:
            if self._running:
                return
            self._accepting = True
            self._running = True
            self._generation += 1
            generation = self._generation
            self._wake.clear()
            self._worker_thread = Thread(
                target=self._run_loop, args=(generation,), daemon=True
            )
            self._worker_thread.start()
        logger.info("BackgroundWorker started")

    def stop(self, timeout: float = 30.0) -> WorkerDrainResult:
        """Stop admission and return an exact durable drain snapshot."""
        if (
            type(timeout) not in {int, float}
            or not math.isfinite(float(timeout))
            or timeout < 0
        ):
            raise ValueError("timeout must be a non-negative finite number")
        deadline = time.monotonic() + float(timeout)
        with self._state_lock:
            self._accepting = False
            self._running = False
            self._generation += 1
            self._wake.set()
            thread = self._worker_thread
        if thread is not None:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        deadline_exceeded = bool(thread is not None and thread.is_alive())
        while True:
            try:
                task_id = self._queue.get_nowait()
            except Empty:
                break
            else:
                with self._state_lock:
                    self._queued_ids.discard(task_id)
                self._queue.task_done()
        counts = self._task_store.status_counts()
        leased = counts[TaskStatus.RUNNING]
        result = WorkerDrainResult(
            drained=leased == 0,
            completed=self._completed_since_start,
            pending=counts[TaskStatus.PENDING],
            leased=leased,
            dead_letters=counts[TaskStatus.FAILED],
            deadline_exceeded=deadline_exceeded,
        )
        logger.info("BackgroundWorker stopped")
        return result

    # ── Public API ──────────────────────────────────────────────────

    def submit(
        self,
        task: BackgroundTask,
        payload: dict,
        callback: Callable | None = None,
    ) -> str:
        """Submit a background task, returning the ``task_id``.

        Parameters
        ----------
        task:
            Type of background task.
        payload:
            Arbitrary data forwarded to the task handler.
        callback:
            Optional function called with the handler's result on success.
        """
        if type(task) is not BackgroundTask:
            raise TypeError("task must be an exact BackgroundTask")
        if type(payload) is not dict:
            raise TypeError("payload must be an exact dict")
        if callback is not None and not callable(callback):
            raise TypeError("callback must be callable")
        with self._state_lock:
            if not self._accepting:
                raise RuntimeError("worker_not_accepting")
            task_id = _generate_uuid()
            now = self._clock()
            info = TaskInfo(
                task_id=task_id,
                task_type=task,
                status=TaskStatus.PENDING,
                created_at=now,
                payload=copy.deepcopy(payload),
                max_retries=max(0, self._max_attempts - 1),
                next_attempt_at=now,
            )
            self._task_store.admit_pending(info, capacity=self._queue_capacity)
            try:
                self._queue.put_nowait(task_id)
            except Full:
                # Durable admission is authoritative.  The in-process queue is
                # only a wake-up hint and may legitimately be full while a
                # peer has already claimed this task.  Reporting rejection (or
                # deleting here) would create an accepted-but-reported-failed
                # race across service instances.
                pass
            else:
                self._queued_ids.add(task_id)
            if callback is not None:
                self._callbacks[task_id] = callback
            self._wake.set()
        logger.debug("Submitted task %s (%s)", task_id, task.value)
        return task_id

    def get_status(self, task_id: str) -> TaskStatus:
        """Return the current status of a task."""
        info = self._task_store.get(task_id)
        if info is None:
            raise KeyError(f"Task {task_id!r} not found")
        return info.status

    def cancel(self, task_id: str) -> bool:
        """Cancel a pending task.

        Returns ``True`` if the task was successfully cancelled,
        ``False`` if it was already running/completed.
        """
        return self._task_store.cancel_pending(task_id)

    def replay_failed(self, task_id: str) -> bool:
        """Reset one durable dead letter to immediately due pending state."""
        with self._state_lock:
            if not self._accepting:
                raise RuntimeError("worker_not_accepting")
            info = self._task_store.replay_failed_atomic(
                task_id,
                capacity=self._queue_capacity,
                now=self._clock(),
            )
            if info is None:
                return False
            try:
                self._queue.put_nowait(task_id)
            except Full:
                # As above, replay is already durable and discoverable through
                # ``due_task_ids``; a missing local hint must not turn success
                # into a false rejection.
                pass
            else:
                self._queued_ids.add(task_id)
            self._wake.set()
            return True

    # ── Worker loop ─────────────────────────────────────────────────

    def _run_loop(self, generation: int | None = None) -> None:
        """Main loop: dequeue tasks and execute them."""
        idle_wait = 0.1
        while True:
            with self._state_lock:
                if not self._running or (
                    generation is not None and generation != self._generation
                ):
                    return
            try:
                if self._run_once(
                    require_running=True, expected_generation=generation
                ):
                    idle_wait = 0.1
                else:
                    # Idle backoff: one empty poll costs several filesystem
                    # syscalls (mkdir/touch/flock/read) that measurably
                    # contend with heavy writers on large corpora. The
                    # historical fixed 100ms cadence burned ~10 polls/s for
                    # nothing; submit() sets _wake so admitted tasks are
                    # still picked up immediately -- only disk-side retry
                    # wake-ups can wait up to the 2s cap.
                    self._wake.wait(timeout=idle_wait)
                    self._wake.clear()
                    idle_wait = min(idle_wait * 2, 2.0)
            except BaseException:  # noqa: BLE001 - shutdown/cleanup semantics; primary error stays authoritative
                logger.error("worker_loop_failed")

    def _fill_due_queue(self) -> None:
        now = self._clock()
        with self._state_lock:
            free = self._queue_capacity - self._queue.qsize()
            if free <= 0:
                return
            due_ids = self._task_store.due_task_ids(now, limit=self._queue_capacity)
            admitted = 0
            for task_id in due_ids:
                if task_id in self._queued_ids or task_id == self._active_task_id:
                    continue
                try:
                    self._queue.put_nowait(task_id)
                except Full:
                    return
                self._queued_ids.add(task_id)
                admitted += 1
                if admitted >= min(self._claim_size, free):
                    return

    def run_once(self) -> bool:
        """Claim and execute at most one durable due task."""
        return self._run_once(require_running=False)

    def _run_once(
        self,
        *,
        require_running: bool,
        expected_generation: int | None = None,
    ) -> bool:
        """Execute one task, optionally refusing claims after stop or generation change."""
        with self._state_lock:
            if require_running and (
                not self._running
                or (
                    expected_generation is not None
                    and expected_generation != self._generation
                )
            ):
                return False
        self._fill_due_queue()
        with self._state_lock:
            if require_running and (
                not self._running
                or (
                    expected_generation is not None
                    and expected_generation != self._generation
                )
            ):
                return False
            try:
                task_id = self._queue.get_nowait()
            except Empty:
                return False
            self._queued_ids.discard(task_id)
            self._active_task_id = task_id
        try:
            claimed = self._task_store.claim_due(
                limit=1,
                lease_seconds=self._lease_seconds,
                now=self._clock(),
            )
            if not claimed:
                return False
            info = claimed[0]
            if info.task_id != task_id:
                # Another worker raced us to the dequeued hint; the store
                # is the claim authority.  Align the re-entrancy hint with
                # the task actually executing so _fill_due_queue sees truth.
                logger.debug(
                    "claim raced: dequeued %s but executing %s", task_id, info.task_id
                )
                with self._state_lock:
                    self._active_task_id = info.task_id
            self._execute_claimed(info)
            return True
        finally:
            with self._state_lock:
                self._active_task_id = None
            self._queue.task_done()

    def _execute_task(self, task: dict) -> None:
        """Execute a single task with retry support.

        Steps:
        1. Update status to RUNNING.
        2. Dispatch to the correct handler.
        3. On success: COMPLETED + optional callback.
        4. On failure: persist a due time for retry, or mark FAILED.
        """
        task_id = task["id"]
        info = self._task_store.claim(
            task_id,
            self._clock(),
            lease_seconds=self._lease_seconds,
        )
        if info is not None:
            self._execute_claimed(info)

    def _execute_claimed(self, info: TaskInfo) -> None:
        task_id = info.task_id
        task_type = info.task_type
        payload = info.payload or {}
        lease_id = info.lease_id
        if type(lease_id) is not str or not lease_id:
            raise RuntimeError("claimed task is missing lease_id")

        try:
            completed_result = self._dispatch(task_type, payload)

        except BaseException:  # noqa: BLE001 - shutdown/cleanup semantics; primary error stays authoritative
            delay = min(2 ** (info.retry_count + 1), 30)
            failed = self._task_store.fail(
                task_id,
                lease_id,
                error_code="task_failed",
                retry_delay_seconds=delay,
                now=self._clock(),
            )
            if failed is None:
                logger.warning("worker_task_lease_lost")
            elif failed.status is TaskStatus.PENDING:
                logger.info("worker_task_retry_scheduled")
            else:
                self._callbacks.pop(task_id, None)
                logger.error("worker_task_dead_lettered")
            self._wake.set()
            return

        completed = self._task_store.complete(
            task_id,
            lease_id,
            completed_result,
            now=self._clock(),
        )
        self._wake.set()
        if completed is None:
            logger.warning("worker_task_lease_lost")
            return
        self._completed_since_start += 1
        callback = self._callbacks.pop(task_id, None)
        if callback is not None:
            try:
                callback(completed_result)
            except Exception:  # noqa: BLE001 - logged degradation path
                logger.warning("worker_callback_failed")

    # ── Dispatch & task handlers ────────────────────────────────────

    def _dispatch(self, task_type: BackgroundTask, payload: dict) -> Any:
        """Route a task to its handler."""
        handlers = {
            BackgroundTask.EXTRACT_DOCUMENT: self._handle_extract,
            BackgroundTask.BUILD_INDEX: self._handle_build_index,
            BackgroundTask.COMPILE_WIKI: self._handle_compile_wiki,
            BackgroundTask.REFRESH_VECTOR: self._handle_refresh_vector,
            BackgroundTask.COMPACTION: self._handle_compaction,
        }
        handler = handlers.get(task_type)
        if handler is None:
            raise ValueError(f"Unknown task type: {task_type}")
        return handler(payload)

    def _resolve_store(self) -> Any:
        """Return the injected store, lazily creating the default Lite store."""
        if self._store is None:
            from memplex.storage.lite.store import LiteMemoryStore

            self._store = LiteMemoryStore()
        return self._store

    def _resolve_config(self) -> Any:
        """Return the injected config, lazily loading the default one."""
        if self._config is None:
            from memplex.config import load_config

            self._config = load_config()
        return self._config

    def _handle_extract(self, payload: dict) -> dict:
        """Handle EXTRACT_DOCUMENT tasks: run CoreEngine extraction.

        The payload describes the source document (``type``, ``content``,
        ``source_path`` or ``url``).  Persistence of the extracted
        Functions is the application layer's job; this handler reports
        extraction counts.
        """
        from memplex.core.engine import CoreEngine
        from memplex.models import SourceDocument

        source = SourceDocument(
            type=payload.get("type", "text"),
            content=payload.get("content"),
            source_path=payload.get("source_path"),
            url=payload.get("url"),
            content_hash=payload.get("content_hash"),
        )
        engine = self._engine
        if engine is None:
            try:
                engine = CoreEngine(store=self._resolve_store())
            except Exception:  # noqa: BLE001 - broad catch with explicit fallback handling
                engine = CoreEngine(store=None)
            self._engine = engine
        extracted = engine.extract(source)
        func_count = len(getattr(extracted, "functions", []) or [])
        edge_count = len(getattr(getattr(extracted, "graph", None), "edges", []) or [])
        logger.info(
            "Extract document %s: %d functions, %d edges",
            payload.get("source_id", "<unknown>"),
            func_count,
            edge_count,
        )
        return {"status": "completed", "extracted": func_count, "edges": edge_count}

    def _handle_build_index(self, payload: dict) -> dict:
        """Handle BUILD_INDEX tasks: force-rebuild the FTS sidecar index.

        The Lite backend keeps a SQLite FTS5 sidecar next to the JSON
        store; :meth:`SQLiteFTSIndex.rebuild` resets its per-function
        signature cache and re-indexes every function.  Backends without
        a rebuildable sidecar are skipped gracefully.
        """
        store = self._resolve_store()
        fts = getattr(store, "_fts_index", None)
        rebuild = getattr(fts, "rebuild", None)
        if not callable(rebuild):
            logger.info("Build index: store has no rebuildable FTS sidecar; skipping")
            return {"status": "skipped", "reason": "no_fts_sidecar", "indexed": 0}
        rebuild()
        indexed = len(getattr(store, "_functions", {}) or {})
        logger.info("Build index: rebuilt FTS sidecar for %d functions", indexed)
        return {"status": "completed", "indexed": indexed}

    def _handle_compile_wiki(self, payload: dict) -> dict:
        """Handle COMPILE_WIKI tasks: compile the store into wiki pages.

        Runs :class:`memplex.wiki.compiler.WikiCompiler.compile_all` against
        the worker's store and writes every page to disk.  The wiki output
        directory comes from ``wiki.dir`` in the config (overridable per
        task via the payload's ``wiki_dir``).  When ``wiki.enabled`` is
        false the task is skipped gracefully.
        """
        from memplex.wiki.compiler import WikiCompiler

        config = self._resolve_config()
        wiki_config = getattr(config, "wiki", None)
        if wiki_config is not None and not wiki_config.enabled:
            logger.info("Compile wiki: wiki layer disabled in config; skipping")
            return {"status": "skipped", "reason": "wiki_disabled", "pages": 0}

        wiki_dir_raw = payload.get("wiki_dir") or (
            wiki_config.dir if wiki_config is not None else "~/.memplex/wiki"
        )
        wiki_dir = Path(wiki_dir_raw).expanduser()

        compiler = WikiCompiler(
            store=self._resolve_store(),
            wiki_dir=wiki_dir,
            graph_config=getattr(config, "graph", None),
        )
        pages = compiler.compile_all()
        for page in pages:
            if page.page_id == "index":
                compiler.write_index(page)
            else:
                compiler.write_page(page)

        logger.info("Compile wiki: wrote %d pages to %s", len(pages), wiki_dir)
        return {"status": "completed", "pages": len(pages), "wiki_dir": str(wiki_dir)}

    def _handle_refresh_vector(self, payload: dict) -> dict:
        """Handle REFRESH_VECTOR tasks via EmbeddingService.refresh* or PG NULL-vector backfill.

        With ``backfill_missing=True`` in the payload, invokes the store's
        ``backfill_missing_embeddings`` directly (re-embedding inbound-synced
        rows whose ``embedding IS NULL``). With ``func_id`` only that Function
        is re-embedded; otherwise all Functions are refreshed in batches (and
        stores that support NULL-vector backfill also run one bounded pass).
        """
        from memplex.retrieval.embedding import EmbeddingService
        from memplex.storage.vector import InMemoryVectorStore

        store = self._resolve_store()
        backfill = getattr(store, "backfill_missing_embeddings", None)
        if payload.get("backfill_missing"):
            if not callable(backfill):
                return {"status": "skipped", "reason": "no_embedding_backfill", "backfilled": {}}
            limit = int(payload.get("limit", 100) or 100)
            stats = dict(backfill(limit=limit))
            logger.info("Refresh vector backfill: updated=%d scanned=%d", stats.get("updated", 0), stats.get("scanned", 0))
            return {"status": "completed", "backfilled": stats}

        service = self._embedding_service
        if service is None:
            service = EmbeddingService(
                storage=store,
                vector_store=InMemoryVectorStore(),
            )
            self._embedding_service = service

        func_id = payload.get("func_id")
        if func_id:
            service.refresh(func_id)
            logger.info("Refresh vector: refreshed %s", func_id)
            return {"status": "completed", "refreshed": 1}
        result = service.refresh_all()
        logger.info("Refresh vector: refreshed %d functions", result.refreshed)
        out: dict[str, Any] = {"status": "completed", "refreshed": result.refreshed}
        if callable(backfill):
            limit = int(payload.get("limit", 100) or 100)
            out["backfilled"] = dict(backfill(limit=limit))
        return out

    def _handle_compaction(self, payload: dict) -> dict | CompactionResult:
        """Handle COMPACTION tasks.

        When a CompactionPipeline is injected at init time, this handler
        delegates to it.  Otherwise falls back to a stub.
        """
        trigger = payload.get("trigger", "manual")
        scope = payload.get("scope", "global")
        logger.info("Compaction triggered: trigger=%s scope=%s", trigger, scope)
        if self._compaction_pipeline is not None:
            compaction_scope = CompactionScope(scope)
            return asyncio.run(self._compaction_pipeline.run(compaction_scope))
        return {"status": "completed", "trigger": trigger, "scope": scope}

    # ── Recovery ────────────────────────────────────────────────────

    def _recover_pending_tasks(self) -> None:
        """Populate only the bounded ready queue; durable state is authoritative."""
        self._fill_due_queue()
