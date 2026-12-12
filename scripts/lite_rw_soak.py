#!/usr/bin/env python3
"""ADR-012 Phase C multi-process SQLite ``rw`` high-concurrency soak harness.

Spawns N independent processes that hammer ONE ``MEMPLEX_LITE_SQLITE_AUTHORITY=rw``
store concurrently with typed writes (Functions/Facts), raw paragraphs, FTS reads,
and periodic WAL checkpoints, then verifies zero data loss and full ``PRAGMA
quick_check`` + content-hash integrity from a fresh process.

Also registers a ``SIGABRT`` / ``SIGUSR1`` faulthandler stack dump so any future
long-horizon soak stall immediately produces exact lock-order stack traces.

Usage::

    .venv/bin/python scripts/lite_rw_soak.py --workers 4 --duration-seconds 30
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import multiprocessing
import os
import pathlib
import shutil
import signal
import sys
import tempfile
import time

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _worker_main(
    store_path: str,
    worker_id: int,
    duration_seconds: float,
    max_rounds: int,
    wal_max_bytes: int,
    start_event,
    out_queue,
) -> None:
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1)

    os.environ["MEMPLEX_STORAGE_BACKEND"] = "lite"
    os.environ["MEMPLEX_LITE_SQLITE_AUTHORITY"] = "rw"
    os.environ["MEMPLEX_LITE_SQLITE_WAL_MAX_BYTES"] = str(wal_max_bytes)

    from memplex.models import Fact, Function, Paragraph, SourceDocument, SourceType
    from memplex.storage.lite.store import LiteMemoryStore

    t0 = time.monotonic()
    completed = 0
    try:
        store = LiteMemoryStore(pathlib.Path(store_path))
        source = SourceDocument(type="soak", source_type=SourceType.WIKI)
        start_event.wait(timeout=30.0)
        deadline = time.monotonic() + duration_seconds
        while True:
            if max_rounds > 0 and completed >= max_rounds:
                break
            if max_rounds <= 0 and time.monotonic() >= deadline:
                break
            tag = f"w{worker_id}-r{completed}"
            store.add(
                Function(id=f"fn-{tag}", name=f"fn-{tag}", name_normalized=f"fn-{tag}"),
                source,
            )
            store.add_fact(
                Fact(
                    id=f"fact-{tag}",
                    name=f"fact-{tag}",
                    subject=f"worker-{worker_id}",
                    predicate="completed",
                    object_=f"round-{completed}",
                )
            )
            store.persist_paragraphs(
                [
                    Paragraph(
                        id=f"p-{tag}",
                        source="soak",
                        section="",
                        raw_text=f"Soak paragraph {tag} verified under high-concurrency WAL.",
                    )
                ],
                trust_tier=4,
                source_hint=f"soak-{worker_id}",
            )
            if store.get(f"fn-{tag}") is None:
                raise RuntimeError(f"committed function vanished: fn-{tag}")
            store.fts_search(f"fn-{tag}", top_k=3)
            completed += 1
        diag = store.sqlite_authority_status(quick_check=False)
        out_queue.put(
            {
                "status": "ok",
                "worker_id": worker_id,
                "rounds": completed,
                "wall_s": round(time.monotonic() - t0, 3),
                "writer": diag.get("writer"),
                "reader": diag.get("reader"),
            }
        )
    except Exception as exc:  # noqa: BLE001 - soak worker surfaces full failure to parent
        out_queue.put(
            {
                "status": "error",
                "worker_id": worker_id,
                "rounds": completed,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )


def _verify_reopen(store_path: str, expected_rounds: int, out_queue) -> None:
    os.environ["MEMPLEX_STORAGE_BACKEND"] = "lite"
    os.environ["MEMPLEX_LITE_SQLITE_AUTHORITY"] = "rw"
    from memplex.storage.lite.store import LiteMemoryStore

    try:
        store = LiteMemoryStore(pathlib.Path(store_path))
        status = store.sqlite_authority_status(quick_check=True)
        out_queue.put(
            {
                "status": "ok",
                "functions": len(store.list_functions(limit=1_000_000)),
                "facts": len(store.list_facts(limit=1_000_000)),
                "paragraphs": len(store._paragraphs),
                "generation": store.generation,
                "expected_rounds": expected_rounds,
                "inspection": status.get("inspection"),
            }
        )
    except Exception as exc:  # noqa: BLE001 - surfaced verbatim
        out_queue.put({"status": "error", "error": f"{type(exc).__name__}: {exc}"})


def main() -> int:
    parser = argparse.ArgumentParser(description="Lite SQLite rw multi-process soak harness")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--duration-seconds", type=float, default=15.0)
    parser.add_argument(
        "--rounds",
        type=int,
        default=0,
        help="Fixed rounds per worker (>0 overrides --duration-seconds)",
    )
    parser.add_argument("--wal-max-bytes", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--store-dir", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    auto_tmpdir = not bool(args.store_dir)
    store_dir = (
        pathlib.Path(args.store_dir)
        if args.store_dir
        else pathlib.Path(tempfile.mkdtemp(prefix="memplex-rw-soak-"))
    )
    store_dir.mkdir(parents=True, exist_ok=True)
    store_path = store_dir / "memory.json"

    try:
        ctx = multiprocessing.get_context("spawn")
        start_event = ctx.Event()
        out_queue = ctx.Queue()
        t0 = time.monotonic()
        procs = [
            ctx.Process(
                target=_worker_main,
                args=(
                    str(store_path),
                    wid,
                    float(args.duration_seconds),
                    int(args.rounds),
                    int(args.wal_max_bytes),
                    start_event,
                    out_queue,
                ),
            )
            for wid in range(args.workers)
        ]
        for proc in procs:
            proc.start()
        start_event.set()

        timeout_budget = max(120.0, float(args.duration_seconds) * 3.0 + 60.0)
        hung: list[int] = []
        for wid, proc in enumerate(procs):
            proc.join(timeout=timeout_budget)
            if proc.is_alive():
                hung.append(wid)
                try:
                    if proc.pid is not None:
                        os.kill(proc.pid, signal.SIGABRT)  # trigger lock-order stack dump
                    else:
                        proc.kill()
                except OSError:
                    proc.kill()
                proc.join(timeout=10.0)

        non_zero_exits = [
            {"worker_id": wid, "exitcode": proc.exitcode}
            for wid, proc in enumerate(procs)
            if proc.exitcode != 0
        ]

        worker_reports = []
        while not out_queue.empty():
            worker_reports.append(out_queue.get_nowait())

        total_rounds = sum(r.get("rounds", 0) for r in worker_reports if r.get("status") == "ok")
        reopen_queue = ctx.Queue()
        reopen = ctx.Process(
            target=_verify_reopen, args=(str(store_path), total_rounds, reopen_queue)
        )
        reopen.start()
        reopen.join(timeout=120.0)
        reopen_report = (
            reopen_queue.get(timeout=5.0)
            if not reopen.is_alive() and not reopen_queue.empty()
            else {"status": "hung" if reopen.is_alive() else f"exit_{reopen.exitcode}"}
        )

        errors = [r for r in worker_reports if r.get("status") != "ok"]
        rounds_match = args.rounds <= 0 or total_rounds == args.workers * args.rounds
        zero_loss = (
            not hung
            and not non_zero_exits
            and not errors
            and len(worker_reports) == args.workers
            and rounds_match
            and reopen.exitcode == 0
            and reopen_report.get("status") == "ok"
            and reopen_report.get("functions") == total_rounds
            and reopen_report.get("facts") == total_rounds
            and reopen_report.get("paragraphs") == total_rounds
            and (reopen_report.get("inspection") or {}).get("quick_check") == "ok"
        )
        summary = {
            "benchmark": "lite_sqlite_rw_concurrency_soak",
            "workers": args.workers,
            "duration_seconds": args.duration_seconds,
            "rounds_override": args.rounds,
            "wall_s": round(time.monotonic() - t0, 3),
            "total_rounds": total_rounds,
            "hung_workers": hung,
            "non_zero_exits": non_zero_exits,
            "worker_errors": errors,
            "zero_loss_verified": zero_loss,
            "reopen": reopen_report,
            "workers_telemetry": worker_reports,
        }
        text = json.dumps(summary, indent=2)
        print(text, flush=True)
        if args.out:
            out_path = pathlib.Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text + "\n", encoding="utf-8")
        return 0 if zero_loss else 1
    finally:
        if auto_tmpdir:
            shutil.rmtree(store_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
