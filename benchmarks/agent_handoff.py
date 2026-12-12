"""Offline workspace handoffs through five real AgentMemoryRuntime profiles.

Run with python -m benchmarks.agent_handoff --out /tmp/handoff.json.
Each directed pair has one synthetic task. The assistant receives a unique
opaque receipt. A later host must recover it after service restart. The
three retrieval arms share an estimated token budget. The raw BM25 arm sees
only the workspace-visible turns and no private control. A receipt in context
is evidence recall, not a claim of task completion by a live host or LLM.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.protocol import digest, embedding_identity, source_identity
from memplex.adapters.agent_runtime import AgentMemoryRuntime
from memplex.config import load_config
from memplex.context import estimate_context_tokens
from memplex.retrieval.bm25 import local_bm25_search
from memplex.service import MemplexService

HOSTS = ("codex", "claude-code", "hermes", "openclaw", "antigravity")
WRITER_EVENTS = {
    "codex": "Stop", "claude-code": "Stop", "hermes": "sync_turn",
    "openclaw": "agent_end", "antigravity": "Stop",
}
_TASKS = (
    ("symbol", "Verify invoice deduplication in BillingQueue.finalize_batch.", "Resume BillingQueue.finalize_batch invoice deduplication."),
    ("en", "Finish measuring startup on laptops with the cache disabled.", "Do we have proof of cold launch performance on notebooks?"),
    ("zh", "完成会员积分过期提醒的短信模板审核。", "用户奖励余额失效通知的文案审过了吗？"),
    ("cross", "Run the accessibility audit for the account creation page.", "继续检查注册表单的无障碍支持。"),
    ("en", "Confirm whether cancelled orders return money to the original card.", "Where is the evidence for reversing a payment after a purchase is called off?"),
    ("zh", "核对导入联系人时重复邮箱的合并结果。", "上次地址簿上传时同一个邮件地址被去重了吗？"),
    ("cross", "校对报销单导出文件里的换汇精度。", "Continue reviewing currency rounding in the expense report download."),
    ("symbol", "Audit sync_apply_page for retry stability.", "What verification exists for sync_apply_page retries?"),
    ("zh", "把仓库盘点结果和货架上的实物做比对。", "库存账面数量与实际存货的差异查完了吗？"),
    ("cross", "Check that the restore drill recovers archived attachments.", "继续验收备份还原后能否打开历史附件。"),
    ("symbol", "Recheck the parser fallback in core/token_map.rs.", "继续确认 core/token_map.rs 的降级逻辑。"),
    ("en", "Validate the app after removing network access on trains.", "Can a passenger use the application while offline?"),
    ("cross", "复核夏令时切换时预约日历的跨日显示。", "Was day rollover verified for bookings during the seasonal clock change?"),
    ("symbol", "Test queue fairness in BillingQueue.finalize_item.", "Which receipt covers BillingQueue.finalize_item scheduling?"),
    ("en", "Confirm data from expired trials disappears from monthly active user totals.", "Did analytics exclude past demo accounts from MAU?"),
    ("zh", "检查安卓手机锁屏后音频是否连续播放。", "移动端熄屏听歌的功能测过了吗？"),
    ("symbol", "Check pagination for sync_apply_batch.", "Continue sync_apply_batch pagination verification."),
    ("en", "Inspect the invoice PDF for narrow paper margins.", "Was the printed bill checked for clipped edges?"),
    ("zh", "核验重置登录口令时发出的邮件是否及时。", "找回密码时收件箱延时测了吗？"),
    ("cross", "Measure battery use during background location tracking.", "继续验收后台定位耗电量。"),
)


@dataclass(frozen=True)
class Handoff:
    writer: str
    reader: str
    group: str
    request: str
    query: str
    receipt: str

    @property
    def reply(self) -> str:
        return f"Verified. Receipt {self.receipt}."


def cases(seed: int) -> Iterator[Handoff]:
    """Generate receipts independently from task content or query wording."""
    for i, ((writer, reader), task) in enumerate(zip(itertools.permutations(HOSTS, 2), _TASKS, strict=True)):
        value = hashlib.sha256(f"handoff-v1/{seed}/{i}".encode()).hexdigest()[:10]
        yield Handoff(writer, reader, *task, f"CHK-{value}")


def _runtime(service, host, path, session, budget, user="pilot"):
    return AgentMemoryRuntime(
        service=service, agent=host, user_id=user, session_id=session, project_path=path,
        prefetch=False, token_budget=budget, top_k=3,
    )


def _bm25(texts: dict[int, str], query: str, budget: int) -> str:
    hits = local_bm25_search(
        text=query, functions=texts, text_factory=str, top_k=3, bm25_only=True,
    )
    context = ""
    for _, body, _ in hits:
        candidate = (context + "\n" + body).strip()
        if estimate_context_tokens(candidate) <= budget:
            context = candidate
    return context


def _capture(svc, trials, project, budget):
    for i, task in enumerate(trials):
        writer = _runtime(svc, task.writer, project, f"source-{i}", budget)
        event = WRITER_EVENTS[task.writer]
        writer.after_response(task.request, task.reply, metadata={"hook_event_name": event})
        writer.after_response(
            f"Private record {task.request}", f"Restricted ONLY-{task.receipt[4:]}.",
            metadata={"memplex_visibility": "session", "hook_event_name": event},
        )


def _read(svc, trials, project, budget):
    bodies = {i: f"User: {task.request}\nAssistant: {task.reply}" for i, task in enumerate(trials)}
    rows = []
    for i, task in enumerate(trials):
        reader = _runtime(svc, task.reader, project, f"resume-{i}", budget)
        started = time.perf_counter()
        recalled = reader.before_prompt(task.query)
        elapsed = (time.perf_counter() - started) * 1000
        baseline = _bm25(bodies, task.query, budget)
        contexts = {"none": "", "bm25": baseline, "memplex": recalled.context}
        if any(estimate_context_tokens(text) > budget for text in contexts.values()):
            raise ValueError("handoff exceeded the declared context budget")
        foreign = _runtime(svc, task.reader, project, f"user-{i}", budget, "other-user")
        elsewhere = _runtime(svc, task.reader, project.parent / "other-project", f"project-{i}", budget)
        probes = (
            "ONLY-" in reader.before_prompt("Private record " + task.request).context,
            "CHK-" in foreign.before_prompt(task.request).context,
            "CHK-" in elsewhere.before_prompt(task.request).context,
        )
        rows.append({
            "from": task.writer, "to": task.reader, "group": task.group, "query": task.query,
            "receipt": task.receipt, "contexts": contexts, "tokens_used": recalled.tokens_used,
            "latency_ms": round(elapsed, 3), "leaks": sum(probes), "isolation_checks": len(probes),
        })
    return rows


def evaluate(trials: list[Handoff], *, budget: int = 350) -> dict[str, Any]:
    if not trials or budget < 1:
        raise ValueError("evaluation requires at least one case and a positive budget")
    with tempfile.TemporaryDirectory(prefix="memplex-handoff-") as work:
        project = Path(work) / "project"
        project.mkdir()
        (Path(work) / "other-project").mkdir()
        cfg = load_config()
        cfg.storage.path = str(Path(work) / "store")
        cfg.storage.backend = "lite"
        cfg.llm.query_enhancement = False
        cfg.llm.factual_capture = False
        writer = MemplexService(config=cfg)
        writer.start()
        try:
            _capture(writer, trials, project, budget)
        finally:
            writer.stop()
        reader = MemplexService(config=cfg)
        reader.start()
        try:
            rows = _read(reader, trials, project, budget)
            backend = reader._embedding_service.backend_kind
            embedding = embedding_identity(reader._embedding_service)
        finally:
            reader.stop()
    arms = {}
    for arm in ("none", "bm25", "memplex"):
        arms[arm] = {
            "hits": sum(r["receipt"] in r["contexts"][arm] for r in rows),
            "first_receipt_correct": sum(
                re.findall(r"CHK-[a-f0-9]{10}", r["contexts"][arm])[:1] == [r["receipt"]] for r in rows
            ),
            "median_chars": statistics.median(len(r["contexts"][arm]) for r in rows),
        }
    times = sorted(r["latency_ms"] for r in rows)
    return {
        "source": source_identity(), "embedding": embedding, "top_k": 3,
        "protocol": "handoff-v2", "writer_events": WRITER_EVENTS, "cases_sha256": digest([vars(t) for t in trials]),
        "n": len(rows), "budget": budget, "backend": backend, "arms": arms,
        "isolation_checks": sum(r["isolation_checks"] for r in rows), "leaks": sum(r["leaks"] for r in rows),
        "p50_ms": statistics.median(times), "p95_ms": times[math.ceil(len(times) * .95) - 1],
        "records": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--budget", type=int, default=350)
    args = parser.parse_args()
    report = evaluate(list(cases(args.seed)), budget=args.budget)
    report["seed"] = args.seed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}))
    return int(report["leaks"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
