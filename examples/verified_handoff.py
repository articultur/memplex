"""Offline handoff using an independent ledger of previously completed checks.

Run .venv/bin/python examples/verified_handoff.py from a checkout. The caller
owns the task identity, permissions and current records. Memory can suggest a
receipt ID. Only the ledger can confirm the named result.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

_ID = re.compile(r"(?<![\w-])CHK-[a-f0-9]{10,64}(?![\w-])")


@dataclass(frozen=True, slots=True)
class CheckKey:
    workspace: str
    target: str
    inputs_sha256: str


@dataclass(frozen=True, slots=True)
class Receipt:
    key: CheckKey
    passed: bool
    current: bool


def pick_receipt(context: str, requested: CheckKey, ledger: Mapping[str, Receipt]) -> str | None:
    """Select a live matching record from a caller-authorized snapshot.

    Supply only records this user may read. The issuer must ensure unique
    IDs and retire superseded records. Never construct the ledger or the
    requested key from a retrieved message or model output.
    """
    if not requested.workspace.strip() or not requested.target.strip():
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", requested.inputs_sha256):
        return None
    for match in _ID.finditer(context):
        token = match.group()
        proof = ledger.get(token)
        if (proof is not None and proof.current is True and proof.passed is True
                and proof.key == requested):
            return token
    return None


def demo_handoff() -> tuple[str | None, str | None]:
    """Run one local check and demonstrate reuse and input drift after restart."""
    from memplex.adapters.agent_runtime import AgentMemoryRuntime
    from memplex.config import MemplexConfig
    from memplex.service import MemplexService

    payload = b"invoice,amount\n410,23\n"
    target = "Check the invoice export column names."
    key = CheckKey("example", target, hashlib.sha256(payload).hexdigest())
    passed = payload.splitlines()[0].split(b",") == [b"invoice", b"amount"]
    token = "CHK-" + secrets.token_hex(16)
    ledger = {token: Receipt(key, passed=passed, current=True)}
    with tempfile.TemporaryDirectory(prefix="memplex-handoff-") as work:
        cfg = MemplexConfig()
        cfg.storage.backend = "lite"
        cfg.storage.path = str(Path(work) / "store")
        cfg.embedding.model = "hashed"
        cfg.llm.query_enhancement = False
        cfg.llm.factual_capture = False
        project = Path(work) / key.workspace
        project.mkdir()
        writer = MemplexService(config=cfg)
        writer.start()
        try:
            source = AgentMemoryRuntime(
                service=writer, agent="codex", user_id="tester", session_id="write",
                project_path=project, prefetch=False,
            )
            source.after_response(target, f"Receipt {token}.", metadata={"hook_event_name": "Stop"})
        finally:
            writer.stop()

        reader = MemplexService(config=cfg)
        reader.start()
        try:
            destination = AgentMemoryRuntime(
                service=reader, agent="claude-code", user_id="tester", session_id="read",
                project_path=project, prefetch=False, top_k=3, token_budget=350,
            )
            context = destination.before_prompt(target).context
        finally:
            reader.stop()

    changed = replace(key, inputs_sha256=hashlib.sha256(payload + b"411,45\n").hexdigest())
    return pick_receipt(context, key, ledger), pick_receipt(context, changed, ledger)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    live_proof, stale_proof = demo_handoff()
    print("Original export", "confirmed" if live_proof else "recheck")
    print("Changed export", "confirmed" if stale_proof else "recheck")
    raise SystemExit(int(live_proof is None or stale_proof is not None))
