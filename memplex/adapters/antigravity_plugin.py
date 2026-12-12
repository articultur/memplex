"""Antigravity 原生插件入口：MCP stdio 与生命周期 Hook。

Antigravity 插件通过 ``PLUGIN_ROOT`` 找到安装器写入的托管身份文件，并以
Hook payload 中的 ``cwd`` / ``workspacePaths`` / ``conversationId`` 作为
动态工作区和会话来源，同时严格输出 Antigravity protojson Hook 契约格式。
"""

from __future__ import annotations

import getpass
import hashlib
import json
import logging
import os
import re
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

from memplex.adapters.agent_runtime import AgentMemoryRuntime
from memplex.adapters.managed_identity import (
    derive_managed_host_root,
    load_managed_identity,
)
from memplex.adapters.runtime_status import (
    clear_runtime_status_on_success,
    record_runtime_failure,
    runtime_status_path,
)
from memplex.config import load_config
from memplex.service import MemplexService

logger = logging.getLogger(__name__)

_PRIVATE_TAG_RE = re.compile(r"<private>.*?</private>", re.DOTALL)
_IDENTITY_FILE = "memplex-agent.json"
_MAX_TRANSCRIPT_TAIL_BYTES = 256 * 1024
_SKIPPED_STOP_REASONS = frozenset({"USER_CANCELED", "ERROR"})


def _strip_private(value: str) -> str:
    return _PRIVATE_TAG_RE.sub("", value)


def _sanitize(value: Any) -> Any:
    if isinstance(value, str):
        return _strip_private(value)
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    return value


def _safe_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _plugin_root() -> Path | None:
    raw = _safe_text(os.environ.get("PLUGIN_ROOT")) or _safe_text(
        os.environ.get("MEMPLEX_PLUGIN_ROOT")
    )
    return Path(raw).expanduser().resolve(strict=False) if raw else None


def _identity_config() -> dict[str, Any]:
    root = _plugin_root()
    if root is None:
        return {}
    path = root / _IDENTITY_FILE
    expected_host_root = derive_managed_host_root(root, expected_agent="antigravity")
    payload = load_managed_identity(
        path,
        expected_agent="antigravity",
        expected_host_root=expected_host_root,
    )
    return {
        "user_id": payload["user_id"],
        "project_path": payload["project_path"],
        "host_root": payload["host_root"],
    }


def _first_workspace_path(payload: dict[str, Any]) -> str:
    paths = payload.get("workspacePaths")
    if not isinstance(paths, list):
        return ""
    for item in paths:
        text = _safe_text(item)
        if text:
            return text
    return ""


def _identity(payload: dict[str, Any]) -> dict[str, str]:
    configured = _identity_config()
    user_id = (
        _safe_text(configured.get("user_id"))
        or _safe_text(os.environ.get("MEMPLEX_USER_ID"))
        or getpass.getuser()
    )
    session_id = (
        _safe_text(payload.get("conversationId"))
        or _safe_text(payload.get("sessionId"))
        or _safe_text(payload.get("session_id"))
        or _safe_text(os.environ.get("MEMPLEX_SESSION_ID"))
        or _safe_text(os.environ.get("ANTIGRAVITY_CONVERSATION_ID"))
        or f"antigravity-{os.getpid()}"
    )
    project_path = (
        _safe_text(configured.get("project_path"))
        or _safe_text(payload.get("cwd"))
        or _first_workspace_path(payload)
        or _safe_text(payload.get("project_path"))
        or _safe_text(os.environ.get("MEMPLEX_PROJECT_ROOT"))
        or os.getcwd()
    )
    return {
        "agent": "antigravity",
        "user_id": user_id,
        "session_id": session_id,
        "project_path": str(Path(project_path).expanduser().resolve(strict=False)),
    }


def _state_path(identity: dict[str, str]) -> Path:
    configured = _safe_text(os.environ.get("PLUGIN_DATA"))
    if configured:
        root = Path(configured).expanduser().resolve(strict=False)
    else:
        plugin_root = _plugin_root()
        root = (plugin_root or Path.cwd()) / ".memplex-data"
    key = f"{identity['user_id']}\u0000{identity['project_path']}\u0000{identity['session_id']}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    return root / "turns" / f"{digest}.json"


def _runtime_status_path() -> Path:
    """Keep hook health with the stable Antigravity host root, not per-turn data."""

    configured = _identity_config()
    default_root = str(Path.home() / ".gemini" / "config")
    root = Path(
        configured.get("host_root")
        or os.environ.get("ANTIGRAVITY_CONFIG_DIR", default_root)
    )
    return runtime_status_path(root)


def _record_runtime_failure(operation: str, error: BaseException) -> None:
    try:
        record_runtime_failure(
            _runtime_status_path(), agent="antigravity", operation=operation, error=error
        )
    except Exception as exc:  # noqa: BLE001 - logged degradation path
        logger.debug("suppressed Exception: %s", exc)


def _clear_runtime_status(operation: str) -> None:
    try:
        clear_runtime_status_on_success(
            _runtime_status_path(), agent="antigravity", operation=operation, completed=True
        )
    except Exception as exc:  # noqa: BLE001 - logged degradation path
        logger.debug("suppressed Exception in cleanup/degradation path: %s", exc)


def _write_turn_state(identity: dict[str, str], prompt: str) -> None:
    path = _state_path(identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "user_id": identity["user_id"],
        "session_id": identity["session_id"],
        "project_path": identity["project_path"],
        "prompt": _strip_private(prompt),
    }
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.chmod(0o600)
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _read_turn_state(identity: dict[str, str]) -> tuple[Path, dict[str, Any]]:
    path = _state_path(identity)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return path, {}
    if not isinstance(payload, dict):
        return path, {}
    if (
        _safe_text(payload.get("user_id")) != identity["user_id"]
        or _safe_text(payload.get("session_id")) != identity["session_id"]
        or _safe_text(payload.get("project_path")) != identity["project_path"]
    ):
        return path, {}
    return path, payload


def _runtime(identity: dict[str, str]) -> tuple[AgentMemoryRuntime, MemplexService]:
    service = MemplexService(config=load_config())
    service.start()
    return (
        AgentMemoryRuntime(
            service=service,
            agent="antigravity",
            user_id=identity["user_id"],
            session_id=identity["session_id"],
            project_path=identity["project_path"],
        ),
        service,
    )


def _inject_context_output(context: str) -> dict[str, Any]:
    if not context:
        return {}
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": f"[Memplex] 相关记忆：\n{context}",
                }
            }
        ]
    }


def _prompt(payload: dict[str, Any]) -> str:
    for key in ("lastUserInput", "prompt", "userPrompt", "user_prompt", "text"):
        text = _safe_text(payload.get(key))
        if text:
            return text
    return ""


def _session_start_query(identity: dict[str, str]) -> str:
    override = _safe_text(os.environ.get("MEMPLEX_SESSION_QUERY"))
    if override:
        return override
    project_name = Path(identity["project_path"]).name or identity["project_path"]
    return f"{project_name} project context conventions decisions"


def _extract_text_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("text", "content", "message"):
            extracted = _extract_text_value(value.get(key))
            if extracted:
                return extracted
        if "parts" in value:
            return _extract_text_value(value.get("parts"))
        return ""
    if isinstance(value, list):
        parts = [_extract_text_value(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    return ""


def _assistant_text_from_entry(entry: Any) -> str:
    if not isinstance(entry, dict):
        return ""
    role = _safe_text(entry.get("role")).lower()
    if not role and isinstance(entry.get("message"), dict):
        role = _safe_text(entry["message"].get("role")).lower()
    if role not in {"assistant", "model"}:
        return ""
    for key in ("content", "parts", "text", "message"):
        extracted = _extract_text_value(entry.get(key))
        if extracted:
            return extracted
    return ""


def _read_tail_lines(path: Path) -> list[str]:
    try:
        info = path.lstat()
    except OSError:
        return []
    if not stat.S_ISREG(info.st_mode):
        return []
    try:
        with path.open("rb") as handle:
            if info.st_size > _MAX_TRANSCRIPT_TAIL_BYTES:
                handle.seek(info.st_size - _MAX_TRANSCRIPT_TAIL_BYTES)
                raw = handle.read(_MAX_TRANSCRIPT_TAIL_BYTES)
                newline = raw.find(b"\n")
                if newline >= 0:
                    raw = raw[newline + 1 :]
            else:
                raw = handle.read(_MAX_TRANSCRIPT_TAIL_BYTES)
    except OSError:
        return []
    return raw.decode("utf-8", errors="replace").splitlines()


def _assistant_from_transcript(raw_path: str) -> str:
    if not raw_path:
        return ""
    for line in reversed(_read_tail_lines(Path(raw_path).expanduser())):
        text = line.strip()
        if not text:
            continue
        try:
            entry = json.loads(text)
        except json.JSONDecodeError:
            continue
        extracted = _assistant_text_from_entry(entry)
        if extracted:
            return extracted
    return ""


def _assistant_response(payload: dict[str, Any]) -> str:
    for key in (
        "lastAssistantMessage",
        "last_assistant_message",
        "assistantMessage",
        "assistant_message",
    ):
        text = _safe_text(payload.get(key))
        if text:
            return text
    transcript = _safe_text(payload.get("transcriptPath")) or _safe_text(
        payload.get("transcript_path")
    )
    return _assistant_from_transcript(transcript)


def _handle_recall(event: str, payload: dict[str, Any]) -> dict[str, Any]:
    if event == "PreInvocation":
        invocation_num = payload.get("invocationNum")
        if invocation_num is not None and (
            type(invocation_num) is not int or invocation_num != 0
        ):
            return {}
    identity = _identity(payload)
    query = _prompt(payload) if event == "PreInvocation" else _session_start_query(identity)
    if not query:
        return {}
    if event == "PreInvocation":
        _write_turn_state(identity, query)
    try:
        runtime, service = _runtime(identity)
        try:
            output = _inject_context_output(runtime.before_prompt(query).context)
        finally:
            service.stop()
    except Exception as exc:
        _record_runtime_failure("recall", exc)
        raise
    _clear_runtime_status("recall")
    return output


def _is_memplex_tool(tool_name: str) -> bool:
    lowered = tool_name.lower()
    return lowered.startswith("memory_") or "memplex" in lowered


def _handle_post_tool(payload: dict[str, Any]) -> dict[str, Any]:
    from memplex.core.hooks.policy import tool_narrative

    raw_tool_call = payload.get("toolCall")
    tool_call: dict[str, Any] = raw_tool_call if isinstance(raw_tool_call, dict) else {}
    tool_name = (
        _safe_text(tool_call.get("name"))
        or _safe_text(payload.get("toolName"))
        or _safe_text(payload.get("tool_name"))
    )
    if tool_name and _is_memplex_tool(tool_name):
        return {}
    tool_input = tool_call.get("args")
    if not isinstance(tool_input, dict):
        raw_input = payload.get("tool_input")
        tool_input = raw_input if isinstance(raw_input, dict) else {}
    narrative = _strip_private(tool_narrative(tool_name or "unknown", tool_input))
    if not narrative:
        return {}
    metadata: dict[str, Any] = {
        "tool_name": tool_name or "unknown",
        "tool_input": _sanitize(tool_input),
        "hook_event_name": "PostToolUse",
    }
    error_text = _safe_text(payload.get("error"))
    if error_text:
        metadata["error"] = _strip_private(error_text)
    identity = _identity(payload)
    try:
        runtime, service = _runtime(identity)
        try:
            runtime.after_response(
                user_message=narrative,
                assistant_message="Observed Antigravity tool use.",
                metadata=metadata,
            )
        finally:
            service.stop()
    except Exception as exc:
        _record_runtime_failure("capture", exc)
        raise
    _clear_runtime_status("capture")
    return {}


def _handle_stop(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("continuationActive") is True:
        return {}
    if _safe_text(payload.get("terminationReason")) in _SKIPPED_STOP_REASONS:
        return {}
    identity = _identity(payload)
    path, turn = _read_turn_state(identity)
    prompt = _safe_text(turn.get("prompt")) or _prompt(payload)
    assistant = _assistant_response(payload)
    if not prompt or not assistant:
        return {}

    capture_identity = {
        "agent": "antigravity",
        "user_id": _safe_text(turn.get("user_id")) or identity["user_id"],
        "session_id": _safe_text(turn.get("session_id")) or identity["session_id"],
        "project_path": _safe_text(turn.get("project_path")) or identity["project_path"],
    }
    try:
        runtime, service = _runtime(capture_identity)
        try:
            runtime.after_response(
                user_message=_strip_private(prompt),
                assistant_message=_strip_private(assistant),
                metadata={"hook_event_name": "Stop"},
            )
        finally:
            service.stop()
    except Exception as exc:
        _record_runtime_failure("capture", exc)
        raise
    _clear_runtime_status("capture")
    try:
        path.unlink()
    except OSError as exc:
        logger.debug("suppressed OSError in cleanup/degradation path: %s", exc)
    return {}


def dispatch_hook(payload: dict[str, Any]) -> dict[str, Any]:
    event = _safe_text(payload.get("hookEventName")) or _safe_text(payload.get("hook_event_name"))
    if event in {"SessionStart", "PreInvocation"}:
        return _handle_recall(event, payload)
    if event == "PostToolUse":
        return _handle_post_tool(payload)
    if event == "Stop":
        return _handle_stop(payload)
    return {}


def _read_stdin_payload() -> dict[str, Any]:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _run_hook() -> int:
    try:
        output = dispatch_hook(_read_stdin_payload())
    except Exception as exc:  # noqa: BLE001 - Hook failures must not block Antigravity.
        print(f"memplex antigravity hook skipped: {exc}", file=sys.stderr)
        output = {}
    sys.stdout.write(json.dumps(output, ensure_ascii=False) + "\n")
    return 0


def _run_mcp() -> int:
    identity = _identity({})
    os.environ["MEMPLEX_AGENT_ID"] = identity["agent"]
    os.environ["MEMPLEX_USER_ID"] = identity["user_id"]
    os.environ["MEMPLEX_SESSION_ID"] = identity["session_id"]
    os.environ["MEMPLEX_PROJECT_ROOT"] = identity["project_path"]
    from memplex.adapters.mcp_server import MCPServer

    MCPServer().run()
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] not in {"hook", "mcp"}:
        print("usage: python -m memplex.adapters.antigravity_plugin hook|mcp", file=sys.stderr)
        return 2
    return _run_hook() if arguments[0] == "hook" else _run_mcp()


if __name__ == "__main__":
    raise SystemExit(main())
