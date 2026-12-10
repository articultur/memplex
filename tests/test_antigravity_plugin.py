"""Tests for native Antigravity plugin lifecycle, strict hooks, MCP, and interop."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from memplex.adapters import antigravity_plugin, cli
from memplex.adapters.agent_installer import (
    inspect_agent_installation,
    install_agent,
    uninstall_agent,
)
from memplex.adapters.agent_runtime import (
    AgentMemoryRuntime,
    get_agent_manifest,
    list_agent_profiles,
)
from memplex.adapters.managed_identity import ManagedIdentityError
from memplex.adapters.runtime_status import read_runtime_status, runtime_status_path
from memplex.config import MemplexConfig
from memplex.service import MemplexService


def _lite_service(storage_path: Path) -> MemplexService:
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(storage_path)
    return MemplexService(config=cfg)


def _antigravity_env(
    *,
    host_root: Path,
    storage_path: Path,
    plugin_root: Path | None = None,
) -> dict[str, str]:
    env = {
        **os.environ,
        "ANTIGRAVITY_CONFIG_DIR": str(host_root),
        "MEMPLEX_STORAGE_BACKEND": "lite",
        "MEMPLEX_STORAGE_PATH": str(storage_path),
        "MEMPLEX_EMBEDDING_CONTEXTUAL_RETRIEVAL": "false",
        "MEMPLEX_LLM_QUERY_ENHANCEMENT": "false",
    }
    if plugin_root is not None:
        env["PLUGIN_ROOT"] = str(plugin_root)
    return env


def test_antigravity_manifest_and_aliases(capsys: pytest.CaptureFixture[str]) -> None:
    profiles = list_agent_profiles()
    assert "antigravity" in profiles
    assert profiles["antigravity"]["hook_events"] == [
        "SessionStart",
        "PreInvocation",
        "PostToolUse",
        "Stop",
    ]
    for alias in ("antigravity", "agy", "anti-gravity", "antigravity-cli", "antigravity-ide"):
        assert get_agent_manifest(alias)["name"] == "antigravity"

    assert cli.main(["--output", "json", "agent", "manifest", "--agent", "agy"]) == 0
    manifest_payload = json.loads(capsys.readouterr().out)
    assert manifest_payload["name"] == "antigravity"

    assert cli.main(["--output", "json", "agent", "list"]) == 0
    list_payload = json.loads(capsys.readouterr().out)
    assert "antigravity" in list_payload


def test_antigravity_install_inspect_reinstall_uninstall_without_prior_config(
    tmp_path: Path,
) -> None:
    host_root = tmp_path / "antigravity"
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    installed = install_agent(
        "antigravity",
        target_dir=host_root,
        user_id="alice",
        project_path=workspace,
    )
    assert len(installed) == 1
    assert installed[0].status == "installed"

    plugin_dir = host_root / "plugins" / "memplex-antigravity"
    config_path = host_root / "config.json"
    assert config_path.exists()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["plugins"]["memplex-antigravity"] == {"enabled": True}

    manifest = json.loads((plugin_dir / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "memplex"
    assert manifest["repository"]["url"] == "https://github.com/articultur/memplex"

    mcp_config = json.loads((plugin_dir / "mcp_config.json").read_text(encoding="utf-8"))
    server = mcp_config["mcpServers"]["memplex"]
    assert server["command"] == "bash"
    assert server["args"] == [str((plugin_dir / "scripts" / "antigravity-plugin.sh").resolve()), "mcp"]
    assert server["env"]["PLUGIN_ROOT"] == str(plugin_dir.resolve())

    hooks = json.loads((plugin_dir / "hooks.json").read_text(encoding="utf-8"))
    memplex_hook = hooks["memplex"]
    assert memplex_hook["enabled"] is True
    assert memplex_hook["SessionStart"][0]["command"] == "bash ./scripts/antigravity-plugin.sh hook"
    assert memplex_hook["PreInvocation"][0]["command"] == "bash ./scripts/antigravity-plugin.sh hook"
    assert memplex_hook["Stop"][0]["command"] == "bash ./scripts/antigravity-plugin.sh hook"
    assert memplex_hook["PostToolUse"][0]["matcher"] == "*"
    assert (
        memplex_hook["PostToolUse"][0]["hooks"][0]["command"]
        == "bash ./scripts/antigravity-plugin.sh hook"
    )

    rules_file = plugin_dir / "rules" / "AGENTS.md"
    rules_text = rules_file.read_text(encoding="utf-8")
    assert len(rules_text.encode("utf-8")) < 24000
    assert "<private>" in rules_text
    assert (plugin_dir / "skills" / "mem-turn" / "SKILL.md").is_file()
    assert "Antigravity" in (plugin_dir / "skills" / "mem-turn" / "SKILL.md").read_text(
        encoding="utf-8"
    )

    launcher = plugin_dir / "scripts" / "antigravity-plugin.sh"
    assert os.access(launcher, os.X_OK)
    identity_path = plugin_dir / "memplex-agent.json"
    assert stat.S_IMODE(identity_path.stat().st_mode) == 0o600

    status = inspect_agent_installation("antigravity", target_dir=host_root)
    assert status["status"] == "healthy"
    assert status["selected_host"] == "antigravity"
    assert status["identity"]["user_id"] == "alice"
    assert status["identity"]["project_path"] == str(workspace.resolve())

    install_agent(
        "antigravity",
        target_dir=host_root,
        user_id="alice",
        project_path=workspace,
    )
    assert inspect_agent_installation("antigravity", target_dir=host_root)["status"] == "healthy"

    uninstall_agent("antigravity", target_dir=host_root)
    assert not plugin_dir.exists()
    assert not config_path.exists()
    assert inspect_agent_installation("antigravity", target_dir=host_root)["status"] == "not_installed"


def test_antigravity_preserves_jsonc_and_handles_post_install_edits_and_prior_entry(
    tmp_path: Path,
) -> None:
    host_root = tmp_path / "antigravity"
    host_root.mkdir()
    config_path = host_root / "config.json"
    original = '{\n  // caller comment\n  "plugins": {"other-plugin": {"enabled": true}}\n}\n'
    config_path.write_text(original, encoding="utf-8")
    config_path.chmod(0o640)

    install_agent("antigravity", target_dir=host_root, user_id="alice", project_path=tmp_path)
    installed_text = config_path.read_text(encoding="utf-8")
    assert "// caller comment" in installed_text
    assert '"other-plugin"' in installed_text

    # Mutate config after install so uninstall uses minimal surgical fallback.
    mutated_text = installed_text.rstrip()[:-1].rstrip() + ',\n  "customFlag": true\n}\n'
    config_path.write_text(mutated_text, encoding="utf-8")
    uninstall_agent("antigravity", target_dir=host_root)
    after_uninstall = config_path.read_text(encoding="utf-8")
    assert '"customFlag": true' in after_uninstall
    assert '"other-plugin"' in after_uninstall
    assert "memplex-antigravity" not in after_uninstall

    # Prior caller entry for memplex-antigravity is restored when post-install edits prevent exact restore.
    prior = {"plugins": {"memplex-antigravity": {"enabled": False, "owner": "caller"}}}
    config_path.write_text(json.dumps(prior, indent=2) + "\n", encoding="utf-8")
    install_agent("antigravity", target_dir=host_root, user_id="alice", project_path=tmp_path)
    parsed = json.loads(config_path.read_text(encoding="utf-8"))
    assert parsed["plugins"]["memplex-antigravity"]["enabled"] is True
    assert parsed["plugins"]["memplex-antigravity"]["owner"] == "caller"
    parsed["callerAdded"] = 1
    config_path.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    uninstall_agent("antigravity", target_dir=host_root)
    restored = json.loads(config_path.read_text(encoding="utf-8"))
    assert restored["callerAdded"] == 1
    assert restored["plugins"]["memplex-antigravity"] == {"enabled": False, "owner": "caller"}


def test_antigravity_refuses_unmanaged_plugin_and_detects_drift(tmp_path: Path) -> None:
    host_root = tmp_path / "antigravity"
    unmanaged_dir = host_root / "plugins" / "memplex-antigravity"
    unmanaged_dir.mkdir(parents=True)
    (unmanaged_dir / "plugin.json").write_text('{"name": "custom"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="not managed by Memplex"):
        install_agent("antigravity", target_dir=host_root, user_id="alice", project_path=tmp_path)

    status = inspect_agent_installation("antigravity", target_dir=host_root)
    assert status["status"] == "unmanaged"
    uninstall_agent("antigravity", target_dir=host_root)
    assert unmanaged_dir.exists()

    # Clean managed install + config drift
    clean_root = tmp_path / "antigravity-clean"
    install_agent("antigravity", target_dir=clean_root, user_id="alice", project_path=tmp_path)
    config_path = clean_root / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["plugins"]["memplex-antigravity"]["enabled"] = False
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    drifted = inspect_agent_installation("antigravity", target_dir=clean_root)
    assert drifted["status"] == "drifted"
    assert "memory provider is not selected" in drifted["drift_reasons"]


def test_antigravity_hooks_strict_protojson_debouncing_and_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_root = tmp_path / "antigravity"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    storage_path = tmp_path / "memory"

    install_agent("antigravity", target_dir=host_root, user_id="alice", project_path=workspace)
    plugin_root = host_root / "plugins" / "memplex-antigravity"
    launcher = plugin_root / "scripts" / "antigravity-plugin.sh"
    env = _antigravity_env(host_root=host_root, storage_path=storage_path, plugin_root=plugin_root)

    # Seed one workspace decision so SessionStart and PreInvocation have real data to recall.
    service = _lite_service(storage_path)
    service.start()
    try:
        AgentMemoryRuntime(
            service=service,
            agent="antigravity",
            user_id="alice",
            session_id="seed-session",
            project_path=workspace,
        ).after_response(
            user_message="Use PostgreSQL 16 client tools for backup tests.",
            assistant_message="Recorded postgresql-client-16 decision.",
        )
    finally:
        service.stop()

    def run_hook(payload: dict[str, object]) -> dict[str, object]:
        proc = subprocess.run(
            ["bash", str(launcher), "hook"],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    # 1. SessionStart emits strict injectSteps shape.
    session_out = run_hook(
        {
            "hookEventName": "SessionStart",
            "conversationId": "conv-1",
            "cwd": str(workspace),
        }
    )
    assert set(session_out) <= {"injectSteps"}
    if session_out:
        msg = session_out["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "postgresql-client-16" in msg or "PostgreSQL" in msg

    # 2. PreInvocation invocationNum == 0 recalls and returns strict protojson injectSteps.
    pre_out = run_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-1",
            "invocationNum": 0,
            "lastUserInput": "What database client version should backup tests use?",
            "cwd": str(workspace),
        }
    )
    assert set(pre_out) == {"injectSteps"}
    assert "hookSpecificOutput" not in pre_out
    assert "additionalContext" not in pre_out
    assert "postgresql-client-16" in pre_out["injectSteps"][0]["systemMessage"]["systemMessage"]

    # 3. PreInvocation invocationNum > 0 debounces to {} without invoking recall.
    monkeypatch.setenv("PLUGIN_ROOT", str(plugin_root))
    monkeypatch.setenv("MEMPLEX_STORAGE_BACKEND", "lite")
    monkeypatch.setenv("MEMPLEX_STORAGE_PATH", str(storage_path))
    monkeypatch.setattr(
        antigravity_plugin,
        "_runtime",
        lambda _identity: (_ for _ in ()).throw(AssertionError("debounced call hit runtime")),
    )
    assert (
        antigravity_plugin.dispatch_hook(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-1",
                "invocationNum": 1,
                "lastUserInput": "What database client version should backup tests use?",
            }
        )
        == {}
    )
    # Also verify skipping Memplex's own MCP tool and skipping canceled/continuation Stop.
    assert (
        antigravity_plugin.dispatch_hook(
            {
                "hookEventName": "PostToolUse",
                "toolCall": {"name": "memory_search", "args": {"query": "pg"}},
            }
        )
        == {}
    )
    assert (
        antigravity_plugin.dispatch_hook(
            {
                "hookEventName": "Stop",
                "continuationActive": True,
                "lastAssistantMessage": "should be skipped",
            }
        )
        == {}
    )
    assert (
        antigravity_plugin.dispatch_hook(
            {
                "hookEventName": "Stop",
                "terminationReason": "USER_CANCELED",
                "lastAssistantMessage": "should be skipped",
            }
        )
        == {}
    )

    # 4. PostToolUse captures regular tool use via real launcher subprocess.
    post_out = run_hook(
        {
            "hookEventName": "PostToolUse",
            "conversationId": "conv-1",
            "toolCall": {
                "name": "run_command",
                "args": {"CommandLine": "pytest tests/test_antigravity_plugin.py <private>tok</private>"},
            },
        }
    )
    assert post_out == {}

    # 5. Stop captures from transcriptPath when lastAssistantMessage is absent and strips <private>.
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(
            [
                json.dumps({"role": "user", "content": "Check backup client"}),
                json.dumps(
                    {
                        "role": "model",
                        "parts": [
                            {"text": "Verified agy-transcript-canary <private>secret-val</private>."}
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    stop_out = run_hook(
        {
            "hookEventName": "Stop",
            "conversationId": "conv-1",
            "transcriptPath": str(transcript),
        }
    )
    assert stop_out == {}

    # Verify Stop captured the transcript answer without private text.
    service = _lite_service(storage_path)
    service.start()
    try:
        recalled = AgentMemoryRuntime(
            service=service,
            agent="antigravity",
            user_id="alice",
            session_id="conv-2",
            project_path=workspace,
        ).before_prompt("agy-transcript-canary")
        assert "agy-transcript-canary" in recalled.context
        assert "secret-val" not in recalled.context
    finally:
        service.stop()


def test_antigravity_runtime_failure_persists_redacted_status_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_root = tmp_path / "antigravity"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    install_agent("antigravity", target_dir=host_root, user_id="alice", project_path=workspace)
    plugin_root = host_root / "plugins" / "memplex-antigravity"

    monkeypatch.setenv("PLUGIN_ROOT", str(plugin_root))
    monkeypatch.setenv("ANTIGRAVITY_CONFIG_DIR", str(host_root))

    class BrokenRuntime:
        def before_prompt(self, _query: str):
            raise RuntimeError("Bearer secret-token /Users/alice/private.db")

    class DummyService:
        def stop(self) -> None:
            pass

    monkeypatch.setattr(antigravity_plugin, "_runtime", lambda _id: (BrokenRuntime(), DummyService()))
    with pytest.raises(RuntimeError, match="secret-token"):
        antigravity_plugin.dispatch_hook(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-fail",
                "invocationNum": 0,
                "lastUserInput": "Need recall",
            }
        )

    status_file = runtime_status_path(host_root)
    raw = status_file.read_text(encoding="utf-8")
    assert "secret-token" not in raw
    assert "/Users/alice" not in raw
    assert read_runtime_status(status_file, agent="antigravity")["state"] == "degraded"
    assert inspect_agent_installation("antigravity", target_dir=host_root)["status"] == "degraded"

    # Debounced invocationNum == 1 must NOT clear degraded status.
    class HealthyRuntime:
        def before_prompt(self, _query: str):
            return SimpleNamespace(context="healthy recalled memory")

    monkeypatch.setattr(antigravity_plugin, "_runtime", lambda _id: (HealthyRuntime(), DummyService()))
    assert (
        antigravity_plugin.dispatch_hook(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-fail",
                "invocationNum": 1,
                "lastUserInput": "Need recall",
            }
        )
        == {}
    )
    assert read_runtime_status(status_file, agent="antigravity")["state"] == "degraded"

    # Real recall success clears degraded status.
    recovered = antigravity_plugin.dispatch_hook(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "conv-fail",
            "invocationNum": 0,
            "lastUserInput": "Need recall",
        }
    )
    assert "healthy recalled memory" in recovered["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert read_runtime_status(status_file, agent="antigravity")["state"] == "healthy"
    assert inspect_agent_installation("antigravity", target_dir=host_root)["status"] == "healthy"


def test_antigravity_identity_fails_closed_when_tampered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_root = tmp_path / "antigravity"
    install_agent("antigravity", target_dir=host_root, user_id="alice", project_path=tmp_path)
    plugin_root = host_root / "plugins" / "memplex-antigravity"
    identity_path = plugin_root / "memplex-agent.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    identity["agent"] = "codex"
    identity_path.write_text(json.dumps(identity), encoding="utf-8")

    monkeypatch.setenv("PLUGIN_ROOT", str(plugin_root))
    with pytest.raises(ManagedIdentityError, match="reinstall required"):
        antigravity_plugin._identity_config()


def test_antigravity_mcp_stdio_round_trip(tmp_path: Path) -> None:
    host_root = tmp_path / "antigravity"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    storage_path = tmp_path / "mcp-memory"
    install_agent("antigravity", target_dir=host_root, user_id="alice", project_path=workspace)
    plugin_root = host_root / "plugins" / "memplex-antigravity"
    launcher = plugin_root / "scripts" / "antigravity-plugin.sh"
    env = _antigravity_env(host_root=host_root, storage_path=storage_path, plugin_root=plugin_root)

    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "antigravity-test", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_turn_end",
                "arguments": {
                    "user_message": "Remember antigravity-mcp-canary uses uv locked sync.",
                    "assistant_message": "Saved antigravity-mcp-canary.",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_turn_begin",
                "arguments": {"prompt": "antigravity-mcp-canary"},
            },
        },
    ]
    proc = subprocess.run(
        ["bash", str(launcher), "mcp"],
        input="\n".join(json.dumps(item) for item in requests) + "\n",
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    by_id = {resp["id"]: resp for resp in responses if "id" in resp}
    assert by_id[1]["result"]["serverInfo"]["name"] == "memplex"
    turn_begin = json.loads(by_id[3]["result"]["content"][0]["text"])
    assert turn_begin["agent"] == "antigravity"
    assert "antigravity-mcp-canary" in turn_begin["context"]


def test_antigravity_cross_host_workspace_interop_and_session_isolation(tmp_path: Path) -> None:
    workspace = tmp_path / "shared-workspace"
    workspace.mkdir()
    service = _lite_service(tmp_path / "shared-store")
    service.start()
    try:
        agy = AgentMemoryRuntime(
            service=service,
            agent="antigravity",
            user_id="alice",
            session_id="agy-session-1",
            project_path=workspace,
        )
        agy.after_response(
            user_message="Antigravity workspace decision agy-shared-token.",
            assistant_message="Saved shared workspace decision.",
        )

        codex = AgentMemoryRuntime(
            service=service,
            agent="codex",
            user_id="alice",
            session_id="codex-session-1",
            project_path=workspace,
        )
        assert "agy-shared-token" in codex.before_prompt("agy-shared-token").context

        codex.write_text("Codex private session codex-secret-session-token.", visibility="session")
        assert "codex-secret-session-token" not in agy.before_prompt("codex-secret-session-token").context

        codex.after_response(
            user_message="Codex shared decision codex-to-agy-token.",
            assistant_message="Recorded cross-host decision.",
        )
        assert "codex-to-agy-token" in agy.before_prompt("codex-to-agy-token").context

        for peer in ("claude-code", "openclaw", "hermes"):
            peer_runtime = AgentMemoryRuntime(
                service=service,
                agent=peer,
                user_id="alice",
                session_id=f"{peer}-session",
                project_path=workspace,
            )
            assert "agy-shared-token" in peer_runtime.before_prompt("agy-shared-token").context
    finally:
        service.stop()


def test_antigravity_cli_subcommand_rejects_bad_args(capsys: pytest.CaptureFixture[str]) -> None:
    assert antigravity_plugin.main([]) == 2
    assert "usage:" in capsys.readouterr().err
    assert antigravity_plugin.main(["invalid"]) == 2
    assert sys.executable
