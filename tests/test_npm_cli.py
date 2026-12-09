"""Exercise the npm entry point with the actual managed CLI and argument parser."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "npm" / "memplex"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js required for the npm CLI")


def run_cli(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    assert NODE is not None
    return subprocess.run(
        [NODE, str(PACKAGE / "bin" / "memplex.js"), *args],
        env=env, capture_output=True, text=True, timeout=30, check=False,
    )


def test_npm_cli_first_use_reports_pinned_setup_without_creating_a_runtime(tmp_path: Path):
    env = {"HOME": str(tmp_path), "PATH": os.defpath}
    expected = json.loads((PACKAGE / "package.json").read_text())["version"]
    assert run_cli(env, "--version").stdout.strip() == f"memplex {expected}"
    missing = run_cli(env, "--output", "json", "doctor")
    assert missing.returncode != 0
    assert f"npx memplex@{expected} setup" in missing.stderr
    assert not (tmp_path / ".local").exists()


def test_npm_cli_delegates_global_options_and_preserves_python_exit_status(tmp_path: Path):
    data_home = tmp_path / "workspace with spaces"
    managed = data_home / "memplex" / "agent-venv"
    managed.parent.mkdir(parents=True)
    managed.symlink_to(sys.prefix, target_is_directory=True)
    env = {"HOME": str(tmp_path), "PATH": os.defpath, "XDG_DATA_HOME": str(data_home)}
    result = run_cli(env, "--output=json", "agent", "list")
    assert result.returncode == 0, result.stderr
    assert "claude-code" in result.stdout
    invalid = run_cli(env, "recall", "--unknown-option")
    assert invalid.returncode == 2


def test_npm_cli_rejects_an_incomplete_custom_environment(tmp_path: Path):
    managed = tmp_path / "custom venv"
    venv.EnvBuilder(with_pip=False).create(managed)
    env = {"HOME": str(tmp_path), "PATH": os.defpath, "MEMPLEX_VENV_DIR": str(managed)}
    result = run_cli(env, "health")
    assert result.returncode != 0
    assert "Managed Memplex version is missing" in result.stderr
