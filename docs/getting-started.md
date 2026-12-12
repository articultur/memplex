# Getting Started

This guide installs Memplex into local AI agents and verifies that the automatic
memory loop can both capture and recall context.

## Requirements

- macOS, Linux, or another shell environment with Bash.
- Python 3.11 or newer.
- One of `uv`, `python -m venv`, or an existing Python environment.
- Optional: Node.js/npm for the `npx memplex@latest setup` entrypoint.

## Fast Path

Install into detected local agents:

```bash
npx memplex@latest setup
```

Install into every supported agent config on the machine:

```bash
npx memplex@latest setup --agent all --project-path "$PWD"
```

Preview without writing files:

```bash
npx memplex@latest setup --agent all --project-path "$PWD" --dry-run
```

## Choose One Agent

```bash
npx memplex@latest setup --agent codex --project-path "$PWD"
npx memplex@latest setup --agent claude-code --project-path "$PWD"
npx memplex@latest setup --agent openclaw --project-path "$PWD"
npx memplex@latest setup --agent hermes --project-path "$PWD"
```

Supported agent ids are:

| Agent id | Host |
| --- | --- |
| `auto` | detect installed hosts |
| `all` | install every supported host |
| `codex` | Codex MCP config |
| `claude-code` | Claude Code plugin and lifecycle hooks |
| `openclaw` | OpenClaw memory plugin slot |
| `hermes` | Hermes memory provider plugin |

Starting with Memplex 3.4.1, Claude Code announces available project memory
on a fresh launch and retrieves the matching records when you submit a task.
Resumed and compacted sessions can load context immediately. Set
`MEMPLEX_SESSION_QUERY` for a specific startup briefing. A prompt such as
“Please record this decision. We chose Juniper.” is captured when the turn
finishes. A prompt that also asks about a previous decision triggers recall.

## Python-First Install

If npm is unavailable, install the Python package directly:

```bash
uv tool install memplex
memplex setup --agent all --project-path "$PWD"
```

If you are already inside a Python environment:

```bash
python -m pip install --upgrade memplex
python -m memplex setup --agent all --project-path "$PWD"
```

## Version-bound installer

通过 npm 使用与发布版本绑定的包内安装器：

```bash
npx memplex@latest setup --agent all --project-path "$PWD"
```

也可以先安装 Python 工具，再执行相同的 setup 命令：

```bash
uv tool install memplex
memplex setup --agent codex --project-path "$PWD"
```

## What The Installer Writes

| Agent | Files/config written |
| --- | --- |
| Codex | `~/.codex/config.toml` or `$CODEX_HOME/config.toml` |
| Claude Code | plugin files under the Claude config marketplace |
| OpenClaw | `openclaw.json` plus `extensions/memplex` |
| Hermes | `config.yaml`, `memplex.json`, and `plugins/memplex` |

After installing the public npm release, add its managed Python commands to
this shell so the examples below can use `memplex`:

```bash
export PATH="${MEMPLEX_VENV_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/memplex/agent-venv}/bin:$PATH"
```

If you passed `--venv-dir` to setup, set `MEMPLEX_VENV_DIR` to that path first.
Memplex 3.4.1 also accepts commands such as
`npx memplex --output json doctor --agent codex --smoke` directly.

## Verify The Install

List supported profiles:

```bash
memplex --output json agent list
```

Inspect one agent manifest:

```bash
memplex --output json agent manifest --agent codex
```

Run a local capture and recall smoke:

```bash
memplex --output json agent capture \
  --agent codex \
  --user-message "Use lite storage for local development." \
  --assistant-message "Recorded."

memplex --output json agent recall \
  --agent codex \
  "What storage should local development use?"
```

The second command should return a JSON object with a non-empty `context` when
the memory was captured into the same user, session, project, and storage
namespace.

Run the normal health check:

```bash
memplex health
```

Run the productized doctor when you want one command that checks the installed
memory loop and explains what it found:

```bash
memplex --output json doctor --agent codex --profile local --smoke
```

Setup profiles are transparent presets. They describe defaults and expected
automation boundaries; they do not switch Memplex to a remote embedding service
or a different storage architecture:

```bash
memplex setup --profile local --agent codex --project-path "$PWD"
memplex setup --profile privacy --agent codex --project-path "$PWD"
memplex setup --profile max-recall --agent codex --project-path "$PWD"
memplex setup --profile team --agent codex --project-path "$PWD"
```

## Productized Memory Operations

Explain why a memory was or was not recalled:

```bash
memplex --output json recall "release hygiene" --explain
```

Inspect visibility scopes without changing authorization or storage behavior:

```bash
memplex --output json scope list
memplex --output json scope explain --agent codex --project-path "$PWD"
memplex --output json scope preview --agent codex --project-path "$PWD"
```

检查四个宿主的安装、身份与共享工作区，不写入或修复配置：

```bash
memplex --output json agent status --agent all
memplex --output json doctor --agent codex --target-dir "$CODEX_HOME"
```

`agent status` 会区分 `healthy`、`not_installed`、`unmanaged`、`drifted`，
并返回 `reinstall_needed` 与具体 `drift_reasons`。未安装本身不会让
`doctor` 失败；它会作为 warning 显示，便于在 CI 或新机器上先检查再安装。
`--agent all` 时请不要同时传单个 `--target-dir`；四个宿主应分别使用各自
默认目录（或 `CODEX_HOME`、`CLAUDE_CONFIG_DIR`、`OPENCLAW_CONFIG_DIR`、
`HERMES_CONFIG_DIR`）。

Review pending corrections through the inbox vocabulary:

```bash
memplex --output json inbox list
memplex inbox show <memory-id>
memplex inbox accept <memory-id> --field-role trigger
memplex inbox reject <memory-id> --field-role trigger
memplex inbox merge <memory-id> --field-role action --value "Use the corrected action."
```

Show recall/capture budgets and safety boundaries:

```bash
memplex --output json policy show --agent codex
```

List captured observation events with structured categories and token
estimates (the MCP `memory_observations` tool exposes the same surface to
agents):

```bash
memplex observations
memplex --output json observations --category bugfix --limit 20
```

Generate a local operator report:

```bash
memplex --output json report --agent codex
```

### Canonical Corpus

Corpus mode indexes explicit project memory files and keeps the files
canonical. It is opt-in, manifest-driven, read-only by default, and denylists
private agent directories such as `.codex`, `.agents`, and `.claude`.

Example `memplex-corpus.toml`:

```toml
[corpus]
name = "project-memory"
scope = "project"
include = ["MEMORY.md", "docs/**/*.md"]
```

Preview before indexing:

```bash
memplex --output json corpus preview --manifest memplex-corpus.toml
```

Index selected files without mutating the source files:

```bash
memplex --output json corpus index --manifest memplex-corpus.toml
```

Recall indexed corpus entries with source paths:

```bash
memplex --output json corpus recall "release gate"
```

## Offline Or Mainland China

Memplex does not require HuggingFace for the default local-agent path. The
default Lite retrieval path uses a SQLite FTS5 sidecar index with `bm25()`
ranking plus generated trigram tokens. If FTS5 is unavailable, it falls back to
pure-Python local BM25/trigram matching. Setup, hooks, MCP tools, capture,
recall, and compaction can run without reaching `huggingface.co`.

To make this explicit in a shell or agent config:

```bash
export MEMPLEX_EMBEDDING_MODEL=tfidf
```

To add offline semantic vectors from a local zero-PyTorch ONNX model:

```bash
python -m pip install "memplex[local-onnx]"
export MEMPLEX_LOCAL_ONNX_MODEL=/models/bge-small/model.onnx
export MEMPLEX_LOCAL_ONNX_TOKENIZER=/models/bge-small/tokenizer.json
```

With those variables set—or when `model_quantized.onnx` / `model_int8.onnx` /
`model.onnx` and `tokenizer.json` exist in `MEMPLEX_LOCAL_ONNX_DIR` or
`~/.cache/memplex/onnx` (disable `~/.cache/memplex/onnx` auto-discovery with
`MEMPLEX_LOCAL_ONNX_DISABLE=1`)—`MEMPLEX_EMBEDDING_MODEL=default` auto-enables
the local ONNX backend and safely falls back to local embedding if the runtime
is not available. You can also force explicit ONNX mode with `MEMPLEX_EMBEDDING_MODEL=local-onnx` or
`MEMPLEX_EMBEDDING_MODEL=local-onnx:/models/bge-small/model.onnx`; explicit
ONNX mode reports configuration errors instead of silently downgrading.

Alternatively, you can opt into the managed zero-PyTorch `fastembed` backend
(installed separately via `pip install fastembed`, kept out of locked
`pyproject.toml` extras for Python 3.13 portability):

```bash
python -m pip install fastembed
export MEMPLEX_EMBEDDING_MODEL=fastembed          # defaults to BAAI/bge-small-en-v1.5
# Or override model / cache directory:
export MEMPLEX_EMBEDDING_MODEL=fastembed:e5-small
export MEMPLEX_FASTEMBED_CACHE_DIR=~/.cache/memplex/fastembed
```

Explicit `fastembed` mode fails closed if `fastembed` is not installed rather
than silently falling back to lexical hashing.

Use HuggingFace-backed models only after you have network access, a local cache,
or an approved mirror:

```bash
export MEMPLEX_EMBEDDING_MODEL=minilm
export MEMPLEX_EMBEDDING_MODEL=bge-m3
export MEMPLEX_EMBEDDING_MODEL=hf:BAAI/bge-m3
```

If the host cannot reach HuggingFace, those explicit models fall back to local
embedding and SQLite FTS5/BM25+trigram retrieval instead of failing the agent
memory loop.

## Uninstall

Remove every Memplex-managed local agent integration:

```bash
npx memplex@latest uninstall --agent all
```

Or remove one host:

```bash
npx memplex@latest uninstall --agent codex
npx memplex@latest uninstall --agent claude-code
npx memplex@latest uninstall --agent openclaw
npx memplex@latest uninstall --agent hermes
```

Python-first uninstall:

```bash
memplex uninstall --agent all
```

The uninstaller removes only entries marked as managed by Memplex. Existing
unmanaged `memplex` entries are left alone.

## 一键安装 / 卸载示例（当前可复用）

```bash
memplex agent install --agent all --user-id alice --project-path "$PWD"
memplex agent install --agent codex --user-id alice --project-path "$PWD"
memplex agent install --agent claude-code --user-id alice --project-path "$PWD"
memplex agent install --agent openclaw --user-id alice --project-path "$PWD"
memplex agent install --agent hermes --user-id alice --project-path "$PWD"

memplex agent uninstall --agent all
memplex agent uninstall --agent hermes
```

## 集成核验（含回滚边界）

```bash
# Codex（按版本，某些 CLI 使用 plugin 而非 plugins）
codex plugin list --json

# OpenClaw：隔离检视
OPENCLAW_HOME=/tmp/openclaw-home \
OPENCLAW_CONFIG_PATH=$OPENCLAW_HOME/openclaw.json \
openclaw plugins inspect memplex --runtime --json

# Hermes：确认 provider 与内存状态
hermes memory status

# 若本机未安装 hermes 命令，可忽略该项
```

### 宿主与版本限制（当前机器）

- `hermes memory status` 需要 Hermes CLI 可用；本机若无 Hermes，跳过该条验证。
- `codex plugin list`/`codex plugins list` 为版本差异，实际可执行子命令以当前
  `codex --help` 输出为准。
- 当 OpenClaw 或 Hermes 配置已有未托管的同名条目时，安装会阻断；避免覆盖用户手工配置。
- OpenClaw/Hermes 的卸载在配置发生外部改动时是“可回退”而非“逐字回滚”。

## Troubleshooting

### Public release versus source checkout

For reproducible installs, pin a version available in the public registry:

```bash
npx --yes memplex@3.4.1 setup --agent codex --project-path "$PWD"
```

If npm cache permissions are broken, use a temporary cache:

```bash
npx --yes --cache /tmp/memplex-npm-cache memplex@latest setup
```

### Python Package Install Fails

Install with `uv` directly:

```bash
uv tool install --force memplex
```

Or use a project-local venv:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade memplex
.venv/bin/python -m memplex setup --agent codex --project-path "$PWD"
```

To test the source checkout, install it directly with `uv tool install .`
or use an editable project environment. `npx memplex@latest` installs the
public stable package from npm.

### The Agent Does Not See Memplex

Restart the host agent after installation. Then inspect the generated config:

```bash
memplex --output json agent manifest --agent codex
memplex --output json agent manifest --agent openclaw
memplex --output json agent manifest --agent hermes
```

### HuggingFace Is Blocked Or Slow

No action is required for the default setup. Keep
`MEMPLEX_EMBEDDING_MODEL=default` or set `MEMPLEX_EMBEDDING_MODEL=tfidf` to
avoid remote model loading entirely. Lite storage still uses SQLite
FTS5/BM25+trigram search for recall quality.

If you need a HuggingFace model for higher-quality semantic vectors, pre-cache
the model or configure an approved mirror in the HuggingFace/Python environment
before setting `MEMPLEX_EMBEDDING_MODEL=minilm`, `bge-m3`, or `hf:<model-id>`.

## Next Reading

- **New adopter:** [Memplex Explainer](explainer.md) and
  [Agent Integration Loop](agent-integration.md).
- **Evaluator or security reviewer:** [Capability mechanisms](capability-mechanisms.md),
  [machine-readable capability manifest](capabilities.json), and the
  [point-in-time open-source baseline](open-source-benchmark-baseline.md).
- **Operator:** [Production readiness](production-readiness.md) and the
  [production operations runbook](runbooks/production-operations.md).
- **Contributor:** [Architecture](architecture.md) and
  [architecture decision records](adr/README.md).
- **Project overview:** [README](../README.md).
