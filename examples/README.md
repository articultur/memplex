# Examples

Runnable, offline, side-effect-free introductions to the Memplex service
API. Every example stores its data in a throwaway temporary directory —
nothing touches `~/.memplex`.

```bash
# from a source checkout
.venv/bin/python examples/quickstart.py
.venv/bin/python examples/temporal_facts.py
.venv/bin/python examples/verified_handoff.py
.venv/bin/python -m examples.transcript_recall
```

| Example | Shows |
| --- | --- |
| [quickstart.py](quickstart.py) | Minimal closed loop: `write_text()` → `query()` → top-k recall. |
| [temporal_facts.py](temporal_facts.py) | Bi-temporal facts: correction supersedes the old value, `as_of` reconstructs what was believed at any point in time. |
| [verified_handoff.py](verified_handoff.py) | Retrieve a previous check after a restart, confirm it against an independent ledger and request a new check when the input changes. |
| [transcript_recall.py](transcript_recall.py) | Group requests with their replies and preserve the source date when importing a conversation export. |

The transcript example is for an isolated, single-owner Lite store.
Supply a trusted session date and ordered user and assistant messages.
The example normalizes whitespace, splits long answers, and uses the
conservative assistant trust tier for mixed messages. It rejects malformed
redactions, unsafe content and reserved framing. Review rejected transcripts
separately. Retain the originals for quoting, code and formatting. The
local-development context is only suitable for a private offline archive.

The handoff example uses a temporary Lite store and two host profiles.
The calling application already knows the expected job and controls the
authorized, current ledger. Treat IDs as lookup hints. For a real job,
bind the key to its exact inputs, source, dependency lock, runtime, flags
and permission scope. Reject expired or withdrawn records at the issuer.
If an authorized ledger supports direct lookup by task and exact inputs,
use that lookup for verification. Always run required acceptance gates.

For agent-host installation (Codex, Claude Code, OpenClaw, Hermes) see the
[root README](../README.md) and [docs/agent-integration.md](../docs/agent-integration.md).
