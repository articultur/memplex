"""The handoff benchmark exercises live, bounded, cross-session capture."""
from benchmarks import agent_handoff as handoff


def test_directional_host_cases_cover_all_pairs_without_revealing_the_receipt():
    cases = list(handoff.cases(seed=43))
    assert len(cases) == 20
    assert {(c.writer, c.reader) for c in cases} == {
        (a, b) for a in handoff.HOSTS for b in handoff.HOSTS if a != b
    }
    assert len({c.receipt for c in cases}) == len(cases)
    assert all(c.receipt not in c.query and c.receipt in c.reply for c in cases)
    assert [c.receipt for c in cases] != [c.receipt for c in handoff.cases(seed=44)]


def test_recall_after_restart_is_scoped_and_budgeted(monkeypatch):
    monkeypatch.setenv("MEMPLEX_EMBEDDING_MODEL", "default")
    monkeypatch.setenv("MEMPLEX_AUTO_DENSE_DISABLE", "1")
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_DIR", raising=False)
    monkeypatch.delenv("MEMPLEX_LOCAL_ONNX_MODEL", raising=False)
    cases = list(handoff.cases(seed=7))[:2]
    result = handoff.evaluate(cases, budget=350)
    assert result["n"] == 2
    assert result["backend"] == "hashed_lexical"
    assert result["leaks"] == 0 and result["isolation_checks"] == 6
    assert result["arms"]["none"]["hits"] == 0
    assert all(row["tokens_used"] <= 350 for row in result["records"])
    assert cases[0].receipt in result["records"][0]["contexts"]["memplex"]
    assert all(row["contexts"]["none"] == "" for row in result["records"])


def test_native_writer_events_match_the_platform_capture_paths(monkeypatch, tmp_path):
    from types import SimpleNamespace

    events = {}

    def spy(_svc, host, *_args):
        def after_response(*args, metadata):
            events.setdefault(host, set()).add(metadata["hook_event_name"])

        return SimpleNamespace(after_response=after_response)

    monkeypatch.setattr(handoff, "_runtime", spy)
    handoff._capture(None, list(handoff.cases(44)), tmp_path, 350)
    assert events == {
        "codex": {"Stop"}, "claude-code": {"Stop"}, "hermes": {"sync_turn"},
        "openclaw": {"agent_end"}, "antigravity": {"Stop"},
    }
