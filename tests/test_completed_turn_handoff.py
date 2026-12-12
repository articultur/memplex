"""Portable, real hook names for the completed-dialogue capture contract."""
from __future__ import annotations

import pytest

from memplex.adapters.agent_runtime import AgentMemoryRuntime
from memplex.config import MemplexConfig
from memplex.service import MemplexService


@pytest.mark.parametrize("hook", [None, "Stop", "agent_end", "sync_turn"])
def test_assertion_keeps_its_own_object_and_trust_when_the_answer_agrees(config, hook):
    service = MemplexService(config=config)
    service.start()
    try:
        runtime = AgentMemoryRuntime(service=service, user_id="alice", session_id="handoff")
        assertion = "The team database is Cedar."
        runtime.after_response(assertion, assertion, metadata={"hook_event_name": hook})
        facts = [f for f in service.store.list_facts() if f.subject == "The team database"]
        assert {(f.provenance["author_role"], f.trust_tier, f.object_) for f in facts} == {
            ("user", 4, "Cedar"), ("assistant", 1, "Cedar"),
        }
        assert len({f.id for f in facts}) == len({f.source_paragraphs[0] for f in facts}) == 2
        assert all(f.invalid_at is None for f in facts)
    finally:
        service.stop()


def test_answer_cannot_correct_or_complete_a_user_preference(config):
    service = MemplexService(config=config)
    service.start()
    try:
        runtime = AgentMemoryRuntime(service=service, user_id="alice", session_id="handoff")
        runtime.after_response("I prefer lemon tea.", "Try coffee.", metadata={"hook_event_name": "Stop"})
        preferences = service.store.list_preferences()
        assert [p.preference for p in preferences] == ["I prefer lemon tea."]
    finally:
        service.stop()


@pytest.mark.parametrize("question", [
    "What is the Willow build receipt?", "请检查是否通过集成测试。", "Check whether the release is ready.",
])
def test_question_with_copula_keeps_the_reply_in_the_same_passage(config, question, monkeypatch):
    service = MemplexService(config=config)
    service.start()
    try:
        runtime = AgentMemoryRuntime(service=service, user_id="alice")
        writes = []
        monkeypatch.setattr(runtime, "write_text", lambda text, **kw: writes.append(text))
        runtime.after_response(question, "RILL-8236.")
        assert writes == [f"User: {question}\nAssistant: RILL-8236."]
    finally:
        service.stop()


@pytest.fixture
def config(tmp_path):
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "project.sqlite3")
    cfg.embedding.model = "default"
    cfg.llm.query_enhancement = False
    cfg.llm.factual_capture = False
    return cfg


@pytest.mark.parametrize(("host", "hook"), [
    ("codex", None), ("antigravity", "Stop"), ("claude-code", "Stop"), ("openclaw", "agent_end"),
    ("hermes", "sync_turn"), ("hermes", "on_pre_compress"), ("hermes", "on_session_end"),
])
def test_completed_answer_recalled_by_another_profile_after_restart(config, tmp_path, host, hook):
    svc = MemplexService(config=config)
    svc.start()
    identity = {"user_id": "alice", "project_path": str(tmp_path), "prefetch": False, "token_budget": 180, "top_k": 1}
    try:
        writer = AgentMemoryRuntime(service=svc, agent=host, session_id="work", **identity)
        writer.after_response(
            "Verify a Willow checkpoint before handing off.", "Fixture archived. Receipt RILL-8236.",
            metadata={"hook_event_name": hook} if hook else None,
        )
    finally:
        svc.stop()
    other = MemplexService(config=config)
    other.start()
    try:
        reader = "hermes" if host == "codex" else "codex"
        runtime = AgentMemoryRuntime(service=other, agent=reader, session_id="continue", **identity)
        recalled = runtime.before_prompt("Which fixture should we use for the Willow checkpoint?")
        assert "Assistant: Fixture archived. Receipt RILL-8236." in recalled.context
        assert recalled.tokens_used <= 180
    finally:
        other.stop()


@pytest.mark.parametrize("metadata", [
    {"tool_name": "Edit"}, {"hook_event_name": "PostToolUse"}, {"hook_event_name": "on_memory_write"},
])
def test_tool_events_do_not_create_fictitious_assistant_replies(config, monkeypatch, metadata):
    service = MemplexService(config=config)
    service.start()
    try:
        runtime = AgentMemoryRuntime(service=service, user_id="alice")
        writes = []
        monkeypatch.setattr(runtime, "write_text", lambda text, **kw: writes.append(text))
        runtime.after_response("Saved.", "Observed tool use.", metadata=metadata)
        assert writes == ["Saved.\n\nObserved tool use."]
    finally:
        service.stop()


def test_failed_write_does_not_mark_identical_turn_as_already_saved(config, monkeypatch):
    service = MemplexService(config=config)
    service.start()
    try:
        runtime = AgentMemoryRuntime(service=service, user_id="alice")
        writes = []

        def write(text, **kwargs):
            writes.append(text)
            if len(writes) == 1:
                raise OSError("temporary failure")

        monkeypatch.setattr(runtime, "write_text", write)
        with pytest.raises(OSError, match="temporary"):
            runtime.after_response("Which checkpoint?", "ID-732.")
        runtime.after_response("Which checkpoint?", "ID-732.")
        runtime.after_response("Which checkpoint?", "ID-732.")
        assert len(writes) == 2 and writes[0] == writes[1]
    finally:
        service.stop()
