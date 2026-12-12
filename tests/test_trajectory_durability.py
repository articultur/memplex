"""Reopening a trace must retain its visual and retrieval identity."""
import pytest

from memplex.config import MemplexConfig
from memplex.service import MemplexService
from memplex.storage.lite.store import _validate_raw_paragraph


@pytest.mark.parametrize("mode", ["observations", "actions"])
def test_grouped_action_index_preserves_raw_observations(tmp_path, monkeypatch, mode):
    from benchmarks.lme_v2_corpus import write_trajectory_text

    monkeypatch.setenv("LME2_A11Y_INDEX", mode)
    monkeypatch.setenv("MEMPLEX_RAW_PARAGRAPH_LAYER", "1")
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "bank")
    cfg.embedding.model = "hashed"
    cfg.llm.query_enhancement = False
    service = MemplexService(config=cfg)
    service.start()
    try:
        for step, label in enumerate(["Save", "Save", "Open"]):
            text = (
                "[trajectory run env=browser]\n"
                f"[run @ https://desk.example/p{step}] screenshot=shots/{step}.png "
                f"action=click(save) obs=button '{label}'"
            )
            write_trajectory_text(service, text)
    finally:
        service.stop()
    reopened = MemplexService(config=cfg)
    reopened.start()
    try:
        raw = "\n".join(p["raw_text"] for p in reopened.store.list_paragraphs().values())
        for n in range(3):
            assert f"https://desk.example/p{n}" in raw
            assert f"shots/{n}.png" in raw
        procedures = [v for v in reopened.store.list_functions() if v.domain == "procedure"]
        assert len(procedures) == (2 if mode == "actions" else 3)
        assert "shots/0.png" in {v.namespace["screenshot_refs"] for v in procedures}
    finally:
        reopened.stop()


def test_choice_budget_never_drops_a_question_image():
    from memplex.processing.multimodal import retrieved_image_budget

    assert retrieved_image_budget("What next?\n(A) Open\n(B) Dismiss", 2) == 0
    assert retrieved_image_budget("Choose\nA. 标记\nB. 导出", 2) == 0
    assert retrieved_image_budget("Open option A. Then option B.", 2) == 2
    assert retrieved_image_budget("A: describe the icon", 2) == 2
    assert retrieved_image_budget("Where is the button?", 0) == 0
    with pytest.raises(ValueError):
        retrieved_image_budget("", -1)


@pytest.mark.parametrize("authority", ["", "rw"])
def test_original_trajectory_survives_reopen(tmp_path, monkeypatch, authority):
    monkeypatch.setenv("MEMPLEX_LITE_SQLITE_AUTHORITY", authority)
    config = MemplexConfig()
    config.storage.backend = "lite"
    config.storage.path = str(tmp_path / "bank")
    config.llm.query_enhancement = False
    config.embedding.model = "default"
    trace = (
        "[trajectory t42 env=web] Goal: Open the archive\n"
        "[t42 @ https://example.org/archive] screenshot=shots/42.png "
        "action=click('archive') obs=Page: Archive | heading 'Archive' | button 'Restore'"
    )
    first = MemplexService(config=config)
    first.start()
    try:
        first.write_text(trace)
        expected = {p["id"] for p in first.store.list_paragraphs().values() if p.get("is_trajectory")}
        assert expected
    finally:
        first.stop()
    second = MemplexService(config=config)
    second.start()
    try:
        paragraphs = second.store.list_paragraphs()
        assert all(paragraphs[key]["is_trajectory"] is True for key in expected)
        hits = second.query("Archive Restore").results
        assert any("shots/42.png" in hit.visual_refs for hit in hits)
    finally:
        second.stop()


@pytest.mark.parametrize("flag", [None, 1, 0, "true", [], {}])
def test_trajectory_marker_has_a_strict_boolean_type(flag):
    row = {"id": "p1", "raw_text": "trace", "is_trajectory": flag}
    with pytest.raises(ValueError, match="is_trajectory"):
        _validate_raw_paragraph(row)


def test_legacy_rows_and_unexpected_keys_remain_distinct():
    row = {"id": "p1", "raw_text": "trace"}
    assert "is_trajectory" not in _validate_raw_paragraph(row.copy())
    assert _validate_raw_paragraph({**row, "is_trajectory": False})["is_trajectory"] is False
    with pytest.raises(ValueError, match="keys"):
        _validate_raw_paragraph({**row, "unexpected": True})


def test_known_traces_do_not_participate_in_dialogue_or_source_checks(monkeypatch):
    from memplex import query_pipeline
    from memplex.retrieval.session_evidence import has_dialogue

    row = {"id": "trace", "is_trajectory": True, "raw_text": "User: Go\nAssistant: done"}
    assert not has_dialogue([row])
    assert has_dialogue([{**row, "is_trajectory": False}])
    inspected = []
    monkeypatch.setattr(query_pipeline, "source_is_current", lambda item: inspected.append(item.id))
    pipeline = object.__new__(query_pipeline.QueryPipeline)
    # Rejected on type alone, before constructing expensive source views.
    assert not pipeline._eligible_session_row(row, context=None, namespace_filter=None)
    assert not inspected
