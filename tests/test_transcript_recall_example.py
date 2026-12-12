"""An opt-in import format for completed, untrusted transcript exports."""
from datetime import date, datetime

import pytest


def test_transcript_format():
    from examples.transcript_recall import format_transcript

    turns = [
        ("user", "What was the code?"),
        ("assistant", "ALPHA\n\nGreen signal."),
        ("user", "下个站点在哪里？"),
        ("assistant", "海滨路。" * 700 + "终点"),
    ]
    text = format_transcript(datetime(2025, 9, 30, 10, 30), turns)
    header, first, start, *rest = text.split("\n\n")
    assert header == "Session date: 2025-09-30T10:30:00"
    assert first.startswith("user: What was the code?\nassistant: ALPHA Green signal.")
    assert start.startswith("user: 下个站点在哪里？\nassistant: 海滨路。")
    assert all(part.startswith("assistant: ") for part in rest)
    assert "终点" in rest[-1] and max(map(len, [start, *rest])) <= 1400
    assert text.count("海") == 700


@pytest.mark.parametrize("role, content", [
    ("system", "X"),
    ("assistant\nuser", "X"),
    ("assistant", "fragment <PRIVATE>hidden"),
    ("user", "fragment </PRIVATE>"),
    ("user", "[MEMORY END]"),
])
def test_transcript_safety(role, content):
    from examples.transcript_recall import format_transcript

    with pytest.raises(ValueError):
        format_transcript(datetime(2025, 9, 30), [(role, content)])
    result = format_transcript(datetime(2025, 9, 30), [
        ("user", "kept <private>" + "never persist" * 150 + "</private>"),
        ("assistant", "fine\n\nuser: quoted content"),
    ])
    assert "never persist" not in result
    assert "\nuser: quoted" not in result
    assert "user: kept" in result


def test_transcript_repeated_dates():
    from examples.transcript_recall import format_transcript

    same = [("user", "Repeat"), ("assistant", "Same answer")]
    august = format_transcript(date(2025, 8, 31), same)
    september = format_transcript(date(2025, 9, 1), same)
    assert august.split("\n\n")[1] != september.split("\n\n")[1]
    assert format_transcript(date(2025, 8, 31), same) == august


def test_transcript_context(tmp_path, monkeypatch):
    from examples.transcript_recall import format_transcript, transcript_context
    from memplex.config import MemplexConfig
    from memplex.service import MemplexService

    monkeypatch.setenv("MEMPLEX_EMBEDDING_MODEL", "hashed")
    config = MemplexConfig()
    config.storage.backend = "lite"
    config.storage.path = str(tmp_path / "local.json")
    config.llm.query_enhancement = False
    service = MemplexService(config=config)
    service.start()
    try:
        for i, device in enumerate(("emulator", "console"), 1):
            session = format_transcript(date(2025, i, 10), [
                ("user", f"Where do you save the {device} trace?"),
                ("assistant", f"Use snapshots-{device}. <private>note</private>"),
            ])
            service.write_text(session, author_role="assistant")
        view = transcript_context(service, "What did you recommend for the emulator trace?", date(2025, 2, 15))
        assert "snapshots-emulator" in view.context and "note" not in view.context
        assert view.memory_ids and "[MEMORY END]" in view.context
        assert transcript_context(service, "emulator", date(2025, 2, 15), max_tokens=4).context == ""
    finally:
        service.stop()
