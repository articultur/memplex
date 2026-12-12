"""Check FTS5 itself, without dense or whole-corpus fallback."""

import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from memplex.models import Function
from memplex.storage.lite.search_index import SQLiteFTSIndex


@pytest.mark.parametrize(
    ("query", "passage"),
    [
        ("海岸风力", "北部海岸多雾且风力很大"),
        ("あさねこ", "くもりあさひとこねこさん"),
        ("해안바람", "서쪽해안에서찬바람이다"),
        ("桥", "他们步行过桥才见到山顶"),
        ("灯塔dock_2", "旧港灯塔附近有小船靠岸"),
    ],
)
@pytest.mark.parametrize("typed", [False, True])
def test_fts_resolves_short_terms_inside_unsegmented_passages(tmp_path, query, passage, typed):
    node = Function(id="coast", name=passage)
    fact = SimpleNamespace(id="typed", name=passage)
    index = SQLiteFTSIndex(
        tmp_path / "fts.db", {node.id: node}, lambda n: n.name,
        facts={fact.id: fact}, typed_text_factory=lambda n: n.name,
    )
    run = index.search_typed if typed else index.search
    assert [key for key, _ in run(query, top_k=1)] == [fact.id if typed else node.id]
    assert node.name == fact.name == passage
    node.name = fact.name = "private harbor"
    assert run(query, top_k=1) == []
    assert run("harbor", top_k=1)


def test_fts_mixed_text_does_not_match_across_original_word_boundaries(tmp_path):
    node = Function(id="ship", name="海。岸灯塔 cold_start.java")
    index = SQLiteFTSIndex(tmp_path / "fts.db", {node.id: node}, lambda n: n.name)
    assert index.search("cold_start.java", top_k=1)
    with closing(sqlite3.connect(tmp_path / "fts.db")) as db:
        rows = db.execute("SELECT func_id FROM memplex_fts WHERE memplex_fts MATCH ?", ('"海岸"',))
        assert rows.fetchall() == []


def test_fts_long_cjk_query_finds_terms_before_single_character_noise(tmp_path):
    node = Function(id="ship", name="渔港附近明天起降温")
    index = SQLiteFTSIndex(tmp_path / "fts.db", {node.id: node}, lambda n: n.name)
    phrase = "".join(chr(0x5600 + i) for i in range(80))
    assert index.search("渔港" + phrase, top_k=1)
