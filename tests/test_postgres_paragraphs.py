"""ADR-013 Stage 2 / Phase-B B3: PG raw-paragraph layer contract tests.

Real PostgreSQL via the shared conftest fixtures (pgserver-backed);
assertions go entirely through the store API. The whole module skips
when pgserver/psycopg2 are absent.
"""

import os
import pathlib
import sys

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pytest

pytest.importorskip("psycopg2")
pytest.importorskip("pgserver")

from memplex.models.paragraph import Paragraph, persisted_paragraph_id


@pytest.fixture
def pg_store(pg_function_dsn):
    from memplex.storage.postgres import PostgresMemoryStore
    from memplex.storage.postgres_resources import PostgresStorageResources, VectorCapabilityRequest

    resources = PostgresStorageResources(dsn=pg_function_dsn)
    resources.ensure_ready(
        VectorCapabilityRequest(dim=0, policy="disabled"), "development"
    )
    s = PostgresMemoryStore(dsn=pg_function_dsn, ready_pool=resources.ready_pool)
    s.clear()
    yield s
    resources.close()


def test_persist_and_read_back(pg_store):
    para = Paragraph(
        id="para_001",
        source="text#para_001",
        section="",
        raw_text="Alice keeps a rare blue-throated parrot named Kiwi.",
    )
    pg_store.persist_paragraphs([para], trust_tier=4, source_hint="text")

    expected_id = persisted_paragraph_id("text", "para_001", para.raw_text.strip())
    row = pg_store.get_paragraph(expected_id)
    assert row is not None, "the content-addressed id must resolve on PG too"
    assert row["raw_text"] == para.raw_text.strip()
    assert row["trust_tier"] == 4


def test_persist_is_idempotent(pg_store):
    para = Paragraph(id="para_002", source="", section="", raw_text="Idempotent row.")
    pg_store.persist_paragraphs([para], trust_tier=3, source_hint="text")
    pg_store.persist_paragraphs([para], trust_tier=3, source_hint="text")
    expected_id = persisted_paragraph_id("text", "para_002", "Idempotent row.")
    row = pg_store.get_paragraph(expected_id)
    assert row is not None


def test_missing_paragraph_reads_none(pg_store):
    assert pg_store.get_paragraph("text:para_999:deadbeef") is None


def test_real_pg_tier2_cap_list_mark_evict_and_fusion(pg_store, monkeypatch):
    monkeypatch.setenv("MEMPLEX_TRUST_TIER2_CAP", "2")
    paras = [
        Paragraph(id="cap1", source="t#cap1", section="", raw_text="First web snippet one"),
        Paragraph(id="cap2", source="t#cap2", section="", raw_text="Second web snippet two"),
        Paragraph(id="cap3", source="t#cap3", section="", raw_text="Third web snippet three"),
    ]
    pg_store.persist_paragraphs(paras, trust_tier=2, source_hint="web")
    rows = pg_store.list_paragraphs(limit=10)
    assert len(rows) == 2

    fid_keep, fid_evict = list(rows.keys())[:2]
    assert pg_store.mark_paragraphs_consolidated({fid_keep: "consol-live-1"}) == 1
    assert pg_store.get_paragraph(fid_keep)["consolidated_into"] == "consol-live-1"
    assert pg_store.evict_paragraphs([fid_evict]) == 1
    assert pg_store.get_paragraph(fid_evict) is None

    monkeypatch.setenv("MEMPLEX_PARAGRAPH_FUSION", "primary")
    fused = pg_store.vector_search("web snippet", top_k=5)
    assert fused and fused[0].func_id == fid_keep


def test_real_pg_search_preferences_consolidation_and_entity_hubs(pg_store, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from memplex.consolidation import consolidate
    from memplex.entity_hubs import build_entity_hubs
    from memplex.models import Preference

    pg_store.add_preference(
        Preference(
            id="pref-live-1",
            name="Roast Preference",
            domain="coffee",
            aspect="roast",
            preference="Always brew Ethiopian light roast coffee.",
            trust_tier=4,
        )
    )
    pref_hits = pg_store.search_preferences("Ethiopian light roast", top_k=3)
    assert [h.func_id for h in pref_hits] == ["pref-live-1"]

    # Seed paragraphs across two sessions and age one expired row.
    base = datetime(2026, 6, 1, 10, 0, tzinfo=UTC)
    for idx, (text, day_offset) in enumerate(
        [
            ("Maya rehearses violin pieces every morning.", 0),
            ("Maya always rehearses violin pieces each morning.", 2),
            ("Maya rehearses violin pieces before breakfast.", 4),
            ("Unrelated ancient stray note.", -120),
        ],
        start=1,
    ):
        pg_store.persist_paragraphs(
            [Paragraph(id=f"c{idx}", source=f"s{idx}#c{idx}", section="", raw_text=text)],
            trust_tier=4,
            source_hint=f"s{idx}",
        )
    # Set deterministic created_at inside JSONB data so span & TTL gates trigger cleanly.
    expected_ids = [
        persisted_paragraph_id("s1", "c1", "Maya rehearses violin pieces every morning."),
        persisted_paragraph_id("s2", "c2", "Maya always rehearses violin pieces each morning."),
        persisted_paragraph_id("s3", "c3", "Maya rehearses violin pieces before breakfast."),
        persisted_paragraph_id("s4", "c4", "Unrelated ancient stray note."),
    ]
    timestamps = [
        base.isoformat(),
        (base + timedelta(days=2)).isoformat(),
        (base + timedelta(days=4)).isoformat(),
        (base - timedelta(days=120)).isoformat(),
    ]
    ctx = pg_store._authorization_context()
    with pg_store._pool_manager.transaction(pg_store._bind_transaction_scope, ctx) as (_, cur):
        for pid, ts in zip(expected_ids, timestamps, strict=True):
            cur.execute(
                "UPDATE memplex_paragraphs SET data = jsonb_set(data, '{created_at}', to_jsonb(%s::text), true) WHERE id = %s",
                (ts, pid),
            )

    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION_MIN_OBSERVATIONS", "3")
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION_MIN_SPAN_DAYS", "1")
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION_PARAGRAPH_TTL_DAYS", "30")
    creport = consolidate(pg_store, now=base + timedelta(days=5))
    assert len(creport.promoted) == 1
    assert creport.evicted == [expected_ids[3]]

    monkeypatch.setenv("MEMPLEX_ENTITY_HUBS", "1")
    hreport = build_entity_hubs(
        pg_store,
        lambda _prompt: "ENTITY: Maya || SESSIONS: 0,1,2 || EVIDENCE: 'violin rehearsal logs'",
    )
    assert len(hreport.created) == 1
    second_hreport = build_entity_hubs(
        pg_store,
        lambda _prompt: "ENTITY: Maya || SESSIONS: 0,1,2 || EVIDENCE: 'violin rehearsal logs'",
    )
    assert second_hreport.created == []
    assert second_hreport.skipped_existing == 1
