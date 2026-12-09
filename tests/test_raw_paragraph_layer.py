"""ADR-013 Stage 2 raw-paragraph layer contract tests.

Covers: write-path persistence of verbatim text, deterministic
content-addressed ids resolvable from source_paragraphs, retrieval legs
(vector + BM25) surfacing raw text, restart survival, trust tiers, and
tier penalty interplay.
"""

import os

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")

from memplex.config import MemplexConfig
from memplex.service import MemplexService


def _service(tmp_path):
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "s.sqlite3")
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    return svc


def test_write_persists_verbatim_paragraphs(tmp_path):
    svc = _service(tmp_path)
    try:
        svc.write_text(
            "Alice keeps a rare blue-throated parrot named Kiwi in the attic aviary.",
            source_type="text",
        )
        rows = svc.store._paragraphs
        assert rows, "verbatim paragraph must persist"
        assert any(
            "blue-throated parrot" in r["raw_text"] for r in rows.values()
        )
        assert all(r["trust_tier"] == 4 for r in rows.values())
    finally:
        svc.stop()


def test_source_paragraphs_reference_resolves(tmp_path):
    svc = _service(tmp_path)
    try:
        svc.write_text(
            "Bob prefers decaf coffee in the evenings after dinner.",
            source_type="text",
        )
        paras = svc.store._paragraphs
        refs = [
            sp
            for f in {**svc.store._facts, **svc.store._preferences}.values()
            for sp in f.source_paragraphs
        ]
        assert refs, "typed node must reference its paragraph"
        assert all(sp in paras for sp in refs), (
            "source_paragraphs must resolve to persisted raw rows"
        )
    finally:
        svc.stop()


def test_retrieval_surfaces_raw_text(tmp_path):
    svc = _service(tmp_path)
    try:
        svc.write_text(
            "Alice keeps a rare blue-throated parrot named Kiwi in the attic aviary.",
            source_type="text",
        )
        paras = svc.store._paragraphs
        hits = svc.store.vector_search(
            "what exotic pet does Alice keep and where", top_k=6
        )
        para_hits = [h for h in hits if h.func_id in paras]
        assert para_hits, "raw paragraph must be retrievable"
        assert any("blue-throated parrot" in h.summary for h in para_hits)
    finally:
        svc.stop()


def test_fallback_fusion_keeps_extraction_ranks(tmp_path, monkeypatch):
    """Fallback mode: paragraphs must not displace extraction nodes.

    The mixed pool cost -15pp recall@8 (fidelity probe); the default
    fusion fills only leftover slots, so a pool with enough extraction
    hits shows no paragraphs inside the window.
    """
    monkeypatch.delenv("MEMPLEX_PARAGRAPH_FUSION", raising=False)
    svc = _service(tmp_path)
    try:
        for i in range(10):
            svc.write_text(f"Note {i}: routine household record number {i}.", source_type="text")
        paras = svc.store._paragraphs
        assert paras
        hits = svc.store.vector_search("routine household record", top_k=6)
        pool_hit_ids = {h.func_id for h in hits}
        assert len(hits) == 6, "extraction pool alone must fill the window"
        assert not (pool_hit_ids & set(paras)), (
            "fallback fusion must not let paragraphs crowd out extraction hits"
        )
    finally:
        svc.stop()


def test_raw_layer_survives_restart(tmp_path):
    svc = _service(tmp_path)
    svc.write_text("Carol adopted a grey cat named Misty last spring.", source_type="text")
    svc.stop()

    svc = _service(tmp_path)
    try:
        assert any(
            "grey cat named Misty" in r["raw_text"]
            for r in svc.store._paragraphs.values()
        ), "raw layer must reload from the durable pair"
    finally:
        svc.stop()


def test_duplicate_write_is_idempotent(tmp_path):
    text = "Dan trains for marathons on Sunday mornings."
    svc = _service(tmp_path)
    try:
        svc.write_text(text, source_type="text")
        n1 = len(svc.store._paragraphs)
        svc.write_text(text, source_type="text")
        assert len(svc.store._paragraphs) == n1, (
            "identical verbatim text must map to one content-addressed row"
        )
    finally:
        svc.stop()


def test_repeated_heading_keeps_both_sources_after_replay_and_restart(tmp_path):
    text = "Overview.\n\n**Cost:**\n\nOne price.\n\n**Cost:**\n\nAnother price."
    svc = _service(tmp_path)
    try:
        written = svc.write_text(text, source_type="text")
        heading, = (node for node in written.functions if node.name == "**Cost:**")
        assert len(set(heading.source_paragraphs)) == 2
        value, = heading.action or heading.trigger
        assert len(set(value.sources)) == 2
        assert len({node.id for node in written.graph.nodes}) == len(written.graph.nodes)
        replay = svc.write_text(text, source_type="text")
        assert [node.id for node in replay.functions] == [node.id for node in written.functions]
    finally:
        svc.stop()

    svc = _service(tmp_path)
    try:
        persisted = svc.store.get(heading.id)
        assert persisted.source_paragraphs == heading.source_paragraphs
        assert [svc.get(pid).raw_text for pid in persisted.source_paragraphs] == [
            "**Cost:**", "**Cost:**",
        ]
    finally:
        svc.stop()


def test_external_paragraphs_carry_low_tier(tmp_path):
    import os as _os

    _os.environ.pop("MEMPLEX_TRUST_PENALTY", None)
    svc = _service(tmp_path)
    try:
        svc.write_text(
            "Reader note: the user prefers rooibos tea over everything.",
            source_type="url",
        )
        tiers = {r["trust_tier"] for r in svc.store._paragraphs.values()}
        assert tiers == {2}, "url-sourced raw text must be external_web"
    finally:
        svc.stop()
