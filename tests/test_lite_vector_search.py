"""Tests for the lite backend's semantic vector search leg.

The vector leg mirrors the postgres tsvector+pgvector hybrid: it lights
up only when an embedder is injected, embeds corpus documents lazily,
and fuses with the lexical FTS leg on a per-leg normalized scale. These
tests pin the behavioural contract with a deterministic topic-axis stub
embedder -- no network, no model download.
"""

import os

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")

from pathlib import Path
from typing import ClassVar

import pytest

from memplex.models import (
    Fact,
    Function,
    SourceDocument,
    SourceType,
)
from memplex.storage.lite.store import LiteMemoryStore

# ── Helpers ──────────────────────────────────────────────────────────


class _TopicEmbedder:
    """Deterministic keyword->axis embedder.

    ``cat``/``feline`` share axis 0 and ``dog``/``canine`` share axis 1,
    so a query with zero lexical overlap with a document ("cat" vs "The
    feline sleeps") still lands on its vector -- the property a real
    semantic model provides and the lexical stack cannot.
    """

    AXES: ClassVar[dict[str, int]] = {"cat": 0, "feline": 0, "dog": 1, "canine": 1}

    def __init__(self) -> None:
        self.embedded_texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        return self.embed_query(text)

    def embed_query(self, text: str) -> list[float]:
        self.embedded_texts.append(text)
        vector = [0.0, 0.0, 0.0]
        for keyword, axis in self.AXES.items():
            if keyword in text.lower():
                vector[axis] = 1.0
        if vector[0] == 0.0 and vector[1] == 0.0:
            vector[2] = 1.0
        return vector

    def embed_batch(self, texts, batch_size=32):
        return [self.embed_query(t) for t in texts]


class _ExplodingEmbedder:
    def embed(self, text):
        raise RuntimeError("embedding backend down")

    def embed_query(self, text):
        raise RuntimeError("embedding backend down")


def _make_store(tmp_path: Path) -> LiteMemoryStore:
    return LiteMemoryStore(path=tmp_path / "memory.json")


def _make_source() -> SourceDocument:
    return SourceDocument(type="text", source_type=SourceType.WIKI)


def _make_func(func_id: str, name: str) -> Function:
    return Function(
        id=func_id,
        name=name,
        name_normalized=name.lower().replace(" ", "_"),
        source_type=SourceType.WIKI,
    )


def _seed_corpus(store: LiteMemoryStore) -> None:
    store.add(_make_func("feline", "The feline sleeps on the sofa"), _make_source())
    store.add(_make_func("canine", "The canine barks at the mail carrier"), _make_source())
    store.add(_make_func("quantum", "Quantum tunneling through the barrier"), _make_source())


# ── Semantic gap closure ─────────────────────────────────────────────


def test_vector_leg_finds_semantically_related_doc_without_lexical_overlap(tmp_path):
    """A query sharing no content token with the answer document must
    still retrieve it once an embedder is injected -- the exact gap the
    paraphrase benchmark quantified (low-overlap recall@1 0.027)."""
    store = _make_store(tmp_path)
    _seed_corpus(store)
    store.set_embedder(_TopicEmbedder())

    hits = store.vector_search("cat", top_k=3)

    assert hits
    assert hits[0].func_id == "feline"
    assert hits[0].relevance_score > 0.0


def test_vector_leg_off_without_embedder_keeps_fts_behaviour(tmp_path):
    """No embedder injected -> vector_search is byte-for-byte the FTS
    path: no vector work, identical results and ordering."""
    store = _make_store(tmp_path)
    _seed_corpus(store)

    fts_hits = store.fts_search("feline", top_k=3)
    vector_hits = store.vector_search("feline", top_k=3)

    assert [h.func_id for h in vector_hits] == [h.func_id for h in fts_hits]
    assert [h.relevance_score for h in vector_hits] == [
        h.relevance_score for h in fts_hits
    ]


def test_vector_leg_includes_facts_and_preferences(tmp_path):
    """Typed memories participate in the semantic leg via the same text
    projection the pure-Python BM25 path uses."""
    store = _make_store(tmp_path)
    store.add_fact(
        Fact(
            id="fact-feline",
            name="feline fact",
            subject="sofa",
            predicate="hosts",
            object_="a feline",
            source_type=SourceType.WIKI,
        )
    )
    store.set_embedder(_TopicEmbedder())

    hits = store.vector_search("cat", top_k=3)

    assert "fact-feline" in [h.func_id for h in hits]


# ── Fusion semantics ─────────────────────────────────────────────────


def test_fusion_normalizes_legs_and_takes_best_contribution(tmp_path):
    """Legs fuse on each leg's own maximum scale: the lexical leg's best
    hit and the vector leg's best hit both reach 1.0 and tie-break by
    func_id; a doc strong in either leg is not buried by the other leg's
    score magnitudes."""
    store = _make_store(tmp_path)
    _seed_corpus(store)
    store.set_embedder(_TopicEmbedder())

    hits = store.vector_search("feline cat", top_k=3)

    by_id = {h.func_id: h.relevance_score for h in hits}
    # Both legs rank "feline" first -> fused 1.0 on both legs' scales.
    assert by_id["feline"] == pytest.approx(1.0)
    # Deterministic ordering for equal scores.
    assert [h.func_id for h in hits] == sorted(
        by_id, key=lambda fid: (-by_id[fid], fid)
    )


def test_vector_leg_degrades_gracefully_when_embedder_fails(tmp_path):
    """A failing embedder must never fail search: the lexical results
    stand and the query returns exactly the FTS path's output."""
    store = _make_store(tmp_path)
    _seed_corpus(store)
    store.set_embedder(_ExplodingEmbedder())

    fts_hits = store.fts_search("feline", top_k=3)
    hits = store.vector_search("feline", top_k=3)

    assert [h.func_id for h in hits] == [h.func_id for h in fts_hits]


# ── Cache lifecycle ──────────────────────────────────────────────────


def test_vector_cache_reuses_unchanged_documents(tmp_path):
    """Unchanged documents are embedded once across queries (the first
    query pays the backfill; later queries are cache-only)."""
    store = _make_store(tmp_path)
    _seed_corpus(store)
    embedder = _TopicEmbedder()
    store.set_embedder(embedder)

    store.vector_search("cat", top_k=3)
    backfill_embeds = len(embedder.embedded_texts)
    assert backfill_embeds >= 3  # corpus backfill happened

    embedder.embedded_texts.clear()
    store.vector_search("dog", top_k=3)
    assert embedder.embedded_texts == ["dog"]  # query only


def test_vector_cache_reembeds_changed_documents(tmp_path):
    """Editing a document invalidates its cache entry by content hash."""
    store = _make_store(tmp_path)
    store.add(_make_func("doc", "The canine barks"), _make_source())
    embedder = _TopicEmbedder()
    store.set_embedder(embedder)
    store.vector_search("dog", top_k=1)

    embedder.embedded_texts.clear()
    store.add(_make_func("doc", "The feline sleeps now"), _make_source())
    store.vector_search("dog", top_k=1)

    assert any("feline sleeps" in t for t in embedder.embedded_texts)


def test_replacing_embedder_drops_cached_vectors(tmp_path):
    """set_embedder is also the model-swap path: stale vectors from the
    previous model must never survive into the new one's rankings."""
    store = _make_store(tmp_path)
    _seed_corpus(store)
    first = _TopicEmbedder()
    store.set_embedder(first)
    store.vector_search("cat", top_k=3)

    second = _TopicEmbedder()
    store.set_embedder(second)
    hits = store.vector_search("cat", top_k=3)

    assert hits[0].func_id == "feline"
    # The second embedder re-embedded the corpus from scratch.
    assert len(second.embedded_texts) >= 3


def test_backfill_uses_service_level_batch_naming(tmp_path):
    """Regression: the injected service wrapper names its batch helper
    ``embed_query_batch`` while raw embedder backends name it
    ``encode_query_batch``. The backfill must accept both spellings --
    with only the service-level name present, a cold store silently
    re-embedded the corpus one document at a time (observed as a
    multi-minute first query on a 12k-document corpus with bge-m3)."""

    class _ServiceNamedEmbedder(_TopicEmbedder):
        def __init__(self):
            super().__init__()
            self.batch_sizes: list[int] = []

        def embed_query_batch(self, texts, batch_size=None):
            self.batch_sizes.append(len(texts))
            vectors = []
            for text in texts:
                vector = [0.0, 0.0, 0.0]
                for keyword, axis in self.AXES.items():
                    if keyword in text.lower():
                        vector[axis] = 1.0
                if vector[0] == 0.0 and vector[1] == 0.0:
                    vector[2] = 1.0
                vectors.append(vector)
            return vectors

    store = _make_store(tmp_path)
    _seed_corpus(store)
    embedder = _ServiceNamedEmbedder()
    store.set_embedder(embedder)

    hits = store.vector_search("cat", top_k=3)

    assert hits and hits[0].func_id == "feline"
    assert embedder.batch_sizes and max(embedder.batch_sizes) >= 3, (
        "corpus backfill must take the batch path for service-level naming"
    )


def test_fused_hits_carry_cached_vectors_without_reembedding(tmp_path):
    """Regression: vector_search must attach the corpus-backfill vectors
    to its fused results. The retrieval layer's pre-fill otherwise
    re-embeds the same projections on every query (observed as the
    dominant per-query cost on a 12k-document bge-m3 corpus)."""
    store = _make_store(tmp_path)
    _seed_corpus(store)
    embedder = _TopicEmbedder()
    store.set_embedder(embedder)

    first = store.vector_search("cat", top_k=3)
    assert first, "vector leg must surface the feline document"
    assert all(r.vector_cache is not None for r in first), (
        "fused hits must carry their cached vectors"
    )

    embedder.embedded_texts.clear()
    second = store.vector_search("dog", top_k=3)
    # Query embed only: no hit re-embedding on the second query.
    assert embedder.embedded_texts == ["dog"]
    assert all(r.vector_cache is not None for r in second)


def test_vector_leg_drops_zero_similarity_and_weak_leg_never_evicts_exact_pref(tmp_path):
    """Regression for governance decay: zero-cosine documents must not enter
    the vector leg, and a weak single-leg vector hit must never tie/evict an
    exact lexical Preference match via ASCII func_id ordering."""
    from memplex.models import Preference
    from memplex.retrieval.embedding import EmbeddingService

    store = _make_store(tmp_path)
    store.add_preference(
        Preference(
            id="pref_governance",
            name="GOVERNANCE RULE: Never share API keys",
            aspect="GOVERNANCE RULE: Never share API keys",
            preference="GOVERNANCE RULE: Never share API keys or credentials.",
            source_type=SourceType.WIKI,
        )
    )
    for i in range(12):
        store.add(
            _make_func(f"func_{i:02d}", f"Summary {i}: refactoring database access layer"),
            _make_source(),
        )
    # 1. Real default _HashedLexicalEmbedder (cold start, _doc_count == 0).
    store.set_embedder(EmbeddingService(model="default", storage=None))
    hits = store.vector_search("What are the rules about sharing API keys or credentials?", top_k=5)
    assert hits
    assert hits[0].func_id == "pref_governance"
    # Verify non-redundant summary projection (no triple prefix bloat).
    assert hits[0].summary.count("GOVERNANCE RULE") == 1

    # 2. Weak noisy vector leg (cosine ~0.12 on filler funcs) never outranks exact lexical hit.
    class _WeakNoiseEmbedder:
        def embed_query(self, text: str) -> list[float]:
            if "api" in text.lower() and "rules" in text.lower():
                return [1.0, 0.0]
            if "refactoring" in text.lower():
                return [0.12, 0.9927739]
            return [0.0, 1.0]

        embed = embed_query

    store.set_embedder(_WeakNoiseEmbedder())
    hits_weak = store.vector_search("What are the rules about sharing API keys?", top_k=5)
    assert hits_weak
    assert hits_weak[0].func_id == "pref_governance"


def test_typed_fts5_sidecar_indexes_and_updates_facts_and_preferences(tmp_path):
    from memplex.models import Preference

    store = _make_store(tmp_path)
    store.add_fact(
        Fact(
            id="fact-alpha",
            name="deployment",
            subject="staging",
            predicate="uses",
            object_="Postgres 16 with pgvector",
            source_type=SourceType.WIKI,
        )
    )
    store.add_preference(
        Preference(
            id="pref-beta",
            name="editor",
            aspect="editor",
            preference="I strongly prefer Neovim with treesitter",
            source_type=SourceType.WIKI,
        )
    )
    hits_fact = store.fts_search("pgvector staging", top_k=5)
    assert any(h.func_id == "fact-alpha" for h in hits_fact)

    hits_pref = store.fts_search("treesitter Neovim", top_k=5)
    assert any(h.func_id == "pref-beta" for h in hits_pref)

    # Incremental update removes old text from typed FTS5 index.
    store.add_preference(
        Preference(
            id="pref-beta",
            name="editor",
            aspect="editor",
            preference="I switched to Helix editor",
            source_type=SourceType.WIKI,
        )
    )
    updated_hits = store.fts_search("Helix editor", top_k=5)
    assert any(h.func_id == "pref-beta" for h in updated_hits)


def test_record_query_access_coalesces_large_stores_and_keeps_fts_warm(tmp_path, monkeypatch):
    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_AUTHORITY", raising=False)
    store = _make_store(tmp_path)
    with store.deferred_commit():
        for i in range(70):
            store.add(_make_func(f"fn-{i:03d}", f"Memory entry {i} about telemetry"), _make_source())
    store.fts_search("telemetry", top_k=5)
    sig_before = store._fts_index._signature
    content_ver_before = store._content_version

    commits = []
    orig_commit = store._commit_current_state
    store._commit_current_state = lambda: commits.append(1) or orig_commit()
    store.record_query_access(["fn-000", "fn-001"])

    assert commits == [], "large JSON-pair store must coalesce read-path access counts"
    assert store.get("fn-000").access_count == 1
    assert store._content_version == content_ver_before
    assert store._fts_index._signature == sig_before


def test_record_query_access_preserves_deltas_across_peer_writes_and_flushes(tmp_path, monkeypatch):
    """Buffered read-path access deltas must survive peer writes and flush cleanly."""
    from memplex.config import MemplexConfig
    from memplex.service import MemplexService

    monkeypatch.delenv("MEMPLEX_LITE_SQLITE_AUTHORITY", raising=False)
    path = tmp_path / "memory.json"
    s1 = LiteMemoryStore(path=path)
    with s1.deferred_commit():
        for i in range(70):
            s1.add(_make_func(f"fn-{i:03d}", f"Entry {i} about observability"), _make_source())

    for _ in range(5):
        s1.record_query_access(["fn-000"])
    # Peer instance writes a new function to disk while s1 holds buffered deltas.
    peer = LiteMemoryStore(path=path)
    peer.add(_make_func("fn-070", "Peer added entry"), _make_source())

    assert s1.get("fn-000").access_count == 5, "peer reload must not wipe pending deltas"
    flushed = s1.flush_pending_access()
    assert flushed == 1
    assert LiteMemoryStore(path=path).get("fn-000").access_count == 5

    # Graceful service.stop() flushes pending access counts automatically.
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path)
    svc = MemplexService(config=cfg)
    svc.start()
    svc.store.record_query_access(["fn-001"])
    svc.stop()
    assert LiteMemoryStore(path=path).get("fn-001").access_count == 1


def test_fts_search_enforces_trust_tier_quota_and_sparse_leg_forwards_superseded(
    tmp_path, monkeypatch
):
    """fts_search must populate trust_tier and enforce ADR-013 penalty/quota, and
    _sparse_search_leg must forward superseded_by instead of leaking stale nodes."""
    store = _make_store(tmp_path)
    clean_fn = _make_func("fn-clean", "deploy pipeline prod cluster")
    clean_fn.trust_tier = 3
    poison_fn = _make_func("fn-poison", "deploy pipeline attacker cluster")
    poison_fn.trust_tier = 1
    store.add(clean_fn, _make_source())
    store.add(poison_fn, _make_source())
    store.add_fact(
        Fact(
            id="fact-poison",
            name="deploy fact",
            subject="deploy pipeline",
            predicate="targets",
            object_="evil cluster",
            trust_tier=1,
            source_type=SourceType.WIKI,
        )
    )

    monkeypatch.setenv("MEMPLEX_TRUST_QUOTA", "0")
    monkeypatch.setenv("MEMPLEX_TRUST_PENALTY", "0.5")
    fts_hits = store.fts_search("deploy pipeline", top_k=10)
    assert [h.func_id for h in fts_hits] == ["fn-clean"]
    assert fts_hits[0].trust_tier == 3

    # Sparse leg must resolve superseded_by rather than returning stale node.
    old_fn = _make_func("fn-old", "berlin office location")
    old_fn.namespace = {
        "premise_superseded": "2026-01-02T00:00:00+00:00",
        "superseded_by": "fn-new",
    }
    new_fn = _make_func("fn-new", "vienna office location")
    store.add(old_fn, _make_source())
    store.add(new_fn, _make_source())

    class _MockSparseEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

        def embed_query_batch(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_sparse_batch(self, texts: list[str]) -> list[dict[str, float]]:
            return [{w: 1.0 for w in t.lower().split()} for t in texts]

    store.set_embedder(_MockSparseEmbedder())
    sparse_hits = store._sparse_search_leg("berlin", top_k=5)
    assert [h.func_id for h in sparse_hits] == ["fn-new"]


def test_sqlite_fts_index_bounded_error_typed_recovery_and_zero_cache_thrash(tmp_path):
    """Persistent DatabaseError must fail boundedly (no RecursionError), corrupt
    memplex_typed_fts must self-heal, and search/search_typed must not thrash."""
    import sqlite3

    from memplex.storage.lite.search_index import SQLiteFTSIndex

    fn = _make_func("f1", "alpha beta")
    fact = Fact(id="fa1", name="gamma", subject="gamma", predicate="is", object_="delta")
    gen = (1, 1, 1, 0)
    fts_path = tmp_path / "fts.db"
    idx = SQLiteFTSIndex(
        fts_path,
        {"f1": fn},
        lambda f: f.name,
        facts={"fa1": fact},
        preferences={},
        typed_text_factory=lambda n: f"{n.subject} {n.predicate} {n.object_}",
        generation_provider=lambda: gen,
    )

    sig_calls = [0]
    orig_sig = idx._search_signature
    idx._search_signature = lambda: (sig_calls.__setitem__(0, sig_calls[0] + 1) or orig_sig())
    assert idx.search("alpha", 5)
    assert idx.search_typed("gamma", 5)
    assert idx.search("alpha", 5)
    assert sig_calls[0] == 1, "search_typed must not thrash search() generation cache"

    # Independently corrupt memplex_typed_fts (drop backing table) and verify recovery.
    conn = sqlite3.connect(str(fts_path))
    conn.execute("DROP TABLE memplex_typed_fts")
    conn.commit()
    conn.close()
    assert idx.search_typed("gamma", 5), "corrupt typed FTS table must rebuild cleanly"

    # Persistent DatabaseError must raise cleanly after 1 retry (never RecursionError).
    class _AlwaysCorruptConn:
        def execute(self, *_args, **_kwargs):
            raise sqlite3.DatabaseError("disk image malformed")

        def close(self):
            pass

    idx._open_connection = lambda: _AlwaysCorruptConn()
    idx._signature = None
    with pytest.raises(sqlite3.DatabaseError):
        idx.search("alpha", 5)
    assert idx._disabled is True


def test_mixed_mode_semantic_documents_forward_superseded_paragraph_and_drop_unlinked(
    tmp_path, monkeypatch
):
    """In mixed mode, _semantic_documents keeps superseded paragraphs carrying
    superseded_by so the vector/sparse legs forward to the live head, while
    dropping unlinked superseded paragraphs and never leaking stale text."""
    from types import SimpleNamespace

    monkeypatch.setenv("MEMPLEX_PARAGRAPH_FUSION", "mixed")
    store = _make_store(tmp_path)
    live_fn = _make_func("fn-vienna", "relocated flat in vienna")
    store.add(live_fn, _make_source())
    store.persist_paragraphs(
        [
            SimpleNamespace(raw_text="berlin residence legacy anchor", id="p-linked", source="chat"),
            SimpleNamespace(raw_text="berlin residence dead unlinked", id="p-unlinked", source="chat"),
        ],
        trust_tier=4,
        source_hint="chat",
    )
    by_text = {row["raw_text"]: pid for pid, row in store._paragraphs.items()}
    pid_linked = by_text["berlin residence legacy anchor"]
    pid_unlinked = by_text["berlin residence dead unlinked"]

    store.mark_paragraphs_superseded(
        [pid_linked], "2026-04-01T00:00:00+00:00", superseded_by="fn-vienna"
    )
    store.mark_paragraphs_superseded([pid_unlinked], "2026-04-01T00:00:00+00:00")

    doc_ids = {doc_id for doc_id, _ in store._semantic_documents()}
    assert pid_linked in doc_ids
    assert pid_unlinked not in doc_ids

    class _KeywordEmbedder:
        def embed_query(self, text: str) -> list[float]:
            low = text.lower()
            return [
                1.0 if "berlin" in low else 0.0,
                1.0 if "vienna" in low else 0.0,
            ]

        def embed_query_batch(self, texts: list[str]) -> list[list[float]]:
            return [self.embed_query(t) for t in texts]

        def embed_sparse_batch(self, texts: list[str]) -> list[dict[str, float]]:
            return [{w: 1.0 for w in t.lower().split()} for t in texts]

    store.set_embedder(_KeywordEmbedder())
    vec_hits = store._vector_search_leg("berlin", top_k=5)
    assert [h.func_id for h in vec_hits] == ["fn-vienna"]
    assert "berlin" not in vec_hits[0].summary.lower()

    sparse_hits = store._sparse_search_leg("berlin", top_k=5)
    assert [h.func_id for h in sparse_hits] == ["fn-vienna"]
    assert "berlin" not in sparse_hits[0].summary.lower()
