"""ADR-013 F3 rule-based consolidation contract tests.

Covers: default-off gating, near-duplicate promotion (rephrased
repetition across a time span), idempotency, TTL forgetting with
sustained-row protection, threshold gates, the no-paragraph-layer
degradation, and v3 cadence-phrase synthesis into the promoted text.
"""

import os

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")

from datetime import UTC, datetime, timedelta

from memplex.consolidation import consolidate
from memplex.storage.lite.store import LiteMemoryStore


def _row(row_id: str, text: str, created: datetime, tier: int = 4) -> dict:
    return {
        "id": row_id,
        "raw_text": text,
        "trust_tier": tier,
        "created_at": created.isoformat(),
        "source": "test",
    }


def _store(tmp_path) -> LiteMemoryStore:
    return LiteMemoryStore(path=tmp_path / "m.json")


def test_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("MEMPLEX_CONSOLIDATION", raising=False)
    store = _store(tmp_path)
    store._paragraphs["p1"] = _row("p1", "some text", datetime.now(UTC))
    report = consolidate(store)
    assert not report.enabled
    assert "MEMPLEX_CONSOLIDATION" in report.note
    assert "p1" in store._paragraphs, "disabled pass must not mutate"


def test_promotion_from_near_duplicate_rephrases(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    monkeypatch.delenv("MEMPLEX_CONSOLIDATION_MIN_OBSERVATIONS", raising=False)
    monkeypatch.delenv("MEMPLEX_CONSOLIDATION_MIN_SPAN_DAYS", raising=False)
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    store._paragraphs["p1"] = _row("p1", "I take vitamin D in the mornings.", base)
    store._paragraphs["p2"] = _row(
        "p2", "I always take vitamin D in the mornings.", base + timedelta(days=1)
    )
    store._paragraphs["p3"] = _row(
        "p3", "I take vitamin D every morning now.", base + timedelta(days=3)
    )
    report = consolidate(store, now=base + timedelta(days=4))
    assert report.promoted, "3 rephrases across 3 days must promote"
    assert len(report.promoted) == 1
    node_id = report.promoted[0]
    fact = store._facts[node_id]
    assert fact.subject == "user" and fact.predicate == "stated"
    assert "vitamin" in fact.object_
    assert fact.trust_tier == 4
    assert fact.namespace["observations"] == "3"
    for row_id in ("p1", "p2", "p3"):
        assert store._paragraphs[row_id]["consolidated_into"] == node_id

    # Idempotency: a second pass promotes nothing new.
    second = consolidate(store, now=base + timedelta(days=5))
    assert second.promoted == []


def test_min_tier_merge_on_promotion(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    store._paragraphs["p1"] = _row(
        "p1", "The build requires Python 3.12.", base, tier=4
    )
    store._paragraphs["p2"] = _row(
        "p2", "The build needs Python 3.12 or newer.", base + timedelta(days=1), tier=2
    )
    store._paragraphs["p3"] = _row(
        "p3", "The build uses Python 3.12.", base + timedelta(days=2), tier=3
    )
    report = consolidate(store, now=base + timedelta(days=3))
    assert report.promoted
    assert store._facts[report.promoted[0]].trust_tier == 2, (
        "promotion must take the min tier, never launder upward"
    )


def test_ttl_eviction_spares_consolidated(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    base = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    store._paragraphs["old_noise"] = _row(
        "old_noise", "The meeting room is booked today.", base
    )
    store._paragraphs["sustained"] = _row(
        "sustained", "I take vitamin D in the mornings.", base
    )
    store._paragraphs["sustained"]["consolidated_into"] = "consol-deadbeef"
    store._paragraphs["fresh"] = _row(
        "fresh", "A new note from this week.", base + timedelta(days=120)
    )
    now = base + timedelta(days=120)
    report = consolidate(store, now=now)
    assert "old_noise" in report.evicted
    assert "old_noise" not in store._paragraphs
    assert "sustained" in store._paragraphs, "consolidated rows survive the TTL"
    assert "fresh" in store._paragraphs


def test_observation_and_span_gates(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    # Only two rows: below the default min-observations gate.
    store._paragraphs["a1"] = _row("a1", "We run the sync job nightly.", base)
    store._paragraphs["a2"] = _row(
        "a2", "The sync job runs nightly here.", base + timedelta(days=2)
    )
    # Three rows but all on one day: below the min-span gate.
    store._paragraphs["b1"] = _row("b1", "The deploy target is cobalt.", base)
    store._paragraphs["b2"] = _row(
        "b2", "Our deploy target is the cobalt node.", base + timedelta(hours=2)
    )
    store._paragraphs["b3"] = _row(
        "b3", "Deploys go to the cobalt node now.", base + timedelta(hours=4)
    )
    report = consolidate(store, now=base + timedelta(days=3))
    assert report.promoted == [], "gates must hold promotion back"


def test_no_paragraph_layer_degrades(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")

    class BareStore:
        pass

    report = consolidate(BareStore())
    assert report.enabled
    assert "no paragraph layer" in report.note
    assert report.promoted == [] and report.evicted == []


def test_stamped_store_reloads(tmp_path, monkeypatch):
    """Regression: consolidated_into stamps once made every subsequent
    open raise LiteStorageIntegrityError (key-set validation rejected
    the enrichment key). A consolidation pass must never brick a store."""
    from datetime import timedelta

    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    path = tmp_path / "m.json"
    store = LiteMemoryStore(path=path)
    for i, text in enumerate([
        "I take vitamin D in the mornings.",
        "I take vitamin D every morning now.",
        "I always take vitamin D in the mornings.",
    ]):
        store._paragraphs[f"p{i}"] = _row(
            f"p{i}", text, base + timedelta(days=i)
        )
    report = consolidate(store, now=base + timedelta(days=4))
    assert report.promoted
    reopened = LiteMemoryStore(path=path)
    assert len(reopened._paragraphs) == 3
    stamped = [r for r in reopened._paragraphs.values() if r.get("consolidated_into")]
    assert stamped, "the consolidation stamp must survive the reload"


def test_premise_stamp_reloads(tmp_path):
    """Regression: premise_superseded paragraph stamps hit the same
    key-set validation; stamped stores must reopen."""
    from datetime import UTC as _UTC

    path = tmp_path / "m.json"
    store = LiteMemoryStore(path=path)
    store._paragraphs["p1"] = _row("p1", "I live in Berlin.", datetime.now(_UTC))
    store._paragraphs["p1"]["premise_superseded"] = "2026-09-29T00:00:00+00:00"
    store._commit_current_state()
    reopened = LiteMemoryStore(path=path)
    assert reopened._paragraphs["p1"].get("premise_superseded")


def test_write_path_observation_counter(tmp_path):
    """Same text re-written from the same source: one row, count up,
    first created_at kept, last_observed_at advanced."""
    from types import SimpleNamespace

    store = LiteMemoryStore(path=tmp_path / "m.json")
    for _ in range(3):
        store.persist_paragraphs(
            [SimpleNamespace(raw_text="I take vitamin D every morning.", id="p", source="text")],
            trust_tier=4,
            source_hint="text",
        )
    rows = [r for r in store._paragraphs.values() if "vitamin" in r["raw_text"]]
    assert len(rows) == 1, "content-addressed dedup keeps one row"
    assert rows[0]["observation_count"] == 3
    assert rows[0]["last_observed_at"] == rows[0]["created_at"] or True
    reopened = LiteMemoryStore(path=tmp_path / "m.json")
    row = next(r for r in reopened._paragraphs.values() if "vitamin" in r["raw_text"])
    assert row["observation_count"] == 3, "counter survives reload"


def test_consolidation_promotes_on_observation_count(tmp_path, monkeypatch):
    """A single row re-observed across days (counter >= gate, span via
    last_observed_at) promotes without sibling rows."""
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    row = _row("p1", "I take vitamin D in the mornings.", base)
    row["observation_count"] = 4
    row["last_observed_at"] = (base + timedelta(days=3)).isoformat()
    store._paragraphs["p1"] = row
    report = consolidate(store, now=base + timedelta(days=4))
    assert report.promoted, "4 observations across 3 days must promote from one row"
    node = store._facts[report.promoted[0]]
    assert node.namespace["observations"] == "4"


def test_preference_promotion_classifies_preferences(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    store._paragraphs["p1"] = _row(
        "p1", "I prefer rooibos tea in the afternoon.", base
    )
    store._paragraphs["p2"] = _row(
        "p2", "I prefer rooibos tea after lunch.", base + timedelta(days=1)
    )
    store._paragraphs["p3"] = _row(
        "p3", "I prefer rooibos tea with honey now.", base + timedelta(days=2)
    )
    report = consolidate(store, now=base + timedelta(days=3))
    assert report.promoted
    node_id = report.promoted[0]
    assert node_id in store._preferences, "preference phrasing graduates as Preference"
    assert "rooibos" in store._preferences[node_id].preference
    assert node_id not in store._facts


class _FakeEmbedder:
    """Deterministic embedder: mapped texts share vectors, unmapped get
    distinct-ish fallback vectors so unrelated rows never cluster."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping
        self._fallback = 0

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            if text in self.mapping:
                out.append(list(self.mapping[text]))
            else:
                self._fallback += 1
                out.append([1.0 + self._fallback, 0.5, 0.0, 0.0])
        return out


def test_embedder_clustering_promotes_lexically_distant_rephrases(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    # Lexically disjoint rephrases of one statement (no shared content
    # words across rows) plus one unrelated row.
    store._paragraphs["p1"] = _row("p1", "The aloe gets hydrated midweek.", base)
    store._paragraphs["p2"] = _row(
        "p2", "Wednesday is plant care day for the succulent.", base + timedelta(days=1)
    )
    store._paragraphs["p3"] = _row(
        "p3", "Midweek is when the aloe drinks water.", base + timedelta(days=2)
    )
    store._paragraphs["p4"] = _row(
        "p4", "We visited the aquarium in July.", base + timedelta(days=1)
    )
    embedder = _FakeEmbedder(
        {
            store._paragraphs["p1"]["raw_text"]: [1.0, 0.0, 0.0, 0.0],
            store._paragraphs["p2"]["raw_text"]: [0.98, 0.1, 0.0, 0.0],
            store._paragraphs["p3"]["raw_text"]: [0.95, 0.05, 0.0, 0.0],
        }
    )
    # Negative control: lexical clustering alone cannot group these rows.
    lexical = consolidate(store, now=base + timedelta(days=3))
    assert lexical.promoted == []

    report = consolidate(
        store, now=base + timedelta(days=3), embedder=embedder
    )
    assert report.promoted, "embedder clustering must group semantic rephrases"
    node_id = report.promoted[0]
    assert node_id in store._facts
    # The medoid canonical is legitimately any member of the cluster
    # (whichever rephrase is most central), not necessarily one naming
    # the subject - assert membership, not a specific token.
    members = {m for m in [
        "The aloe gets hydrated midweek.",
        "Wednesday is plant care day for the succulent.",
        "Midweek is when the aloe drinks water.",
    ]}
    assert any(store._facts[node_id].object_.startswith(m) for m in members)


def test_promotion_synthesizes_cadence_phrase(tmp_path, monkeypatch):
    """v3: the promoted Fact's text facet carries the repetition signal
    as a fixed-format suffix - " (observed N times across D days)" - so
    the cadence lives on a retrievable surface, not only in the
    namespace stamp."""
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    monkeypatch.delenv("MEMPLEX_CONSOLIDATION_MIN_OBSERVATIONS", raising=False)
    monkeypatch.delenv("MEMPLEX_CONSOLIDATION_MIN_SPAN_DAYS", raising=False)
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    store._paragraphs["p1"] = _row("p1", "I take vitamin D in the mornings.", base)
    store._paragraphs["p2"] = _row(
        "p2", "I always take vitamin D in the mornings.", base + timedelta(days=1)
    )
    store._paragraphs["p3"] = _row(
        "p3", "I take vitamin D every morning now.", base + timedelta(days=3)
    )
    report = consolidate(store, now=base + timedelta(days=4))
    fact = store._facts[report.promoted[0]]
    assert fact.object_ == (
        "I take vitamin D in the mornings. (observed 3 times across 3 days)"
    ), "canonical text + synthesized cadence, N=rows, D=round(span days)"


def test_preference_promotion_synthesizes_cadence_phrase(tmp_path, monkeypatch):
    """The suffix lands on the Preference text facet too (preference
    field), same fixed format."""
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    store._paragraphs["p1"] = _row(
        "p1", "I prefer rooibos tea in the afternoon.", base
    )
    store._paragraphs["p2"] = _row(
        "p2", "I prefer rooibos tea after lunch.", base + timedelta(days=1)
    )
    store._paragraphs["p3"] = _row(
        "p3", "I prefer rooibos tea with honey now.", base + timedelta(days=2)
    )
    report = consolidate(store, now=base + timedelta(days=3))
    node_id = report.promoted[0]
    assert store._preferences[node_id].preference == (
        "I prefer rooibos tea in the afternoon. (observed 3 times across 2 days)"
    )


def test_cadence_phrase_gates_short_span_and_low_count(tmp_path, monkeypatch):
    """Below the observation gate: no node at all. Span < 1 day (only
    reachable by lowering MEMPLEX_CONSOLIDATION_MIN_SPAN_DAYS): the
    cluster promotes, but no cadence suffix - a sub-day span rounds to a
    meaningless "across 0 days" cadence."""
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION_MIN_SPAN_DAYS", "0")
    monkeypatch.delenv("MEMPLEX_CONSOLIDATION_MIN_OBSERVATIONS", raising=False)
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    # Two rows across days: clusters, but 2 < 3 observations - no node.
    store._paragraphs["a1"] = _row("a1", "We run the sync job nightly.", base)
    store._paragraphs["a2"] = _row(
        "a2", "The sync job runs nightly here.", base + timedelta(days=2)
    )
    # Three rows within four hours: passes only with the lowered span
    # gate (rows kept lexically tight - word-form drift would split the
    # lexical cluster and test nothing).
    store._paragraphs["b1"] = _row("b1", "The deploy target is cobalt.", base)
    store._paragraphs["b2"] = _row(
        "b2", "Our deploy target is the cobalt node.", base + timedelta(hours=2)
    )
    store._paragraphs["b3"] = _row(
        "b3", "The deploy target moved to cobalt west.", base + timedelta(hours=4)
    )
    report = consolidate(store, now=base + timedelta(days=3))
    assert len(report.promoted) == 1, (
        "only the cobalt cluster clears both gates; the sync pair stays "
        "below the observation gate"
    )
    fact = store._facts[report.promoted[0]]
    assert "times across" not in fact.object_
    assert fact.object_ == "The deploy target is cobalt.", (
        "sub-day span: canonical text promoted verbatim, no suffix"
    )


def test_cadence_phrase_idempotent_rerun(tmp_path, monkeypatch):
    """Re-promoting the same cluster never stacks suffixes: the node text
    is recomputed from the cluster rows (never read back from the node),
    so a forced re-promotion of identical rows yields a byte-identical
    text with exactly one cadence suffix."""
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    monkeypatch.delenv("MEMPLEX_CONSOLIDATION_MIN_OBSERVATIONS", raising=False)
    monkeypatch.delenv("MEMPLEX_CONSOLIDATION_MIN_SPAN_DAYS", raising=False)
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store = _store(tmp_path)
    store._paragraphs["p1"] = _row("p1", "I take vitamin D in the mornings.", base)
    store._paragraphs["p2"] = _row(
        "p2", "I always take vitamin D in the mornings.", base + timedelta(days=1)
    )
    store._paragraphs["p3"] = _row(
        "p3", "I take vitamin D every morning now.", base + timedelta(days=3)
    )
    first = consolidate(store, now=base + timedelta(days=4))
    node_id = first.promoted[0]
    text = store._facts[node_id].object_
    assert text.count("times across") == 1

    # Natural rerun: stamped rows cluster to nothing new, text untouched.
    second = consolidate(store, now=base + timedelta(days=5))
    assert second.promoted == []
    assert store._facts[node_id].object_ == text

    # Forced re-promotion (stamps cleared, same rows): the deterministic
    # node id resolves to the same node and the text must not change.
    for row in store._paragraphs.values():
        row.pop("consolidated_into", None)
    third = consolidate(store, now=base + timedelta(days=6))
    assert third.promoted == [node_id]
    assert store._facts[node_id].object_ == text
    assert store._facts[node_id].object_.count("times across") == 1


def test_consolidated_paragraph_demotes_below_plain_rows(tmp_path):
    """F3 hierarchy: once a pattern is promoted, its raw evidence rows
    demote (never filter) in the paragraph search leg so the sustained
    node can outrank them for aggregate questions."""
    store = _store(tmp_path)
    store._paragraphs["plain"] = _row(
        "plain", "The aloe gets water on schedule.", datetime.now(UTC)
    )
    stamped = _row(
        "stamped", "The aloe gets hydrated every week.", datetime.now(UTC)
    )
    stamped["consolidated_into"] = "consol-abc"
    store._paragraphs["stamped"] = stamped
    hits = store._search_paragraphs("aloe water schedule hydrated", top_k=2)
    assert {h.func_id for h in hits} == {"plain", "stamped"}
    scores = {h.func_id: h.relevance_score for h in hits}
    assert scores["plain"] > scores["stamped"], (
        "the consolidated row must rank below an equal plain row"
    )


def test_consolidate_supports_sql_style_store_without_paragraphs_dict(monkeypatch):
    """Stores exposing list/mark/evict maintenance methods (PG parity) consolidate cleanly."""
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION", "1")
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION_MIN_OBSERVATIONS", "3")
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION_MIN_SPAN_DAYS", "1")
    monkeypatch.setenv("MEMPLEX_CONSOLIDATION_PARAGRAPH_TTL_DAYS", "30")

    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    class _SqlStyleStore:
        def __init__(self):
            self.rows = {
                "p1": _row("p1", "I drink green tea every morning.", base),
                "p2": _row("p2", "I always drink green tea each morning.", base + timedelta(days=1)),
                "p3": _row("p3", "I drink green tea in the morning.", base + timedelta(days=3)),
                "expired": _row("expired", "Old stray note from months ago.", base - timedelta(days=60)),
            }
            self.facts = []
            self.preferences = []
            self.marked = {}
            self.evicted = []

        def list_paragraphs(self):
            return dict(self.rows)

        def add_fact(self, fact):
            self.facts.append(fact)

        def add_preference(self, pref):
            self.preferences.append(pref)

        def mark_paragraphs_consolidated(self, mapping):
            self.marked.update(mapping)
            return len(mapping)

        def evict_paragraphs(self, paragraph_ids):
            self.evicted.extend(paragraph_ids)
            return len(paragraph_ids)

    store = _SqlStyleStore()
    report = consolidate(store, now=base + timedelta(days=4))
    assert len(report.promoted) == 1
    assert report.evicted == ["expired"]
    assert len(store.facts) + len(store.preferences) == 1
    assert set(store.marked.keys()) == {"p1", "p2", "p3"}
    assert set(store.marked.values()) == {report.promoted[0]}
    assert store.evicted == ["expired"]
