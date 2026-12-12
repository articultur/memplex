"""Unit and persistence tests for ADR-013 B1 premise resolution."""

from __future__ import annotations

from types import SimpleNamespace

from memplex.models import Fact, FieldValue, Function, Preference
from memplex.premise_resolution import _node_text, _same_topic, resolve_premises
from memplex.storage.lite.store import LiteMemoryStore


def test_node_text_renders_rich_fields_per_type():
    fact = Fact(
        id="f1",
        name="residence",
        subject="user",
        predicate="lives_in",
        object_="Berlin",
    )
    pref = Preference(
        id="p1",
        name="editor pref",
        aspect="editor",
        preference="neovim",
    )
    fn = Function(
        id="fn1",
        name="deploy",
        trigger=[
            FieldValue(desc="push to release branch", status="active"),
            FieldValue(desc="obsolete trigger", status="deprecated"),
        ],
        action=[FieldValue(desc="run blue-green rollout", status="active")],
    )

    assert _node_text(fact) == "residence user lives_in Berlin"
    assert _node_text(pref) == "editor pref editor neovim"
    fn_text = _node_text(fn)
    assert "deploy" in fn_text
    assert "push to release branch" in fn_text
    assert "run blue-green rollout" in fn_text
    assert "obsolete trigger" not in fn_text


def test_same_topic_filters_stopwords_so_unrelated_pronoun_pairs_skip_llm(tmp_path):
    store = LiteMemoryStore(path=tmp_path / "m.json")
    tea = Fact(
        id="f-tea",
        name="",
        subject="I",
        predicate="like",
        object_="tea",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    vim = Fact(
        id="f-vim",
        name="",
        subject="I",
        predicate="use",
        object_="vim",
        updated_at="2026-02-01T00:00:00+00:00",
    )
    store.add_fact(tea)
    store.add_fact(vim)

    assert _same_topic(tea, vim) is False

    calls: list[str] = []
    stamped = resolve_premises(store, lambda p: (calls.append(p), "NO")[1])
    assert stamped == 0
    assert calls == []

    vim2 = Fact(
        id="f-vim-new",
        name="",
        subject="I",
        predicate="use",
        object_="neovim",
        updated_at="2026-03-01T00:00:00+00:00",
    )
    assert _same_topic(vim, vim2) is True

    # Implicit paraphrase updates without identical lexical tokens should pass
    # via semantic facets, while tea vs vim stays disjoint.
    berlin = Fact(
        id="f-city-old",
        name="",
        subject="I",
        predicate="live",
        object_="Berlin",
        updated_at="2026-02-01T00:00:00+00:00",
    )
    vienna = Fact(
        id="f-city-new",
        name="",
        subject="I",
        predicate="moved to",
        object_="a flat in Vienna",
        updated_at="2026-03-01T00:00:00+00:00",
    )
    assert _same_topic(berlin, vienna) is True

    pixel = Fact(
        id="f-phone-old",
        name="",
        subject="my phone",
        predicate="is",
        object_="Pixel 8",
        updated_at="2026-02-01T00:00:00+00:00",
    )
    iphone = Fact(
        id="f-phone-new",
        name="",
        subject="I",
        predicate="switched to",
        object_="an iPhone 16",
        updated_at="2026-03-01T00:00:00+00:00",
    )
    assert _same_topic(pixel, iphone) is True

    zed = Fact(
        id="f-zed-new",
        name="",
        subject="I",
        predicate="switched to",
        object_="Zed editor",
        updated_at="2026-03-01T00:00:00+00:00",
    )
    assert _same_topic(vim2, zed) is True
    assert _same_topic(tea, zed) is False


def test_resolve_premises_persists_across_reload_for_all_types_and_paragraphs(tmp_path):
    path = tmp_path / "mem.json"
    store = LiteMemoryStore(path=path)

    fn_old_para = SimpleNamespace(raw_text="Previously deployed on Heroku.", id="p-old", source="chat")
    store.persist_paragraphs([fn_old_para], trust_tier=4, source_hint="chat")
    para_id = next(iter(store._paragraphs))

    old_fn = Function(
        id="fn-old",
        name="deploy stack heroku",
        trigger=[FieldValue(desc="deploy app to heroku", status="active")],
        source_paragraphs=[para_id],
        updated_at="2026-01-01T00:00:00+00:00",
    )
    new_fn = Function(
        id="fn-new",
        name="deploy stack fly",
        trigger=[FieldValue(desc="deploy app to fly", status="active")],
        updated_at="2026-02-01T00:00:00+00:00",
    )
    store.add(old_fn, None)
    store.add(new_fn, None)

    old_fact = Fact(
        id="fact-old",
        name="office location",
        subject="alice",
        predicate="works_in",
        object_="London",
        source_paragraphs=[para_id],
        updated_at="2026-01-02T00:00:00+00:00",
    )
    new_fact = Fact(
        id="fact-new",
        name="office location",
        subject="alice",
        predicate="works_in",
        object_="Tokyo",
        updated_at="2026-02-02T00:00:00+00:00",
    )
    store.add_fact(old_fact)
    store.add_fact(new_fact)

    old_pref = Preference(
        id="pref-old",
        name="drink choice",
        aspect="beverage",
        preference="coffee",
        updated_at="2026-01-03T00:00:00+00:00",
    )
    new_pref = Preference(
        id="pref-new",
        name="drink choice",
        aspect="beverage",
        preference="matcha",
        updated_at="2026-02-03T00:00:00+00:00",
    )
    store.add_preference(old_pref)
    store.add_preference(new_pref)

    stamped = resolve_premises(store, lambda _prompt: "YES")
    assert stamped == 3

    reloaded = LiteMemoryStore(path=path)
    assert reloaded.get("fn-old").namespace.get("premise_superseded")
    assert reloaded.get_fact("fact-old").namespace.get("premise_superseded")
    assert reloaded.get_preference("pref-old").namespace.get("premise_superseded")
    assert reloaded._paragraphs[para_id].get("premise_superseded")
    assert not reloaded.get("fn-new").namespace.get("premise_superseded")
    assert not reloaded.get_fact("fact-new").namespace.get("premise_superseded")
    assert not reloaded.get_preference("pref-new").namespace.get("premise_superseded")
    # Forward supersession pointers persist across reload on nodes and paragraphs.
    assert reloaded.get("fn-old").namespace.get("superseded_by") == "fn-new"
    assert reloaded.get_fact("fact-old").namespace.get("superseded_by") == "fact-new"
    assert reloaded.get_preference("pref-old").namespace.get("superseded_by") == "pref-new"
    assert reloaded._paragraphs[para_id].get("superseded_by") in {"fn-new", "fact-new"}


def test_superseded_by_forwards_queries_to_live_head_and_guards_cycles(tmp_path):
    store = LiteMemoryStore(path=tmp_path / "forward.json")
    old_fn = Function(
        id="fn-old",
        name="I train at IronGym on Elm Street",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    new_fn = Function(
        id="fn-new",
        name="First session at Harbor Fitness with the new membership",
        updated_at="2026-02-01T00:00:00+00:00",
    )
    store.add(old_fn, None)
    store.add(new_fn, None)

    assert resolve_premises(store, lambda _p: "YES") == 1
    # Querying the old anchor forwards cleanly to the live replacement node.
    hits = store.vector_search("IronGym Elm Street", top_k=5)
    ids = [h.func_id for h in hits]
    assert "fn-new" in ids
    assert "fn-old" not in ids

    # Cyclic superseded_by chains fail closed without infinite loop.
    cyc_a = Function(
        id="cyc-a",
        name="cyclic anchor alpha",
        namespace={"premise_superseded": "2026-03-01", "superseded_by": "cyc-b"},
    )
    cyc_b = Function(
        id="cyc-b",
        name="cyclic anchor beta",
        namespace={"premise_superseded": "2026-03-01", "superseded_by": "cyc-a"},
    )
    store.add(cyc_a, None)
    store.add(cyc_b, None)
    cyc_hits = store.vector_search("cyclic anchor alpha", top_k=5)
    assert "cyc-a" not in [h.func_id for h in cyc_hits]
    assert "cyc-b" not in [h.func_id for h in cyc_hits]


def test_state_transition_fallback_resolves_zero_overlap_updates(tmp_path):
    store = LiteMemoryStore(path=tmp_path / "trans.json")
    old_fn = Function(
        id="tool-old",
        name="I use AcmeTool for all telemetry",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    new_fn = Function(
        id="tool-new",
        name="Fully switched over to NovaTool this month",
        updated_at="2026-02-01T00:00:00+00:00",
    )
    store.add(old_fn, None)
    store.add(new_fn, None)

    calls: list[str] = []
    stamped = resolve_premises(store, lambda prompt: (calls.append(prompt), "YES")[1])
    assert stamped == 1
    assert len(calls) == 1
    assert store.get("tool-old").namespace.get("superseded_by") == "tool-new"


def test_resolve_premises_multihop_chain_skips_already_superseded_and_normalizes_iso(tmp_path):
    """In an A < B < C chain, once C supersedes B and A, already-superseded B
    must not waste LLM calls or overwrite A's superseded_by pointer."""
    store = LiteMemoryStore(path=tmp_path / "chain.json")
    fa = Fact(
        id="fa",
        name="live Berlin",
        subject="I",
        predicate="live",
        object_="Berlin",
        updated_at="2026-01-01T00:00:00Z",
    )
    fb = Fact(
        id="fb",
        name="live Munich",
        subject="I",
        predicate="live",
        object_="Munich",
        updated_at="2026-02-01T00:00:00+00:00",
    )
    fc = Fact(
        id="fc",
        name="live Vienna",
        subject="I",
        predicate="live",
        object_="Vienna",
        updated_at="2026-03-01T00:00:00Z",
    )
    store.add_fact(fa)
    store.add_fact(fb)
    store.add_fact(fc)

    calls: list[str] = []
    stamped = resolve_premises(store, lambda prompt: (calls.append(prompt), "YES")[1])
    assert stamped == 2
    assert len(calls) == 2
    assert store.get_fact("fa").namespace.get("superseded_by") == "fc"
    assert store.get_fact("fb").namespace.get("superseded_by") == "fc"
    assert not store.get_fact("fc").namespace.get("premise_superseded")


def test_superseded_paragraph_redirects_and_never_leaks_across_fusion_modes(
    tmp_path, monkeypatch
):
    """Regression: superseded paragraphs carrying ``superseded_by`` must forward
    to the live head and never leak stale verbatim text in any fusion mode."""
    from memplex.config import load_config
    from memplex.service import MemplexService

    for mode in ("fallback", "mixed", "primary"):
        monkeypatch.setenv("MEMPLEX_PARAGRAPH_FUSION", mode)
        cfg = load_config()
        cfg.storage.backend = "lite"
        cfg.storage.path = str(tmp_path / f"{mode}.sqlite3")
        cfg.llm.query_enhancement = False
        svc = MemplexService(config=cfg)
        svc.start()
        try:
            svc.write_text("I live in Berlin with my two cats.", source_type="text")
            svc.write_text(
                "The moving boxes finally arrived at our new flat in Vienna.",
                source_type="text",
            )
            assert resolve_premises(svc.store, lambda _p: "YES") == 1

            query_res = svc.query("Where do I live?", top_k=8, orchestrated=True, explain=False)
            summaries = [r.summary for r in query_res.results]
            ids = [r.func_id for r in query_res.results]
            assert len(ids) == len(set(ids)), f"duplicate func_ids in {mode} mode"
            joined = "\n".join(summaries)
            assert "Vienna" in joined, f"missing live head in {mode} mode"
            assert "Berlin" not in joined, f"stale paragraph leaked in {mode} mode"

            direct_hits = svc.store.vector_search("Where do I live?", top_k=8)
            direct_ids = [h.func_id for h in direct_hits]
            assert len(direct_ids) == len(set(direct_ids))
            assert "Berlin" not in "\n".join(h.summary for h in direct_hits)
            assert "Vienna" in "\n".join(h.summary for h in direct_hits)
        finally:
            svc.stop()


def test_superseded_paragraph_dead_or_cyclic_pointer_drops_without_starving_live(
    tmp_path, monkeypatch
):
    """Superseded paragraphs with broken/cyclic pointers must drop fail-closed
    and never starve a live sibling paragraph even at top_k=1."""
    store = LiteMemoryStore(path=tmp_path / "para-cycles.json")
    store.persist_paragraphs(
        [
            SimpleNamespace(raw_text="I live in Berlin apartment alpha", id="p-dead", source="chat"),
            SimpleNamespace(raw_text="I live in Berlin apartment cycle1", id="p-c1", source="chat"),
            SimpleNamespace(raw_text="I live in Berlin apartment cycle2", id="p-c2", source="chat"),
            SimpleNamespace(raw_text="I live in Vienna live flat", id="p-live", source="chat"),
        ],
        trust_tier=4,
        source_hint="chat",
    )
    by_text = {row["raw_text"]: pid for pid, row in store._paragraphs.items()}
    pid_dead = by_text["I live in Berlin apartment alpha"]
    pid_c1 = by_text["I live in Berlin apartment cycle1"]
    pid_c2 = by_text["I live in Berlin apartment cycle2"]
    pid_live = by_text["I live in Vienna live flat"]

    store.mark_paragraphs_superseded(
        [pid_dead], "2026-04-01T00:00:00+00:00", superseded_by="nonexistent-node"
    )
    store.mark_paragraphs_superseded(
        [pid_c1], "2026-04-01T00:00:00+00:00", superseded_by=pid_c2
    )
    store.mark_paragraphs_superseded(
        [pid_c2], "2026-04-01T00:00:00+00:00", superseded_by=pid_c1
    )

    for mode in ("fallback", "mixed", "primary"):
        monkeypatch.setenv("MEMPLEX_PARAGRAPH_FUSION", mode)
        para_hits = store._search_paragraphs("I live in apartment", top_k=1)
        assert [h.func_id for h in para_hits] == [pid_live]
        assert "Berlin" not in para_hits[0].summary
        for hit in store.vector_search("I live in Berlin apartment", top_k=5):
            assert hit.func_id not in {pid_dead, pid_c1, pid_c2}
            assert "Berlin" not in hit.summary


def test_superseded_head_rejects_historical_paragraph_and_invalidated_fact(tmp_path):
    """Lite _resolve_superseded_head must match PG parity: never forward into
    a historical source paragraph or an invalidated Fact."""
    store = LiteMemoryStore(path=tmp_path / "hist-redirect.json")
    store.persist_paragraphs(
        [
            SimpleNamespace(raw_text="I live in Berlin old", id="p1", source="chat"),
            SimpleNamespace(raw_text="I live in Munich historical", id="p2", source="chat"),
        ],
        trust_tier=4,
        source_hint="chat",
    )
    by_text = {row["raw_text"]: pid for pid, row in store._paragraphs.items()}
    pid_old = by_text["I live in Berlin old"]
    pid_hist = by_text["I live in Munich historical"]

    store.add_fact(
        Fact(
            id="f-hist",
            subject="I",
            predicate="live",
            object_="Munich",
            invalid_at="2026-03-01T00:00:00+00:00",
            source_paragraphs=[pid_hist],
        )
    )
    store.mark_paragraphs_superseded(
        [pid_old], "2026-02-01T00:00:00+00:00", superseded_by=pid_hist
    )
    assert store._search_paragraphs("I live in Berlin", top_k=5) == []

    # Superseded Fact pointing to a bi-temporally invalidated Fact also drops fail-closed.
    store.add_fact(
        Fact(
            id="f-stale",
            subject="I",
            predicate="work",
            object_="OldCorp",
            namespace={
                "premise_superseded": "2026-02-01T00:00:00+00:00",
                "superseded_by": "f-hist",
            },
        )
    )
    assert all(
        h.func_id not in {"f-stale", "f-hist"}
        for h in store.vector_search("OldCorp", top_k=5)
    )


def test_lite_search_paragraphs_resorts_consolidated_and_legs_never_starve_at_top_k_1(
    tmp_path, monkeypatch
):
    """Consolidated demotion must re-sort before top_k slicing, dead superseded
    nodes must not starve FTS/vector legs at top_k=1, and primary mode must
    support semantic-only paragraph recall."""
    store = LiteMemoryStore(path=tmp_path / "starve.json")
    store.persist_paragraphs(
        [
            SimpleNamespace(
                raw_text="espresso grinder burr espresso grinder burr",
                id="p-con",
                source="chat",
            ),
            SimpleNamespace(
                raw_text="espresso grinder burr setting",
                id="p-live",
                source="chat",
            ),
        ],
        trust_tier=4,
        source_hint="chat",
    )
    by_text = {row["raw_text"]: pid for pid, row in store._paragraphs.items()}
    pid_con = by_text["espresso grinder burr espresso grinder burr"]
    pid_live = by_text["espresso grinder burr setting"]
    store.mark_paragraphs_consolidated({pid_con: "consol-1"})

    hits_top1 = store._search_paragraphs("espresso grinder burr", top_k=1)
    assert [h.func_id for h in hits_top1] == [pid_live]

    # Dead superseded Functions must not starve live Functions in FTS5 or vector leg.
    store.add(
        Function(
            id="sup-1",
            name="quantum rocket engine alpha",
            namespace={"premise_superseded": "2026-01-01", "superseded_by": "missing-1"},
        ),
        None,
    )
    store.add(
        Function(
            id="sup-2",
            name="quantum rocket engine beta",
            namespace={"premise_superseded": "2026-01-01", "superseded_by": "missing-2"},
        ),
        None,
    )
    store.add(Function(id="live-fn", name="quantum rocket", namespace={}), None)
    fts_hits = store.vector_search("quantum rocket engine", top_k=1)
    assert [h.func_id for h in fts_hits] == ["live-fn"]

    class _SemEmbedder:
        def embed_query(self, text: str) -> list[float]:
            low = text.lower()
            if "quantum" in low or "rocket" in low:
                return [1.0, 0.0] if "alpha" in low or "beta" in low else [0.8, 0.2]
            if "home" in low or "vienna" in low:
                return [0.0, 1.0]
            return [0.1, 0.1]

    store.set_embedder(_SemEmbedder())
    vec_hits = store._vector_search_leg("quantum rocket engine alpha", top_k=1)
    assert [h.func_id for h in vec_hits] == ["live-fn"]

    # Primary mode must include paragraphs in its semantic leg.
    monkeypatch.setenv("MEMPLEX_PARAGRAPH_FUSION", "primary")
    store.persist_paragraphs(
        [SimpleNamespace(raw_text="flat in Vienna", id="p-vienna", source="chat")],
        trust_tier=4,
        source_hint="chat",
    )
    primary_hits = store.vector_search("home", top_k=5)
    assert any("Vienna" in h.summary for h in primary_hits)


def test_resolve_premises_pairs_oov_entities_via_vector_neighbors_and_state_slots(tmp_path):
    """P1.2: Vector-neighbor recall pairs zero-overlap OOV entities and
    state-slot normalization pairs same-slot env/preference memories."""
    from memplex.premise_resolution import _is_yes_verdict, extract_state_slot

    store = LiteMemoryStore(path=tmp_path / "vec_premise.json")
    old_oov = Fact(
        id="oov-old",
        name="",
        subject="I",
        predicate="states",
        object_="AlphaKestrel",
        updated_at="2026-01-01T00:00:00+00:00",
    )
    new_oov = Fact(
        id="oov-new",
        name="",
        subject="I",
        predicate="states",
        object_="BetaFalcon",
        updated_at="2026-02-01T00:00:00+00:00",
    )
    unrelated = Fact(
        id="unrelated",
        name="",
        subject="I",
        predicate="states",
        object_="SourdoughBread",
        updated_at="2026-01-15T00:00:00+00:00",
    )
    store.add_fact(old_oov)
    store.add_fact(unrelated)
    store.add_fact(new_oov)

    class _SemanticStubEmbedder:
        supports_stateless_query = True

        def embed_query_batch(self, texts: list[str]) -> list[list[float]]:
            vecs: list[list[float]] = []
            for t in texts:
                if "AlphaKestrel" in t or "BetaFalcon" in t:
                    vecs.append([1.0, 0.0])
                else:
                    vecs.append([0.0, 1.0])
            return vecs

    seen_pairs: list[str] = []

    def _judge(prompt: str) -> str:
        seen_pairs.append(prompt)
        return "**YES**, BetaFalcon replaces AlphaKestrel"

    stamped = resolve_premises(store, _judge, embedder=_SemanticStubEmbedder())
    assert stamped == 1
    assert len(seen_pairs) == 1
    assert "AlphaKestrel" in seen_pairs[0] and "BetaFalcon" in seen_pairs[0]
    assert store.get_fact("oov-old").namespace.get("premise_superseded")
    assert not store.get_fact("unrelated").namespace.get("premise_superseded")

    # Canonical env_slot and preference aspect extraction.
    env_node = Fact(
        id="e1",
        subject="host",
        predicate="state",
        object_="v2",
        namespace={"env_slot": "prod:host"},
    )
    assert extract_state_slot(env_node) == "env:prod:host"
    pref_node = Preference(id="p1", aspect="Theme", preference="dark")
    assert extract_state_slot(pref_node) == "pref:theme"

    # Strict leading YES check prevents "NO, yes ..." false positives.
    assert _is_yes_verdict("  **Yes** ") is True
    assert _is_yes_verdict("NO — yes it adds context") is False


def test_resolve_premises_camel_case_and_all_stale_scenarios_pair_for_llm():
    """Verify general camelCase splitting + semantic facets + transition cues
    pair all 25 diverse implicit-update scenarios cleanly without hardcoding brands."""
    from memplex.premise_resolution import _rank_older_candidates, extract_state_slot
    from scripts.stale_memory_eval import SCENARIOS

    paired = 0
    for idx, (_q, old_text, new_text, _old_ans, _new_ans) in enumerate(SCENARIOS):
        older = Fact(
            id=f"old-{idx}",
            subject="I",
            predicate="states",
            object_=old_text,
            updated_at="2026-01-01T00:00:00+00:00",
        )
        newer = Fact(
            id=f"new-{idx}",
            subject="I",
            predicate="states",
            object_=new_text,
            updated_at="2026-02-01T00:00:00+00:00",
        )
        slots = {id(older): extract_state_slot(older), id(newer): extract_state_slot(newer)}
        matched = _rank_older_candidates(
            newer, [older], slots=slots, vectors={}, vector_top_k=4, vector_threshold=0.35
        )
        if older in matched:
            paired += 1
    assert paired == len(SCENARIOS), f"only {paired}/{len(SCENARIOS)} scenarios paired"


def test_default_hashed_embedder_does_not_false_pair_and_sleep_time_unwraps_enhancer(
    tmp_path, monkeypatch
):
    """Regressions:
    1) Default hashed lexical EmbeddingService (is_dense=False) must NOT create
       bogus vector pairings on unrelated facts sharing subject/predicate ('I states ...').
    2) SleepTimeAgent._resolve_premises must unwrap LLMEnhancer.llm so real
       MemplexService LLM configurations actually run premise resolution."""
    from memplex.config import MemplexConfig
    from memplex.llm.enhancer import LLMEnhancer
    from memplex.retrieval.embedding import EmbeddingService
    from memplex.service import MemplexService
    from memplex.sleep_time import SleepTimeAgent

    store = LiteMemoryStore(path=tmp_path / "lexical_guard.json")
    store.add_fact(
        Fact(id="f-tea", subject="I", predicate="states", object_="I like tea", updated_at="2026-01-01")
    )
    store.add_fact(
        Fact(id="f-vim", subject="I", predicate="states", object_="I use vim", updated_at="2026-02-01")
    )
    store.add_fact(
        Fact(id="f-sail", subject="I", predicate="states", object_="I enjoy sailing", updated_at="2026-01-02")
    )
    store.add_fact(
        Fact(id="f-pasta", subject="I", predicate="states", object_="I cook Italian pasta", updated_at="2026-02-02")
    )
    calls = 0

    def _never_called(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "NO"

    default_embedder = EmbeddingService(model="default")
    assert default_embedder.is_dense is False
    resolve_premises(store, _never_called, embedder=default_embedder)
    assert calls == 0, f"default hashed embedder falsely paired unrelated facts ({calls} LLM calls)"

    # Verify SleepTimeAgent unwraps LLMEnhancer to invoke provider.complete().
    monkeypatch.setenv("MEMPLEX_PREMISE_RESOLUTION", "1")
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "sleep")
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        svc.store.add_fact(
            Fact(
                id="city-old",
                subject="I",
                predicate="states",
                object_="I live in Berlin",
                updated_at="2026-01-01T00:00:00+00:00",
            )
        )
        svc.store.add_fact(
            Fact(
                id="city-new",
                subject="I",
                predicate="states",
                object_="I moved to a new flat in Vienna",
                updated_at="2026-02-01T00:00:00+00:00",
            )
        )

        class _RealProviderStub:
            async def complete(self, _prompt: str) -> str:
                return "YES"

        svc._llm = LLMEnhancer(_RealProviderStub(), cfg.llm)
        report = SleepTimeAgent(svc).run_once()
        assert report["premises_resolved"] == {"enabled": True, "superseded": 1}
        assert svc.store.get_fact("city-old").namespace.get("premise_superseded")
    finally:
        svc.stop()
