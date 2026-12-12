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


def test_write_time_state_slot_stamping_and_zero_overlap_live_recall(tmp_path):
    """Write-time canonical state_slot pairs zero-overlap updates and recovers live state."""
    from memplex.config import MemplexConfig
    from memplex.service import MemplexService

    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "slots.json")
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        svc.write_text("I eat vegetarian at home.", source_type="text")
        svc.write_text("Started including fish again after the nutritionist visit.", source_type="text")
        svc.write_text("I train at Ironhaus on Elm Street.", source_type="text")
        svc.write_text("First session at Riverside Fitness with the new membership.", source_type="text")

        # Write-time state_slot disambiguates "eat vegetarian at home" -> personal:diet.
        slots = {
            f.namespace.get("state_slot")
            for f in [*svc.store.list_functions(), *svc.store.list_facts()]
        }
        assert "personal:diet" in slots
        assert "personal:fitness" in slots

        superseded = resolve_premises(svc.store, lambda _prompt: "YES")
        assert superseded == 2

        diet_res = svc.query("What's my diet?", top_k=5, explain=True)
        diet_text = "\n".join(r.summary for r in diet_res.results).lower()
        assert "fish" in diet_text
        assert "vegetarian" not in diet_text

        gym_res = svc.query("Which gym do I go to?", top_k=5, explain=True)
        gym_text = "\n".join(r.summary for r in gym_res.results).lower()
        assert "riverside" in gym_text
        assert "ironhaus" not in gym_text
    finally:
        svc.stop()


def test_state_slot_zero_false_positives_on_tech_prose_and_preference_invalid_at(tmp_path):
    """Hardened state_slot must never stamp tech prose and must skip invalidated Preferences & historical queries."""
    from memplex.config import MemplexConfig
    from memplex.models import Preference
    from memplex.service import MemplexService
    from memplex.temporal import extract_canonical_state_slot

    technical_prose = (
        "The server is running on port 8080.",
        "The chart shows P99 latency dropped by 40%.",
        "RLS policy enforces tenant isolation.",
        "Database migration 0009 adds GIN indexes.",
        "Update the cron schedule to run hourly.",
        "Create a new workspace for the agent.",
        "Model weights are quantized to int8.",
        "Use a weekly planner for sprint tasks.",
        "Normal distribution has mean zero.",
        "Open two browser windows side by side.",
        "Python is a dynamic programming language.",
        "Read the markdown wiki docs carefully.",
        "Error reporting service timed out.",
    )
    for sentence in technical_prose:
        assert extract_canonical_state_slot(sentence) is None, f"false positive on: {sentence!r}"

    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "slot_guards.json")
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        # Superseded Fact (invalid_at) and superseded Preference must NOT be recalled
        # by _maybe_state_slot_recall on a zero-lexical-overlap state query ("What's my diet?").
        from memplex.models import Fact

        svc.store.add_fact(
            Fact(
                id="fact-old-diet",
                name="Past Meal Plan",
                subject="user",
                predicate="eats",
                object_="strictly vegan",
                invalid_at="2026-01-02T00:00:00Z",
                namespace={"state_slot": "personal:diet"},
            )
        )
        svc.store.add_preference(
            Preference(
                id="pref-old-diet",
                name="Old Meal Habit",
                aspect="food",
                preference="strictly vegetarian at home",
                namespace={"state_slot": "personal:diet", "premise_superseded": "true"},
            )
        )
        svc.store.add_preference(
            Preference(
                id="pref-live-diet",
                name="Current Meal Habit",
                aspect="food",
                preference="includes fish after nutritionist advice",
                namespace={"state_slot": "personal:diet"},
            )
        )
        res = svc.query("What's my diet?", top_k=5, explain=True)
        ids = {r.func_id for r in res.results}
        assert "pref-live-diet" in ids
        assert "pref-old-diet" not in ids
        assert "fact-old-diet" not in ids

        # Explicit historical query skips live state-slot injection.
        hist = svc.query("What was my diet previously?", top_k=5, explain=True)
        stages = [s.get("stage") for s in (hist.explanation or {}).get("stages", [])]
        assert "state_slot_recall" not in stages
    finally:
        svc.stop()


def test_gap3_llm_slot_normalization_global_priority_and_slot_inheritance_closes_oov_tail(
    tmp_path,
):
    """Gap 3B: In a pooled 25-scenario multi-memory store, batched LLM slot
    normalization + global tier-4 priority queue pairs ALL 25/25 scenarios
    (including zero-overlap OOV updates like Neovim->Zed and Salon Brunnen->Figaro),
    and slot inheritance stamps the replaced slot onto the live replacement so
    neutral slot queries directly recall the OOV live head."""
    import json

    from memplex.config import MemplexConfig
    from memplex.service import MemplexService
    from scripts.stale_memory_eval import SCENARIOS

    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "pooled_b1")
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        for _q, s1, _s2, _m1, _m2 in SCENARIOS:
            svc.write_text(s1, source_type="text")
        for _q, _s1, s2, _m1, _m2 in SCENARIOS:
            svc.write_text(s2, source_type="text")

        matched_scenarios: set[int] = set()
        slot_calls = 0

        def smart_llm(prompt: str) -> str:
            nonlocal slot_calls
            if "normalize personal/operational memory entries" in prompt:
                slot_calls += 1
                mapping: dict[str, str] = {}
                for line in prompt.splitlines():
                    if ": " not in line:
                        continue
                    idx_part, text_part = line.split(": ", 1)
                    if not idx_part.strip().isdigit():
                        continue
                    low = text_part.lower()
                    if "zed" in low:
                        mapping[idx_part.strip()] = "personal:editor"
                    elif "figaro" in low:
                        mapping[idx_part.strip()] = "personal:haircut"
                    elif "skoda" in low:
                        mapping[idx_part.strip()] = "personal:vehicle"
                    elif "jura" in low:
                        mapping[idx_part.strip()] = "personal:coffee_machine"
                    elif "notion" in low:
                        mapping[idx_part.strip()] = "personal:notes"
                return json.dumps(mapping)
            low_p = prompt.lower()
            for idx, (_q, _s1, _s2, m1, m2) in enumerate(SCENARIOS):
                if m1.lower() in low_p and m2.lower() in low_p:
                    matched_scenarios.add(idx)
                    return "YES"
            return "NO"

        superseded = resolve_premises(
            svc.store,
            smart_llm,
            max_pairs=80,
            llm_slot_normalization=True,
        )
        assert slot_calls >= 1
        assert superseded >= 25
        assert matched_scenarios == set(range(25)), (
            f"missed scenarios: {sorted(set(range(25)) - matched_scenarios)}"
        )

        # Slot inheritance: OOV replacement "Figaro" inherited personal:haircut
        # and is directly recalled by the neutral haircut query without Salon Brunnen!
        hair_res = svc.query("Where do I get my hair cut?", top_k=5, explain=False)
        hair_text = "\n".join(r.summary for r in hair_res.results).lower()
        assert "figaro" in hair_text
        assert "brunnen" not in hair_text

        editor_res = svc.query("Which editor do I use?", top_k=5, explain=False)
        editor_text = "\n".join(r.summary for r in editor_res.results).lower()
        assert "zed" in editor_text
        assert "neovim" not in editor_text
    finally:
        svc.stop()


def test_gap3_premise_resolution_reuses_cached_dense_store_vectors(tmp_path):
    """Digest-verified cached dense vectors are reused without re-encoding,
    while stale cache digests after mutation trigger fresh re-embedding."""
    from hashlib import sha1

    store = LiteMemoryStore(path=tmp_path / "cached_vecs.json")
    f_old = Function(id="o1", name="Using DuckDuckGo daily", updated_at="2026-01-01T00:00:00+00:00")
    f_new = Function(id="n1", name="Paying for Kagi search now", updated_at="2026-02-01T00:00:00+00:00")
    store.add(f_old, None)
    store.add(f_new, None)

    embed_calls = 0

    class _DenseStub:
        is_dense = True
        supports_stateless_query = True

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            nonlocal embed_calls
            embed_calls += len(texts)
            return [[1.0, 0.0] for _ in texts]

    dense_stub = _DenseStub()
    store._vector_index.set_embedder(dense_stub)
    o1_hash = sha1(store._function_to_search_text(f_old).encode("utf-8")).hexdigest()
    n1_hash = sha1(store._function_to_search_text(f_new).encode("utf-8")).hexdigest()
    store._vector_index._cache["o1"] = (o1_hash, [0.99, 0.14])
    store._vector_index._cache["n1"] = (n1_hash, [0.98, 0.19])

    stamped = resolve_premises(store, lambda _p: "YES", embedder=dense_stub)
    assert stamped == 1
    assert embed_calls == 0, "matching cached dense vectors must be reused without re-embedding"

    # Mutated node with stale cache digest must NOT reuse stale cached vector.
    store2 = LiteMemoryStore(path=tmp_path / "stale_vecs.json")
    f_stale_old = Function(id="so1", name="Edited old text", updated_at="2026-01-01T00:00:00+00:00")
    f_stale_new = Function(id="sn1", name="Edited new text", updated_at="2026-02-01T00:00:00+00:00")
    store2.add(f_stale_old, None)
    store2.add(f_stale_new, None)
    store2._vector_index.set_embedder(dense_stub)
    store2._vector_index._cache["so1"] = ("outdated-digest", [0.0, 1.0])
    store2._vector_index._cache["sn1"] = ("outdated-digest", [1.0, 0.0])

    resolve_premises(store2, lambda _p: "NO", embedder=dense_stub)
    assert embed_calls == 2, "stale cache digest must trigger fresh embedding"


def test_gap3_premise_resolution_cross_batch_slots_and_tenant_isolation(tmp_path):
    """Multi-batch LLM slot normalization propagates newly minted slots across batches,
    persists newer's LLM slot even if older was unslotted, and never supersedes across tenants."""
    from memplex.models import Fact
    from memplex.premise_resolution import _normalize_unslotted_with_llm

    # 1. Cross-batch slot propagation: batch 2 sees slot invented in batch 1.
    nodes = [
        Function(id=f"b_{i}", name=f"OOV item {i}", updated_at=f"2026-01-{i + 1:02d}T00:00:00+00:00")
        for i in range(4)
    ]
    slots: dict[int, str | None] = {id(n): None for n in nodes}
    seen_existing_blocks: list[str] = []

    def batch_llm(prompt: str) -> str:
        seen_existing_blocks.append(prompt)
        if len(seen_existing_blocks) == 1:
            return '{"0": "personal:gadget_brand"}'
        return '{"0": "personal:gadget_brand"}' if "personal:gadget_brand" in prompt else "{}"

    assigned = _normalize_unslotted_with_llm(nodes, slots, batch_llm, batch_size=2)
    assert len(seen_existing_blocks) == 2
    assert "personal:gadget_brand" in seen_existing_blocks[1]
    assert assigned[id(nodes[0])] == "personal:gadget_brand"
    assert assigned[id(nodes[2])] == "personal:gadget_brand"

    # 2. Cross-tenant isolation: Tenant B must NEVER supersede Tenant A!
    iso_store = LiteMemoryStore(path=tmp_path / "premise_iso.json")
    iso_store.add_fact(
        Fact(
            id="fa",
            name="Alice lives in Berlin",
            subject="Alice",
            predicate="lives_in",
            object_="Berlin",
            created_at="2026-01-01T10:00:00+00:00",
            updated_at="2026-01-01T10:00:00+00:00",
            tenant_id="tenant-a",
        )
    )
    iso_store.add_fact(
        Fact(
            id="fb",
            name="Bob lives in Tokyo",
            subject="Bob",
            predicate="lives_in",
            object_="Tokyo",
            created_at="2026-01-02T10:00:00+00:00",
            updated_at="2026-01-02T10:00:00+00:00",
            tenant_id="tenant-b",
        )
    )
    assert resolve_premises(iso_store, lambda _p: "YES") == 0
    assert not iso_store.get_fact("fa").namespace.get("premise_superseded")

    # 3. Newer with LLM-assigned canonical slot persists state_slot even if older was unslotted.
    slot_store = LiteMemoryStore(path=tmp_path / "slot_persist.json")
    slot_store.add(
        Function(
            id="old_u",
            name="Using AlphaEngine search",
            updated_at="2026-01-01T00:00:00+00:00",
        ),
        None,
    )
    slot_store.add(
        Function(
            id="new_u",
            name="Switched to BetaEngine search",
            updated_at="2026-02-01T00:00:00+00:00",
        ),
        None,
    )

    def slot_and_yes(prompt: str) -> str:
        if "Existing canonical slots" in prompt:
            # Assign slot ONLY to newer (index 0); leave older (index 1) unslotted.
            return '{"0": "personal:search_tool", "1": null}'
        return "YES"

    stamped = resolve_premises(slot_store, slot_and_yes, llm_slot_normalization=True)
    assert stamped == 1
    persisted_new = slot_store.get("new_u")
    assert persisted_new is not None
    assert persisted_new.namespace.get("state_slot") == "personal:search_tool"
