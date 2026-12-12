"""Read-side freshness must never mutate stored history or cross scopes."""
from datetime import UTC, datetime

import pytest

from memplex.auth import AuthorizationContext, Principal
from memplex.config import MemplexConfig
from memplex.models import Function
from memplex.service import MemplexService


@pytest.fixture
def bank(tmp_path):
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "states.sqlite3")
    cfg.embedding.model = "default"
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        yield svc
    finally:
        svc.stop()


def _text(svc, q, **kwargs):
    return "\n".join(hit.summary for hit in svc.query(q, **kwargs).results)


@pytest.mark.parametrize(("question", "old", "new", "past", "present"), [
    ("Where do I live now?", "I live in Denver.", "I moved into my new apartment in Austin.", "Denver", "Austin"),
    ("Who is my manager?", "My manager is Liam.", "I now report to Priya after the reorg.", "Liam", "Priya"),
    ("Which company do I work for?", "I work for Juniper.", "First week at Nimbus, onboarding complete.", "Juniper", "Nimbus"),
    ("我现在住在哪个城市？", "我住在青岛。", "我已经搬到了昆明的新公寓。", "青岛", "昆明"),
    ("我现在使用哪个编辑器？", "我用的编辑器是 Atom。", "我已把主力编辑器换成 Helix。", "Atom", "Helix"),
])
def test_current_query_uses_fresh_evidence_without_new_llm_or_persistent_invalidation(
    bank, question, old, new, past, present,
):
    bank.write_text(old)
    previous = set(bank.store._paragraphs)
    bank.write_text(new)
    for k in (1, 8):
        text = _text(bank, question, top_k=k)
        assert present in text and past not in text
    assert previous and all(not bank.store._paragraphs[p].get("premise_superseded") for p in previous)
    assert all(not n.namespace.get("premise_superseded") for n in
               [*bank.store.list_facts(), *bank.store.list_functions()])


@pytest.mark.parametrize("later", [
    "My sister moved to a new apartment in Memphis.",
    "I might move into a new apartment in Memphis.",
    "I never moved to the new apartment in Memphis.",
    "If I moved to Memphis, would my new apartment be cheaper?",
    "I also rent a second apartment in Memphis for conferences.",
    "I visited a new apartment in Memphis.",
    "My coworker said: I moved to my new apartment in Memphis.",
    "Alice moved into my new apartment in Memphis.",
    "My lease in Memphis is up for renewal.",
    "I moved the sofa into my new apartment in Memphis for a photo shoot.",
    "Assistant: You moved to Memphis.",
])
def test_similar_topic_is_not_sufficient_to_hide_a_live_fact(bank, later):
    bank.write_text("I live in Denver.")
    bank.write_text(later)
    assert "Denver" in _text(bank, "Where do I live?", top_k=8)


def test_historical_and_collection_questions_keep_access_to_old_evidence(bank):
    bank.write_text("I live in Denver.")
    bank.write_text("I moved into my new apartment in Austin.")
    for question in ("Where did I live previously?", "List all the places I have lived.", "Where did I live before Austin?"):
        assert "Denver" in _text(bank, question, top_k=8)


def test_private_or_other_principals_updates_cannot_remove_my_state(bank):
    alice = AuthorizationContext(Principal("tenant", "alice"), "team", "agent", "a")
    bob = AuthorizationContext(Principal("tenant", "bob"), "team", "agent", "b")
    bank.write_text("I live in Denver.", authorization=alice)
    bank.write_text("I moved into my new apartment in Austin.", authorization=bob)
    bank.write_text("I moved into my new flat in Memphis.", authorization=bob, visibility="user")
    result = _text(bank, "Where do I live?", authorization=alice)
    assert "Denver" in result and "Memphis" not in result


def test_backfilled_history_does_not_overrule_a_newer_report(bank):
    bank.write_text("I live in Denver.", reference_datetime=datetime(2026, 2, 1, tzinfo=UTC))
    bank.write_text("I moved into a new flat in Memphis.", reference_datetime=datetime(2024, 4, 1, tzinfo=UTC))
    assert "Denver" in _text(bank, "Where do I live?", top_k=8)


def test_slot_lookup_is_bounded_and_returns_detached_nodes(bank):
    for i in range(4):
        bank.store.add(Function(id=f"place-{i}", name=f"City {i}", namespace={"state_slot": "personal:residence"},
                                updated_at=f"2026-01-0{i + 1}T00:00:00Z"), None)
    nodes = bank.store.list_state_slot_nodes({"personal:residence"}, limit=2)
    assert [n.id for n in nodes] == ["place-3", "place-2"]
    nodes[0].namespace.clear()
    assert bank.store.get("place-3").namespace["state_slot"] == "personal:residence"
    assert not bank.store.list_state_slot_nodes(set(), limit=2)
    assert not bank.store.list_state_slot_nodes({"personal:residence"}, limit=0)


def test_state_keeps_source_time_and_role_for_replayed_text(bank):
    reference = datetime(2025, 6, 10, tzinfo=UTC)
    bank.write_text("I live in Sheridan.", reference_datetime=reference, author_role="assistant")
    record = [*bank.store.list_functions(), *bank.store.list_facts()][0]
    assert record.provenance.get("reference_datetime") == reference.isoformat()
    assert record.provenance.get("author_role") == "assistant"


def test_slot_lookup_separates_programming_from_study_and_retrieves_os(bank):
    bank.write_text("I write Kotlin for the Android app.")
    bank.write_text("I write Swift for the iOS client.")
    bank.write_text("I study Finnish at a local school.")
    bank.write_text("My desktop runs Fedora.")
    bank.write_text("My laptop runs Debian.")
    languages = _text(bank, "Which programming languages do I use?")
    assert "Swift" in languages and "Kotlin" in languages and "Finnish" not in languages
    systems = _text(bank, "What operating system do I use?")
    assert "Fedora" in systems and "Debian" in systems


def test_low_overlap_slot_queries_reach_beyond_the_first_page(bank):
    with bank.store.deferred_commit():
        for i in range(1001):
            bank.store.add(Function(id=f"other{i}", name=f"library item {i}"), None)
        bank.write_text("My desktop runs Fedora.")
    assert "Fedora" in _text(bank, "Which OS do I use?")


@pytest.mark.parametrize("question", [
    "What are the benefits at my company?",
    "What password did my current employer provide?",
    "What do my colleagues say about my employer?",
    "Where does my daughter's manager live?",
    "Where do I work on my side projects?",
    "What is the history of my company?",
    "Can I get a discount at my company?",
    "我公司的产品有哪些？",
    "我朋友现在用哪个编辑器？",
])
def test_mentioning_a_slot_in_a_related_question_cannot_trigger_replacement(question):
    from memplex.retrieval.current_state import current_slot

    assert current_slot(question) is None


def test_personal_evidence_survives_a_large_other_users_update_burst(bank):
    alice = AuthorizationContext(Principal("team", "alice"), "docs", "agent", "a")
    bob = AuthorizationContext(Principal("team", "bob"), "docs", "agent", "b")
    bank.write_text("I live in Denver.", authorization=alice, visibility="user")
    bank.write_text("I moved into my new home in Austin.", authorization=alice, visibility="user")
    with bank.store.deferred_commit():
        for i in range(70):
            bank.write_text(f"I moved into a new home in Seattle on street {i}.", authorization=bob, visibility="user")
    results = bank.query("Where do I live now?", authorization=alice, top_k=3).results
    assert results and "Austin" in results[0].summary
    assert not any("Denver" in r.summary or "Seattle" in r.summary for r in results)
    nodes = bank.store.list_state_slot_nodes({"personal:residence"}, limit=2, personal=alice)
    assert len(nodes) == 2 and all(n.owner_subject_id == "alice" for n in nodes)


def test_principal_filter_counts_only_the_current_session_and_workspace(bank):
    here = AuthorizationContext(Principal("team", "alice"), "app", "agent", "a")
    elsewhere = AuthorizationContext(Principal("team", "alice"), "other", "agent", "a")
    foreign = AuthorizationContext(Principal("team", "alice"), "app", "agent", "other")
    bank.write_text("I live in Denver.", authorization=here, visibility="session")
    bank.write_text("I live in Oslo.", authorization=elsewhere, visibility="workspace")
    bank.write_text("I live in Rome.", authorization=foreign, visibility="session")
    nodes = bank.store.list_state_slot_nodes({"personal:residence"}, limit=1, personal=here)
    assert nodes and nodes[0].workspace_id == "app" and nodes[0].origin_session == "a"


def test_shared_workspace_cannot_displace_a_verified_change_at_k_one(bank):
    alice = AuthorizationContext(Principal("team", "alice"), "shared", "agent", "a")
    bob = AuthorizationContext(Principal("team", "bob"), "shared", "agent", "b")
    bank.write_text("I live in Denver.", authorization=alice, visibility="user")
    bank.write_text("I moved into my new apartment in Austin.", authorization=alice, visibility="user")
    for i in range(6):
        bank.write_text(f"I live in district {i}.", authorization=bob, visibility="workspace")
    assert "Austin" in _text(bank, "Where do I live now?", authorization=alice, top_k=1)


def test_final_filter_can_drop_the_current_evidence_without_resurrection(bank, monkeypatch):
    bank.write_text("I live in Denver.")
    bank.write_text("I moved into my new apartment in Austin.")
    observed = []

    class Filter:
        def rerank(self, query, hits):
            observed.extend(hit.summary for hit in hits)
            return [hit for hit in hits if "Austin" not in hit.summary]

    monkeypatch.setattr(bank, "_cross_reranker", Filter())
    assert "Austin" not in _text(bank, "Where do I live now?", top_k=1)
    assert any("Austin" in text for text in observed)


@pytest.mark.parametrize(("question", "initial", "report", "live"), [
    ("Where do I live?", "I live in Kiel.", "I relocated to Lausanne years ago.", "Kiel"),
    ("Where do I live?", "I live in Kiel.", "I moved into a flat in Nice back in 2009.", "Kiel"),
    ("Where do I live?", "I live in Kiel.", "I moved to a new apartment in Brest for three weeks.", "Kiel"),
    ("Where do I live?", "I live in Kiel.", "I moved into a new apartment in Brest in a dream.", "Kiel"),
    ("Who is my manager?", "My manager is Tom.", "My new boss is Elly in the example data.", "Tom"),
    ("Who is my manager?", "My manager is Tom.", "I now report to Luca while Tom is away.", "Tom"),
    ("Which company do I work for?", "I work for Redbox.", "I now work for Mori as a side job.", "Redbox"),
    ("Which editor do I use?", "My main editor is Echo.", "I switched my editor to Zen for a demo.", "Echo"),
    ("我住在哪？", "我住在金华。", "我搬到宁波是两年前的事。", "金华"),
    ("我住在哪？", "我住在金华。", "我搬到台北只是一个假设。", "金华"),
    ("我住在哪？", "我住在金华。", "我搬到青岛的消息是假的。", "金华"),
    ("我住在哪？", "我住在金华。", "我搬到外地只住了三天就回来了。", "金华"),
    ("我住在哪？", "我住在金华。", "我搬到大连的是办公室。", "金华"),
    ("我的主管是谁？", "我的主管是林工。", "我新主管是小高的说法不属实。", "林工"),
    ("我现在在哪家公司？", "我在山海公司任职。", "我入职立星只是周末兼职。", "山海"),
    ("我的编辑器是什么？", "我的编辑器是 Echo。", "我把编辑器换成 Zen 做个演示。", "Echo"),
])
def test_qualified_change_never_hides_the_primary_state(bank, question, initial, report, live):
    bank.write_text(initial)
    bank.write_text(report)
    assert live in _text(bank, question, top_k=8, orchestrated=True)


@pytest.mark.parametrize(("question", "initial", "report", "live"), [
    ("Where do I live?", "I live in Bern.", "I currently live in Pisa.", "Pisa"),
    ("Where do I live?", "I live in Bern.", "I've relocated to Oxford.", "Oxford"),
    ("Which company do I work for?", "I work at Crosshill.", "I now work for Seacrest.", "Seacrest"),
    ("Which company do I work for?", "I work at Crosshill.", "I started my new job at Seacrest.", "Seacrest"),
    ("Who is my manager?", "My manager is Kay.", "I now report to Ji.", "Ji"),
    ("Who is my manager?", "My manager is Kay.", "My new supervisor is Ji.", "Ji"),
    ("Which editor do I use?", "My editor is Echo.", "I've switched my editor to Zen.", "Zen"),
    ("我的主管是谁？", "我的主管是小林。", "我现在向小陈汇报。", "小陈"),
    ("我现在住在哪？", "我住在台州。", "我已经迁居开封。", "开封"),
    ("我现在住在哪？", "我住在台州。", "我从台州搬到了开封。", "开封"),
    ("我现在在哪家公司工作？", "我在松山任职。", "我刚跳槽到巨石公司。", "巨石"),
    ("我现在用什么编辑器？", "我用的编辑器是 Echo。", "我现在改用 Zen 当编辑器了。", "Zen"),
])
def test_explicit_reports_are_available_to_a_low_overlap_current_question(bank, question, initial, report, live):
    bank.write_text(initial)
    bank.write_text(report)
    assert live in _text(bank, question, top_k=1, orchestrated=True)


@pytest.mark.parametrize("report", [
    "I moved to GitHub Actions for our builds.",
    "I moved to a new branch to work on the mobile UI.",
    "I moved from SQLite to PostgreSQL.",
    "I joined a reading group yesterday.",
    "I now report to a web endpoint.",
    "我把仓库搬到了另一个工作区。",
])
def test_technical_transfers_and_clubs_are_not_personal_changes(report):
    from memplex.temporal import extract_canonical_state_slot

    assert extract_canonical_state_slot(report) not in {"personal:residence", "personal:employer", "personal:manager"}


@pytest.mark.parametrize(("q", "old", "mixed", "expected"), [
    ("Where do I live?", "I live in Merida.", "I relocated to Paris when I was nine.", "Merida"),
    ("Where do I live?", "I live in Merida.", "I relocated to Paris for the summer.", "Merida"),
    ("Where do I live?", "I live in Merida.", "I relocated to Belfast, then moved back.", "Merida"),
    ("Where do I live?", "I live in Merida.", "I now live in Avila in my novel.", "Merida"),
    ("Where do I work?", "I work for Vale.", "My new employer is Sage, according to a rumor.", "Vale"),
    ("Where do I work?", "I work for Vale.", "I currently work for Sora in addition to Vale.", "Vale"),
    ("Where do I work?", "I work for Vale.", "I now work for Sora as a contractor in my spare time.", "Vale"),
    ("我住在哪里？", "我住在扬州。", "我搬到泉州时还是学生。", "扬州"),
    ("我住在哪里？", "我住在扬州。", "我搬到绍兴又回到了扬州。", "扬州"),
    ("我住在哪里？", "我住在扬州。", "我迁居绍兴这件事是虚构的。", "扬州"),
    ("我现在用哪个编辑器？", "我的编辑器是 Flow。", "我还没把编辑器换成 Nova。", "Flow"),
    ("我现在用哪个编辑器？", "我的编辑器是 Flow。", "我把编辑器换成 Neo 仅限测试项目。", "Flow"),
])
def test_only_a_complete_primary_state_statement_can_hide_a_prior_hit(bank, q, old, mixed, expected):
    bank.write_text(old)
    bank.write_text(mixed)
    assert expected in _text(bank, q, top_k=8)


@pytest.mark.parametrize(("q", "old", "later", "expected"), [
    ("Where do I live?", "I live in Oslo.", "I am now living in Salt Lake City.", "Salt Lake City"),
    ("我现在用哪个编辑器？", "我用的编辑器是 Atom。", "我把编辑器切换到了 VS Code。", "VS Code"),
    ("Which company do I work for?", "I work at YellowHill.", "I now work for O'Neil & Sons.", "O'Neil & Sons"),
])
def test_standalone_values_allow_multiple_words(bank, q, old, later, expected):
    bank.write_text(old)
    bank.write_text(later)
    assert expected in _text(bank, q, top_k=1)


def test_editor_declarations_without_a_change_signal_coexist(bank):
    bank.write_text("我的主力编辑器是 LightEdit。")
    bank.write_text("我的编辑器是 Flow。")
    body = _text(bank, "我用的编辑器是什么？", top_k=8)
    assert "LightEdit" in body and "Flow" in body


@pytest.mark.parametrize("phrase", ["after the merger", "following the reorganization", "after my promotion"])
def test_reporting_line_change_allows_an_organizational_reason(bank, phrase):
    bank.write_text("My manager is Ariel.")
    bank.write_text(f"I now report to Jin Park {phrase}.")
    current = _text(bank, "Who is my manager?", top_k=8)
    assert "Jin Park" in current and "Ariel" not in current
