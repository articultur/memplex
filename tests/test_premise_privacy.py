"""Maintenance isolation is required before any external batch or comparison."""
from types import SimpleNamespace

import pytest

from memplex import premise_resolution as pr
from memplex.models import Function


def _entry(key, day, **kwargs):
    return Function(id=key, name=f"Search engine {key}", updated_at=f"2026-03-{day:02d}T12:00:00Z", **kwargs)


def _bank(*entries):
    return SimpleNamespace(list_functions=lambda **kw: list(entries), replace_function=lambda _: None)


def test_external_batches_do_not_mix_principals_or_known_slot_names():
    prompts = []
    batches = []

    class Embedder:
        is_dense = True

        def embed_documents(self, texts):
            batches.append(" ".join(texts))
            return [[1.0] for _ in texts]

    entries = []
    for tenant in ("north", "south"):
        entries.extend([
            _entry(f"{tenant}Old", 1, tenant_id=tenant, namespace={"state_slot": f"private:{tenant}"}),
            _entry(f"{tenant}Current", 2, tenant_id=tenant),
        ])
    pr.resolve_premises(
        _bank(*entries), lambda p: (prompts.append(p), "NO")[1],
        embedder=Embedder(), llm_slot_normalization=True,
    )
    assert len(batches) == 2
    assert len([p for p in prompts if "Existing canonical slots" in p]) == 2
    for body in prompts + batches:
        assert ("north" in body) ^ ("south" in body)


@pytest.mark.parametrize(("left", "right"), [
    ({"visibility": "workspace"}, {"visibility": "user"}),
    ({"visibility": "session", "origin_session": "one"}, {"visibility": "session", "origin_session": "two"}),
    ({"visibility": "session", "origin_session": "same", "provenance": {"agent_id": "one"}},
     {"visibility": "session", "origin_session": "same", "provenance": {"agent_id": "two"}}),
    ({"namespace": {"memplex_subject_id": "a"}}, {"namespace": {"memplex_subject_id": "b"}}),
    ({"trust_tier": 4}, {"trust_tier": 1}),
])
def test_unrelated_scopes_never_compete_even_with_positive_judge(left, right):
    old, new = _entry("A", 1, **left), _entry("B", 2, **right)
    calls = []
    assert pr.resolve_premises(
        _bank(old, new), lambda p: (calls.append(p), "YES")[1], llm_slot_normalization=True,
    ) == 0
    assert not calls
    assert not old.namespace.get("premise_superseded")


def test_simultaneous_evidence_with_different_offsets_cannot_establish_order():
    old, new = _entry("A", 1), _entry("B", 2)
    new.updated_at = "2026-03-01T13:00:00+01:00"
    assert pr.resolve_premises(_bank(old, new), lambda _: "YES") == 0


def test_no_maintenance_budget_does_not_call_external_models():
    prompts = []
    pr.resolve_premises(_bank(_entry("A", 1), _entry("B", 2)),
                        lambda p: prompts.append(p), max_pairs=0, llm_slot_normalization=True)
    assert not prompts


def test_judge_requires_a_whole_yes_word():
    assert not pr._is_yes_verdict("Yesterday they used both. NO")
    assert pr._is_yes_verdict("**YES**. The old one was replaced.")


def test_small_pair_budget_does_not_materialize_the_entire_history(monkeypatch):
    entries = [_entry(f"record{i}", i, namespace={"state_slot": "personal:tool"}) for i in range(1, 28)]
    calls = []
    original = pr._timestamp_key

    def count(node):
        calls.append(node.id)
        return original(node)

    monkeypatch.setattr(pr, "_timestamp_key", count)
    assert pr.resolve_premises(_bank(*entries), lambda _: "YES", max_pairs=1) == 1
    assert len(calls) <= len(entries) * 3
    assert entries[-2].namespace["superseded_by"] == entries[-1].id


def test_already_invalidated_fact_cannot_replace_a_live_predecessor():
    from memplex.models import Fact

    old = _entry("older", 1, namespace={"state_slot": "personal:tool"})
    invalid = Fact(id="invalid", name="Search engine invalid", updated_at="2026-03-04T10:00:00Z",
                   invalid_at="2026-03-05T11:00:00Z", namespace={"state_slot": "personal:tool"})
    assert pr.resolve_premises(_bank(old, invalid), lambda _: "YES") == 0
    assert not old.namespace.get("premise_superseded")


@pytest.mark.parametrize("body", [
    "I might move to another city.",
    "I did not move to another city.",
    "If I move to another city, will utilities cost more?",
    "I also have a second apartment in Spain.",
    "I'm considering moving to Spain.",
    "I used to live in Madrid.",
    "My sister moved to Madrid.",
    "我朋友搬到了上海。",
    "我没有搬到上海。",
    "我打算明年搬到上海。",
    "我还住在另一处公寓。",
])
def test_uncertain_or_coexisting_evidence_cannot_erase_current_value(body):
    old, new = _entry("former", 1), _entry("related", 2)
    for item in (old, new):
        item.namespace["state_slot"] = "personal:residence"
    old.name, new.name = "I live in Helsinki.", body
    assert pr.resolve_premises(_bank(old, new), lambda _: "YES") == 0
    assert "premise_superseded" not in old.namespace


@pytest.mark.parametrize("body", ["I no longer live in Oslo, I moved to Rome.", "我不再住在杭州，已搬到苏州。"])
def test_explicit_correction_with_negated_old_value_is_eligible(body):
    old, new = _entry("former", 1), _entry("changed", 2)
    for item in (old, new):
        item.namespace["state_slot"] = "personal:residence"
    old.name, new.name = "I live in Oslo.", body
    assert pr.resolve_premises(_bank(old, new), lambda _: "YES") == 1


@pytest.mark.parametrize(("first", "later"), [
    ("My workstation runs Ubuntu.", "My laptop runs Alpine."),
    ("I work on reports on weekdays.", "I work in the garden on weekends."),
    ("The production endpoint is cluster A.", "The staging endpoint is cluster B."),
    ("I live in Hong Kong.", "我最近在上海出差。"),
    ("My brother lives in Madrid.", "I moved to Dublin."),
])
def test_distinct_contexts_survive_an_overconfident_judge(first, later):
    old, new = _entry("former", 1), _entry("related", 2)
    for item in (old, new):
        item.namespace["state_slot"] = "personal:default"
    old.name, new.name = first, later
    assert pr.resolve_premises(_bank(old, new), lambda _: "YES") == 0
    assert "premise_superseded" not in old.namespace


@pytest.mark.parametrize("later", [
    "I relocated to Geneva long ago.",
    "I moved into an apartment in Cork in 2005.",
    "I now live in Dublin for a short assignment.",
    "I moved to Leeds in a fictional scenario.",
    "我搬到北京是十年前的事了。",
    "我搬到香港是个假设。",
    "我搬到三亚后只住了两天就回来了。",
    "我搬到澳门的传闻不属实。",
])
def test_time_limited_and_hypothetical_reports_cannot_be_committed_by_a_positive_vote(later):
    old, new = _entry("original", 1), _entry("later", 2)
    old.name, new.name = "I live in Helsinki.", later
    for node in (old, new):
        node.namespace["state_slot"] = "personal:residence"
    votes = []
    assert pr.resolve_premises(_bank(old, new), lambda p: (votes.append(p), "YES")[1]) == 0
    assert not votes
    assert not pr.is_premise_superseded(old)


@pytest.mark.parametrize("description", [
    "我没把编辑器换成 Echo。",
    "我没有将编辑器切换至 Echo。",
    "我并没有真的开始使用 Echo。",
    "我未曾用过 Echo 编辑器。",
])
def test_negation_survives_an_intervening_object(description):
    assert pr._ambiguous_observation("我仍然使用原来的编辑器。", description)
