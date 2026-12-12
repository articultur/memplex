"""Tests for OpenIE entity-relation triple extraction and multi-hop graph reasoning (Gap 3)."""

from __future__ import annotations

import json

from memplex.config import MemplexConfig
from memplex.models import EdgeType, FieldValue, Function
from memplex.processing.openie import (
    build_openie_graph,
    extract_openie_triples,
    extract_triples_deterministic,
    extract_triples_llm,
    normalize_entity,
)
from memplex.retrieval.multi_path import MultiPathRetriever
from memplex.service import MemplexService
from memplex.sleep_time import SleepTimeAgent
from memplex.storage.lite.store import LiteMemoryStore


def test_openie_deterministic_and_llm_extraction_filters_generic_pronouns():
    assert normalize_entity("the Helios Platform") == "helios_platform"
    assert normalize_entity("I") == ""
    assert normalize_entity("this") == ""

    en_triples = extract_triples_deterministic(
        "Alice leads Project Helios. Project Helios runs on PostgreSQL16. I like coffee."
    )
    pairs = {(normalize_entity(t.subject), t.predicate, normalize_entity(t.object_)) for t in en_triples}
    assert ("alice", "leads", "project_helios") in pairs
    assert ("project_helios", "runs_on", "postgresql16") in pairs
    assert not any(t.subject.lower() == "i" for t in en_triples)

    zh_triples = extract_triples_deterministic("张伟负责星辰引擎。星辰引擎部署在东京集群。")
    zh_pairs = {(t.subject, t.predicate, t.object_) for t in zh_triples}
    assert ("张伟", "负责", "星辰引擎") in zh_pairs
    assert ("星辰引擎", "部署在", "东京集群") in zh_pairs

    def fake_llm(_prompt: str) -> str:
        return (
            "```json\n"
            + json.dumps(
                [
                    {
                        "subject": "Orion Gateway",
                        "predicate": "authenticates_via",
                        "object": "Okta SSO",
                        "confidence": 0.95,
                    },
                    {"subject": "I", "predicate": "use", "object": "vim", "confidence": 0.9},
                ]
            )
            + "\n```"
        )

    llm_triples = extract_triples_llm("Orion Gateway uses Okta SSO.", fake_llm, source_node_id="fn1")
    assert len(llm_triples) == 1
    assert llm_triples[0].subject == "Orion Gateway"
    assert llm_triples[0].object_ == "Okta SSO"

    # Malformed LLM output degrades fail-soft without crashing.
    assert extract_triples_llm("some text", lambda _p: "not valid json") == []
    merged = extract_openie_triples(
        "Alice leads Project Helios.",
        complete_fn=lambda _p: "[]",
        allow_deterministic=True,
    )
    assert any(normalize_entity(t.object_) == "project_helios" for t in merged)


def test_openie_builds_multihop_entity_bridges_traversed_by_3hop_ppr(tmp_path):
    """3-hop chain: Alice -> Project Helios -> PostgreSQL16 -> eu-central-1.
    Querying 'Alice' with max_hops=3 traverses OpenIE REFERENCES bridges and
    surfaces the 3-hop target node with zero direct lexical overlap."""
    store = LiteMemoryStore(path=tmp_path / "openie_chain.json")
    fn1 = Function(
        id="fn_alice",
        name="Alice ownership",
        trigger=[FieldValue(desc="Alice leads Project Helios")],
    )
    fn2 = Function(
        id="fn_helios",
        name="Helios database",
        trigger=[FieldValue(desc="Project Helios runs on PostgreSQL16")],
    )
    fn3 = Function(
        id="fn_pg",
        name="Database hosting",
        trigger=[FieldValue(desc="PostgreSQL16 hosted in eu-central-1")],
    )
    fn4 = Function(
        id="fn_region",
        name="Regional compliance",
        trigger=[FieldValue(desc="eu-central-1 depends on Frankfurt KMS")],
    )
    for fn in (fn1, fn2, fn3, fn4):
        store.add(fn, None)

    report = build_openie_graph(store, complete_fn=None, allow_deterministic=True)
    assert report.triples_extracted >= 4
    assert report.edges_created >= 3
    assert report.entity_bridges >= 3
    assert report.facts_created >= 4

    graph = store.get_graph()
    ref_edges = {
        (e.source, e.target)
        for e in graph.edges
        if e.edge_type == EdgeType.REFERENCES.value
    }
    assert ("fn_alice", "fn_helios") in ref_edges
    assert ("fn_helios", "fn_pg") in ref_edges
    assert ("fn_pg", "fn_region") in ref_edges

    # Idempotency: second run creates zero duplicate edges.
    report2 = build_openie_graph(store, complete_fn=None, allow_deterministic=True)
    assert report2.edges_created == 0

    # 3-hop PPR graph search from 'Alice' reaches fn_helios (1 hop), fn_pg (2 hops),
    # and fn_region / Frankfurt KMS (3 hops) with zero lexical overlap!
    retriever = MultiPathRetriever(store)
    hits = retriever.graph_search("Alice", top_k=8, max_hops=3)
    hit_ids = [h.func_id for h in hits]
    assert "fn_alice" in hit_ids
    assert "fn_helios" in hit_ids
    assert "fn_pg" in hit_ids
    assert "fn_region" in hit_ids


def test_openie_write_time_and_sleep_time_service_wiring_and_hub_cap(tmp_path, monkeypatch):
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "openie_svc")
    cfg.llm.query_enhancement = False
    cfg.graph.openie_enabled = True
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        svc.write_text("Mina manages Quantum Billing.")
        svc.write_text("Quantum Billing depends on Stripe Ledger.")
        graph = svc.store.get_graph()
        assert any(
            any("openie" in ev for ev in (e.evidence or []))
            for e in graph.edges
        )
        monkeypatch.setenv("MEMPLEX_OPENIE_GRAPH", "1")
        sleep_report = SleepTimeAgent(svc).run_once()
        assert sleep_report["openie_graph"]["enabled"] is True
        assert sleep_report["openie_graph"]["nodes_scanned"] >= 2
    finally:
        svc.stop()

    # Hub-degree cap prevents dense hairball cliques on overly common entities.
    hub_store = LiteMemoryStore(path=tmp_path / "hub_cap.json")
    for i in range(24):
        hub_store.add(
            Function(
                id=f"hub_{i}",
                name=f"Service {i}",
                trigger=[FieldValue(desc=f"Service{i} uses CommonHub")],
            ),
            None,
        )
    hub_report = build_openie_graph(hub_store, allow_deterministic=True, persist_facts=False)
    assert hub_report.edges_created == 0


def test_openie_tenant_isolation_idempotency_coordinated_clauses_and_incremental_bridge(tmp_path):
    """Coordinated 'and' clauses extract both triples, tenants stay isolated,
    repeated runs create 0 facts/edges, write-time prioritizes target_functions past
    max_nodes, and incremental writes bridge against previously persisted LLM facts."""
    # Coordinated English clause no longer drops the second triple.
    coord = extract_triples_deterministic(
        "Project Alpha uses Redis and Project Beta uses Postgres."
    )
    coord_pairs = {
        (normalize_entity(t.subject), t.predicate, normalize_entity(t.object_)) for t in coord
    }
    assert ("project_alpha", "uses", "redis") in coord_pairs
    assert ("project_beta", "uses", "postgres") in coord_pairs

    # Multi-tenant isolation: zero cross-tenant bridges and zero fact overwrites.
    iso_store = LiteMemoryStore(path=tmp_path / "openie_iso.json")
    iso_store.add(
        Function(
            id="fa1",
            name="Tenant A Helios stack",
            trigger=[FieldValue(desc="Helios uses Redis")],
            tenant_id="tenant-a",
        ),
        None,
    )
    iso_store.add(
        Function(
            id="fb1",
            name="Tenant B Redis host",
            trigger=[FieldValue(desc="Redis runs on AWS")],
            tenant_id="tenant-b",
        ),
        None,
    )
    iso_store.add(
        Function(
            id="fb2",
            name="Tenant B Helios stack",
            trigger=[FieldValue(desc="Helios uses Redis")],
            tenant_id="tenant-b",
        ),
        None,
    )
    rep_iso = build_openie_graph(iso_store, allow_deterministic=True, persist_facts=True)
    assert rep_iso.edges_created == 1
    # Only fb2 -> fb1 (both tenant-b) may bridge; fa1 (tenant-a) MUST NOT link to tenant-b!
    edges = [(e.source, e.target) for e in iso_store.get_graph().edges]
    assert ("fb2", "fb1") in edges
    assert ("fa1", "fb1") not in edges
    assert ("fa1", "fb2") not in edges
    assert ("fb2", "fa1") not in edges
    # Both tenant-a and tenant-b keep separate OpenIE facts (no cross-tenant overwrite).
    facts = iso_store.list_facts()
    tenants_with_helios = {f.tenant_id for f in facts if f.domain == "openie" and "helios" in f.subject.lower()}
    assert tenants_with_helios == {"tenant-a", "tenant-b"}

    # Strict idempotency: second pass creates 0 edges and 0 facts.
    rep_iso2 = build_openie_graph(iso_store, allow_deterministic=True, persist_facts=True)
    assert rep_iso2.edges_created == 0
    assert rep_iso2.facts_created == 0

    # Write-time target_functions prioritized even when store exceeds max_nodes.
    cap_store = LiteMemoryStore(path=tmp_path / "openie_cap.json")
    for i in range(8):
        cap_store.add(Function(id=f"pad_{i:02d}", name=f"Plain note {i}"), None)
    fn_new = Function(id="fn_target", name="Orion uses Kafka")
    cap_store.add(fn_new, None)
    rep_cap = build_openie_graph(
        cap_store, allow_deterministic=True, max_nodes=4, target_functions=[fn_new]
    )
    assert rep_cap.facts_created == 1

    # Incremental write-time bridges new function against previously persisted LLM-only fact.
    inc_store = LiteMemoryStore(path=tmp_path / "openie_inc.json")
    fn_old = Function(id="fn_founder", name="Founder memo", trigger=[FieldValue(desc="Lin founded NovaCore")])
    inc_store.add(fn_old, None)
    llm_json = json.dumps(
        [{"subject": "Lin", "predicate": "founded", "object": "NovaCore", "confidence": 0.95}]
    )
    rep_old = build_openie_graph(
        inc_store,
        complete_fn=lambda _p: llm_json,
        allow_deterministic=False,
        persist_facts=True,
        target_functions=[fn_old],
    )
    assert rep_old.facts_created == 1

    fn_next = Function(id="fn_infra", name="NovaCore infra", trigger=[FieldValue(desc="NovaCore runs on Rust")])
    inc_store.add(fn_next, None)
    rep_next = build_openie_graph(
        inc_store,
        complete_fn=None,
        allow_deterministic=True,
        persist_facts=True,
        target_functions=[fn_next],
    )
    assert rep_next.edges_created >= 1
    assert any(
        e.source == "fn_founder" and e.target == "fn_infra"
        for e in inc_store.get_graph().edges
    )
