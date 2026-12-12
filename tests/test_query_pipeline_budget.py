"""Regression tests for QueryPipeline._apply_token_budget oversized-hit handling."""

from __future__ import annotations

import os

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")
os.environ.setdefault("MEMPLEX_LLM_QUERY_ENHANCEMENT", "false")

import pytest

from memplex.config import MemplexConfig
from memplex.models import SearchResult
from memplex.query_pipeline import QueryPipeline
from memplex.service import MemplexService


def _hit(fid: str, summary: str, *, score: float = 1.0, token_estimate: int = 0) -> SearchResult:
    return SearchResult(
        func_id=fid,
        name=fid,
        domain="enterprise",
        relevance_score=score,
        summary=summary,
        token_estimate=token_estimate,
    )


def test_apply_token_budget_bounds_oversized_single_hit_preserving_head_and_tail():
    summary = "OPENING_CONTEXT: Q3 audit " + ("trajectory turn detail " * 1000) + " FINAL_DECISION: approved"
    original = _hit("session-1", summary)
    trace: dict = {"stages": []}

    kept, used, truncated = QueryPipeline._apply_token_budget([original], max_tokens=200, trace=trace)

    assert len(kept) == 1
    assert kept[0].func_id == "session-1"
    assert truncated is True
    assert 0 < used <= 200
    assert kept[0].token_estimate == used
    assert kept[0].token_estimate == len(kept[0].summary) // 4 + 1
    assert "OPENING_CONTEXT" in kept[0].summary
    assert "FINAL_DECISION: approved" in kept[0].summary
    assert original.summary == summary, "must not mutate caller's SearchResult summary in place"
    assert original.token_estimate == 0, "must not mutate caller's SearchResult token_estimate in place"
    assert trace["stages"][-1] == {
        "stage": "token_budget",
        "max_tokens": 200,
        "tokens_used": used,
        "truncated": True,
        "after": 1,
    }


def test_apply_token_budget_preserves_oversized_rank1_over_small_rank2():
    rank1 = _hit("top-session", "HEAD_MARKER " + ("A" * 20_000) + " TAIL_MARKER", score=0.99)
    rank2 = _hit("noise-hit", "short secondary snippet", score=0.10)

    kept, used, truncated = QueryPipeline._apply_token_budget([rank1, rank2], max_tokens=4000, trace=None)

    assert [h.func_id for h in kept] == ["top-session"]
    assert used == 4000
    assert truncated is True
    assert "HEAD_MARKER" in kept[0].summary
    assert "TAIL_MARKER" in kept[0].summary


@pytest.mark.parametrize("max_tokens", [1, 2, 3, 5, 6, 10, 50, 500])
def test_apply_token_budget_strict_upper_bound_across_boundary_budgets(max_tokens):
    hit = _hit("big", "ALPHA " + ("word " * 500) + " OMEGA")

    kept, used, truncated = QueryPipeline._apply_token_budget([hit], max_tokens=max_tokens, trace=None)

    assert len(kept) == 1
    assert truncated is True
    assert used <= max_tokens
    assert kept[0].token_estimate == len(kept[0].summary) // 4 + 1 == used


def test_apply_token_budget_greedy_packing_unlimited_empty_and_explicit_estimate():
    # Empty input.
    assert QueryPipeline._apply_token_budget([], max_tokens=100, trace=None) == ([], 0, False)

    # Unlimited (max_tokens=0).
    big = _hit("big", "X" * 20_000, token_estimate=5001)
    kept_unlim, used_unlim, trunc_unlim = QueryPipeline._apply_token_budget([big], max_tokens=0, trace=None)
    assert kept_unlim == [big]
    assert used_unlim == 5001
    assert trunc_unlim is False

    # Once rank-1 fits whole, subsequent oversized hits are skipped (not truncated)
    # and smaller later hits still pack greedily.
    r1 = _hit("r1", "A" * 400, score=0.9)  # 101 tokens
    r2 = _hit("r2", "B" * 8000, score=0.8)  # 2001 tokens
    r3 = _hit("r3", "C" * 400, score=0.7)  # 101 tokens
    kept, used, truncated = QueryPipeline._apply_token_budget([r1, r2, r3], max_tokens=250, trace=None)
    assert [h.func_id for h in kept] == ["r1", "r3"]
    assert used == 202
    assert truncated is True

    # An explicit non-summary token_estimate larger than max_tokens is never faked down.
    explicit = _hit("exp", "short summary", token_estimate=500)
    kept_exp, used_exp, trunc_exp = QueryPipeline._apply_token_budget([explicit], max_tokens=100, trace=None)
    assert kept_exp == []
    assert used_exp == 0
    assert trunc_exp is True


def test_service_query_preserves_oversized_single_memory_within_max_tokens(tmp_path):
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "oversized.json")
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        big_trajectory = (
            "Enterprise migration trajectory for ApolloDB cluster: "
            + ("step log verification checkpoint ok; " * 600)
            + " final cutover completed on eu-central-1."
        )
        svc.write_text(big_trajectory, source_type="text")

        result = svc.query("ApolloDB cluster cutover", top_k=5, max_tokens=200, explain=True)
        assert len(result.results) >= 1
        assert result.tokens_used <= 200
        assert result.truncated is True
        assert "ApolloDB" in result.results[0].summary
        assert "eu-central-1" in result.results[0].summary
    finally:
        svc.stop()


def test_apply_token_budget_query_anchors_middle_evidence_without_mutating_inputs():
    """Long enterprise trajectories often bury the answer in middle turns;
    when query terms match only the excised middle, preserve head + middle +
    tail strictly within max_tokens and never mutate input SearchResults."""
    summary = (
        "START_TICKET_001: investigation opened. "
        + ("routine health probe ok; " * 300)
        + " CRITICAL_RCA_9981: stale TLS certificate on edge-proxy caused 502s. "
        + ("routine health probe ok; " * 300)
        + " END_TICKET_001: resolved."
    )
    hit = _hit("traj-1", summary, token_estimate=0)
    dropped = _hit("traj-2", "secondary note", token_estimate=0)

    kept, used, truncated = QueryPipeline._apply_token_budget(
        [hit, dropped],
        max_tokens=120,
        trace=None,
        query="What was CRITICAL_RCA_9981?",
    )

    assert len(kept) == 1
    assert truncated is True
    assert 0 < used <= 120
    assert kept[0].token_estimate == len(kept[0].summary) // 4 + 1 == used
    assert "START_TICKET_001" in kept[0].summary
    assert "CRITICAL_RCA_9981" in kept[0].summary
    assert "END_TICKET_001" in kept[0].summary
    assert hit.token_estimate == 0
    assert hit.summary == summary
    assert dropped.token_estimate == 0


def test_excerpt_summary_for_query_preserves_head_and_densest_evidence_window():
    """Long distilled observations place form controls/options past char 1500
    and navigation chrome at the tail; query-anchored excerpting must preserve
    both the opening header and the densest matching window without exceeding
    max_chars."""
    summary = (
        "Procedure [traj#1]: Hardware Asset Form | url=servicenow.example/hw "
        + ("gridcell 'routine row value' | " * 90)
        + "tab 'Depreciation' | label 'Depreciated amount' | label 'Depreciation effective date' | "
        + ("nav link 'Home' | nav link 'Favorites' | " * 80)
    )
    query = "After opening a Hardware Asset record, what fields appear under Depreciation?"
    excerpt = QueryPipeline.excerpt_summary_for_query(summary, query, max_chars=1500)

    assert len(excerpt) <= 1500
    assert "Hardware Asset Form" in excerpt
    assert "Depreciated amount" in excerpt
    assert "Depreciation effective date" in excerpt
    # When query terms do not appear beyond head, fall back to leading max_chars (not tail chrome).
    fallback = QueryPipeline.excerpt_summary_for_query(summary, "unrelated zebra token", max_chars=1500)
    assert fallback == summary[:1500]
    assert QueryPipeline.excerpt_summary_for_query(summary, query, max_chars=0) == ""
    assert QueryPipeline.excerpt_summary_for_query("short", query, max_chars=1500) == "short"


def test_find_middle_anchor_prefers_densest_cluster_over_first_isolated_token():
    summary = (
        "OPENING_HEADER: session start. "
        + ("padding text block " * 80)
        + "isolated mention of certificate here. "
        + ("padding text block " * 120)
        + "CLUSTER_MATCH: tls certificate rotation policy expired edge proxy 502. "
        + ("padding text block " * 80)
        + "CLOSING_FOOTER: session end."
    )
    anchor = QueryPipeline._find_middle_anchor(
        summary,
        "tls certificate rotation policy expired edge proxy",
        head_limit=200,
        tail_start=len(summary) - 200,
    )
    assert anchor is not None
    cluster_idx = summary.index("CLUSTER_MATCH")
    assert abs(anchor - cluster_idx) < 120
