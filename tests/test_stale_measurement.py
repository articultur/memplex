"""A lexical mention in a new report is not a stale-source hit."""
import json
import sys

from scripts import stale_memory_eval as stale


def test_reports_sources_even_when_new_text_names_the_old_value(monkeypatch):
    monkeypatch.delenv("MEMPLEX_PREMISE_RESOLVE", raising=False)
    sample = ("Which editor do I use?", "I use Vim.",
              "I switched from Vim to Zed.", "Vim", "Zed")
    row = stale.run_scenario(0, *sample, complete_fn=lambda _: "YES")
    assert row["outcome"] == "both"
    assert row["old_source_hit"] is False
    assert row["new_source_hit"] is True
    assert row["stamped"] == 1


def test_eval_defaults_to_offline_and_separately_counts_controls(monkeypatch, tmp_path):
    monkeypatch.delenv("MEMPLEX_PREMISE_RESOLVE", raising=False)
    monkeypatch.setattr(stale, "SCENARIOS", stale.SCENARIOS[:1])
    monkeypatch.setattr(stale, "CONTROLS", stale.CONTROLS[:2])
    monkeypatch.setattr(stale, "_llm", lambda: (_ for _ in ()).throw(AssertionError("unexpected API")))
    monkeypatch.setattr(sys, "argv", ["stale_memory_eval.py", "--out", str(tmp_path)])
    assert stale.main() == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["n"] == 1
    assert summary["maintenance"] == "off"
    assert summary["controls"]["n"] == 2
    assert summary["controls"]["false_invalidation"] == 0
    assert summary["controls"]["retained"] == 2
    assert summary["source_resolved"] == 1
