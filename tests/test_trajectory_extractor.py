"""Unit and end-to-end tests for P1 enterprise trajectory extraction."""

from __future__ import annotations

import os

os.environ.setdefault("MEMPLEX_STORAGE_BACKEND", "lite")
os.environ.setdefault("MEMPLEX_LLM_QUERY_ENHANCEMENT", "false")

from memplex.config import MemplexConfig
from memplex.models import SourceDocument, SourceType
from memplex.premise_resolution import resolve_premises
from memplex.processing.trajectory_extractor import (
    distill_observation,
    extract_trajectory_memories,
    is_trajectory_text,
    slice_trajectory_states,
)
from memplex.service import MemplexService

SAMPLE_TRAJECTORY = """[trajectory t-sn-42 env=servicenow] Goal: Update incident priority matrix and verify API webhook Outcome: Completed via Settings > Webhooks
[t-sn-42 @ https://sn.local/admin/incidents] action=click(button "Bulk Save") thought=Trying bulk save directly on incident grid obs=RootWebArea
generic
StaticText ""
button "Bulk Save"
alert "HTTP 403 Forbidden: Bulk Save does not work when legacy_mode is enabled; do not use Bulk Save before toggling legacy_mode."
api_version=2.4
[t-sn-42 @ https://sn.local/admin/settings] action=click(switch "legacy_mode") thought=Disable legacy mode and verify endpoint migration obs=heading "System Settings"
switch "legacy_mode"
StaticText "webhook_endpoint migrated from /v1/hooks to /v2/events"
StaticText "db_schema updated to v18"
"""


def test_is_trajectory_text_distinguishes_traces_from_prose() -> None:
    assert is_trajectory_text(SAMPLE_TRAJECTORY) is True
    assert is_trajectory_text(
        "[traj-1 @ https://app.example/form] action=type(email) thought=fill obs=textbox email"
    ) is True
    assert is_trajectory_text("Alice keeps a blue parrot named Kiwi.") is False
    assert is_trajectory_text("User: Where do I live?\nAssistant: Berlin.") is False
    assert (
        is_trajectory_text("Note: [alice@example.com] prefers dark mode and lives in Berlin.")
        is False
    )
    assert is_trajectory_text("[npm @ 10.2.0] requires Node 18 and pnpm 9.") is False
    assert is_trajectory_text("") is False


def test_distill_observation_drops_dom_chrome_and_keeps_errors_and_controls() -> None:
    noisy = (
        "RootWebArea\n"
        "generic\n"
        'StaticText ""\n'
        "LayoutTableRow\n"
        'button "Submit Order"\n'
        'alert "HTTP 422 Invalid tax_code: must not leave region empty"\n'
        "api_version=3.1"
    )
    distilled = distill_observation(noisy)
    assert "RootWebArea" not in distilled
    assert "LayoutTableRow" not in distilled
    assert "HTTP 422" in distilled
    assert "Submit Order" in distilled
    assert "api_version=3.1" in distilled


def test_extract_trajectory_memories_emits_procedure_gotcha_and_env_state() -> None:
    source = SourceDocument(type="text", content=SAMPLE_TRAJECTORY, source_type=SourceType.WIKI)
    slices = slice_trajectory_states(SAMPLE_TRAJECTORY)
    assert len(slices) == 2

    extracted = extract_trajectory_memories(SAMPLE_TRAJECTORY, source)
    domains = {fn.domain for fn in extracted.functions}
    assert "procedure" in domains
    assert "error-gotcha" in domains

    gotcha = next(fn for fn in extracted.functions if fn.domain == "error-gotcha")
    gotcha_body = " ".join(fv.desc for fv in gotcha.action)
    assert "403" in gotcha_body
    assert "do not use Bulk Save" in gotcha_body
    assert "Recovery/Next step" in gotcha_body
    assert "legacy_mode" in gotcha_body

    env_slots = {fact.namespace.get("env_slot"): fact.object_ for fact in extracted.facts}
    assert "servicenow:webhook_endpoint" in env_slots
    assert "/v2/events" in env_slots["servicenow:webhook_endpoint"]
    assert env_slots.get("servicenow:api_version") == "2.4"
    assert "v18" in env_slots.get("servicenow:db_schema", "")


def test_service_writes_and_recalls_trajectory_gotcha_and_supersedes_env_state(tmp_path) -> None:
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path)
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        v1_trace = (
            "[trajectory t-1 env=erp] Goal: Check billing webhook\n"
            "[t-1 @ https://erp.local/cfg] action=inspect thought=initial env "
            "obs=webhook_endpoint=https://erp.local/v1/billing\n"
            'alert "HTTP 500 error: Do not call /v1/billing with GET; use POST instead."'
        )
        v2_trace = (
            "[trajectory t-2 env=erp] Goal: Upgrade billing webhook\n"
            "[t-2 @ https://erp.local/cfg] action=save thought=endpoint upgraded "
            "obs=webhook_endpoint migrated from /v1/billing to https://erp.local/v2/billing"
        )
        svc.write_text(v1_trace, source_type="text")
        svc.write_text(v2_trace, source_type="text")

        # 1. Error/Gotcha query retrieves the explicit pitfall & workaround.
        gotcha_res = svc.query("What error happens when calling /v1/billing with GET?", top_k=5)
        joined_gotcha = "\n".join(r.summary for r in gotcha_res.results)
        assert "POST" in joined_gotcha or "Do not call" in joined_gotcha

        # 2. EnvState facts carry canonical env_slot so B1 premise resolution
        # pairs and supersedes the stale /v1/billing endpoint cleanly.
        env_facts = [
            f for f in svc.store.list_facts() if f.namespace.get("trajectory_kind") == "env_state"
        ]
        assert len(env_facts) >= 2
        superseded = resolve_premises(svc.store, lambda _prompt: "YES")
        assert superseded >= 1

        live_env_objects = [
            f.object_
            for f in svc.store.list_facts()
            if f.namespace.get("env_slot") == "erp:webhook_endpoint"
            and not f.namespace.get("premise_superseded")
            and f.invalid_at is None
        ]
        assert any("/v2/billing" in obj for obj in live_env_objects)
        assert not any("/v1/billing" in obj for obj in live_env_objects)
    finally:
        svc.stop()


def test_env_state_supersession_is_env_scoped_and_links_intra_trajectory_chain(tmp_path) -> None:
    """Regressions:
    1) Bracketed emails in prose must not hijack normal Fact/Preference extraction.
    2) EnvState supersession must scope by env_slot so prod never wipes staging,
       and stamps superseded_by on both intra-trajectory and cross-trajectory updates."""
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path)
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        # 1. Bracketed email stays regular prose, not a trajectory Procedure.
        prose = svc.write_text(
            "Contact [alice@example.com] — I prefer dark mode in the editor.",
            source_type="text",
        )
        assert not any(fn.domain == "procedure" for fn in prose.functions)
        assert prose.preferences

        # 2. Cross-env isolation + same-env superseded_by chain.
        staging_trace = (
            "[trajectory t-stg env=staging] Goal: Check staging API\n"
            "[t-stg @ https://stg.local/cfg] action=inspect obs=api_version=1.0"
        )
        prod_v1_trace = (
            "[trajectory t-prd-1 env=prod] Goal: Check prod API\n"
            "[t-prd-1 @ https://prd.local/cfg] action=inspect obs=api_version=2.0"
        )
        prod_v2_trace = (
            "[trajectory t-prd-2 env=prod] Goal: Upgrade prod API\n"
            "[t-prd-2 @ https://prd.local/cfg] action=deploy "
            "obs=api_version upgraded to 3.0"
        )
        svc.write_text(staging_trace, source_type="text")
        svc.write_text(prod_v1_trace, source_type="text")
        svc.write_text(prod_v2_trace, source_type="text")

        all_facts = svc.store.list_facts()
        staging_live = [
            f for f in all_facts if f.namespace.get("env_slot") == "staging:api_version" and f.invalid_at is None
        ]
        assert [f.object_ for f in staging_live] == ["1.0"], "prod update must not invalidate staging!"

        prod_facts = [f for f in all_facts if f.namespace.get("env_slot") == "prod:api_version"]
        prod_live = [f for f in prod_facts if f.invalid_at is None]
        prod_stale = [f for f in prod_facts if f.invalid_at is not None]
        assert [f.object_ for f in prod_live] == ["3.0"]
        assert len(prod_stale) == 1
        assert prod_stale[0].object_ == "2.0"
        assert prod_stale[0].namespace.get("superseded_by") == prod_live[0].id

        # 3. Intra-trajectory multi-step update links superseded_by directly.
        multi_step = (
            "[trajectory t-multi env=qa] Goal: Bump schema\n"
            "[t-multi @ https://qa.local/s1] action=check obs=db_schema=v10\n"
            "[t-multi @ https://qa.local/s2] action=migrate obs=db_schema updated to v11"
        )
        extracted = extract_trajectory_memories(
            multi_step, SourceDocument(type="text", content=multi_step, source_type=SourceType.WIKI)
        )
        qa_facts = [f for f in extracted.facts if f.namespace.get("env_slot") == "qa:db_schema"]
        assert len(qa_facts) == 2
        assert qa_facts[0].invalid_at is not None
        assert qa_facts[0].namespace.get("superseded_by") == qa_facts[1].id
        assert qa_facts[1].invalid_at is None
    finally:
        svc.stop()


def test_empty_action_and_thought_do_not_swallow_adjacent_fields() -> None:
    """Empty action= or thought= must parse as empty instead of swallowing the next field."""
    empty_action_text = (
        "[trajectory t-empty env=workarena]\n"
        "[t-empty @ https://sn.local/now/nav/ui/classic/params/target/vtb_task.do] "
        "action= thought=I will use Reports > View/Run. Next action: click link (URL: /kb) "
        "obs=heading 'Private Task'\nStaticText 'Follow Dashboard Retrieve Information protocol.'"
    )
    slices = slice_trajectory_states(empty_action_text)
    assert len(slices) == 1
    assert slices[0].action == ""
    assert "Next action: click link (URL: /kb)" in slices[0].thought
    assert "Dashboard Retrieve Information" in slices[0].observation

    extracted = extract_trajectory_memories(
        empty_action_text,
        SourceDocument(type="text", content=empty_action_text, source_type=SourceType.WIKI),
    )
    proc = next(fn for fn in extracted.functions if fn.domain == "procedure")
    proc_body = " ".join(fv.desc for fv in proc.action)
    assert "action=thought=" not in proc_body
    assert proc_body.count("thought=") == 1

    empty_thought_text = (
        "[trajectory t-empty-th env=workarena]\n"
        "[t-empty-th @ https://sn.local/list] action=click('a42') thought= obs=heading 'Incidents'"
    )
    slices2 = slice_trajectory_states(empty_thought_text)
    assert len(slices2) == 1
    assert slices2[0].action == "click('a42')"
    assert slices2[0].thought == ""


def test_env_extraction_rejects_dom_a11y_attrs_substrings_and_prose_fragments() -> None:
    """DOM/a11y boolean attributes, substring matches (multiselectable/portal/report),
    widget labels, and transient agent thought prose must not emit bogus env_state facts."""
    noisy_trace = (
        "[trajectory t-dom env=workarena]\n"
        "[t-dom @ https://sn.local/list?sysparm_table=vtb_task&sysparm_mode=edit] "
        "action=click('a60') "
        "thought=with Assignment group already set to Network; "
        "The filter condition is set to contains; "
        "The report chart is now visible; and currently set to starts with "
        "obs=RootWebArea 'Incidents | ServiceNow', focused\n"
        "\t[a60] listbox 'Search Incidents', visible, multiselectable=False, expanded=False, "
        "selected=False, checked=False, disabled=False, readonly=True, required=True, "
        "editable=False, clickable=True, live='polite', atomic=True, relevant='additions text', "
        "hasPopup='listbox', aria-expanded=False, aria-label='Filter'\n"
        "\t[a70] searchbox 'Search column: short description', clickable, visible\n"
        "\t[a71] button 'Remove next condition Table = incident', clickable, visible\n"
        "\tStaticText 'portal: ServiceNow Unified Navigation'\n"
        "\tStaticText 'report: #CAT001314192'\n"
        "\tStaticText 'Portfolios: active'\n"
        "\tStaticText 'webhook_endpoint migrated from /v1/hooks to /v2/events'\n"
    )
    extracted = extract_trajectory_memories(
        noisy_trace,
        SourceDocument(type="text", content=noisy_trace, source_type=SourceType.WIKI),
    )
    slots = {f.namespace.get("env_slot"): f.object_ for f in extracted.facts}
    assert slots == {"workarena:webhook_endpoint": "/v2/events"}


def test_workarena_a11y_distillation_strips_nav_chrome_and_preserves_main_content_recall(
    tmp_path,
) -> None:
    """Real-shape WorkArena/ServiceNow trajectories must strip ~1,500 chars of nav chrome,
    preserve substantive StaticText/form content within the top summary window, and never
    erase raw paragraphs via multiselectable or env-state supersession."""
    nav_chrome = (
        "RootWebArea 'Classic | Unified Navigation App | ServiceNow'\n"
        "\t[46] generic, live='assertive', atomic, relevant='additions text'\n"
        "\t[47] generic, live='polite', atomic, relevant='additions text'\n"
        "\t[55] navigation 'Global skip links', visible\n"
        "\t\t[56] link 'Skip to main content', clickable\n"
        "\t\t[57] link 'Open accessibility preferences', clickable\n"
        "\t[230] region 'There are 0 announcements displayed', visible, live='polite', relevant='additions text'\n"
        "\t[61] navigation 'Primary', visible\n"
        "\t\tnavigation 'Unpinned All menu', live='polite', relevant='additions text'\n"
        "\t\tnavigation 'Unpinned Favorites menu', live='polite', relevant='additions text'\n"
        "\t\tnavigation 'Unpinned History menu', live='polite', relevant='additions text'\n"
        "\t\tnavigation 'Unpinned Workspaces menu', live='polite', relevant='additions text'\n"
        "\t\t[65] button 'My ServiceNow landing page', clickable, visible, describedby='logo-tooltip'\n"
        "\t\t[66] image 'ServiceNow Service Management', visible\n"
        "\t\t[78] button 'All', clickable, visible, expanded=False\n"
        "\t\t[79] button 'Favorites', clickable, visible, expanded=False\n"
        "\t\t[80] button 'History', clickable, visible, expanded=False\n"
        "\t\t[108] search '', visible\n"
        "\t\t\t[112] combobox 'Search', clickable, visible, autocomplete='both', hasPopup='listbox', expanded=False\n"
        "\t\t\t[113] region '', live='polite', relevant='additions text'\n"
        "\t\t\t\tStaticText 'No exact match. Press Enter for full results.'\n"
        "\t\t\t[114] combobox 'Choose search context', clickable, visible, hasPopup='listbox', expanded=False\n"
        "\t\t[125] button 'Scope selectors', clickable, visible, expanded=False\n"
        "\t\t[132] button 'Sidebar discussions', clickable, visible, expanded=False\n"
        "\t\t[138] button 'Show help', clickable, visible, expanded=False\n"
        "\t\t[166] button 'Show notifications', clickable, visible, expanded=False\n"
        "\t\t[178] button 'Kyle Gray: available', clickable, visible, expanded=False"
    )
    kb_protocol_obs = (
        nav_chrome
        + "\n\t[195] main '', visible\n"
        + "\t\t[a] Iframe 'Main Content', visible\n"
        + "\t\t\tRootWebArea 'Company Protocols - Workload Rebalance - Knowledge Portal', focused\n"
        + "\t\t\t\t[a40] heading 'Workload Rebalance Protocol', visible\n"
        + "\t\t\t\t[a41] listbox 'Article options', visible, multiselectable=False, orientation='vertical'\n"
        + "\t\t\t\tStaticText '\\uf1b2'\n"
        + "\t\t\t\t[a50] paragraph ''\n"
        + "\t\t\t\t\tStaticText 'To rebalance workload between agents, first open the Reports module to inspect tag counts, then navigate to the Problems module to reassign tagged records.'\n"
        + "\t\t\t\t\tStaticText 'Always round calculations up to the next highest integer before submitting.'\n"
    )
    expense_obs = (
        nav_chrome
        + "\n\t[195] main '', visible\n"
        + "\t\t[a] Iframe 'Main Content', visible\n"
        + "\t\t\tRootWebArea 'Expense Line | ServiceNow', focused\n"
        + "\t\t\t\t[a60] listbox 'Expense fields', visible, multiselectable=False, orientation='vertical'\n"
        + "\t\t\t\t[a61] checkbox 'Inherited', clickable, visible, checked='false'\n"
        + "\t\t\t\t[a62] combobox 'Model category' value='Computer', clickable, visible, required, expanded=False\n"
        + "\t\t\t\tStaticText 'api_version=1.0'\n"
    )
    upgrade_obs = (
        nav_chrome
        + "\n\t[195] main '', visible\n"
        + "\t\t[a] Iframe 'Main Content', visible\n"
        + "\t\t\tRootWebArea 'System Settings | ServiceNow', focused\n"
        + "\t\t\t\tStaticText 'api_version upgraded to 2.0'\n"
    )

    distilled_kb = distill_observation(kb_protocol_obs)
    assert "Global skip links" not in distilled_kb
    assert "Skip to main content" not in distilled_kb
    assert "Unpinned All menu" not in distilled_kb
    assert "live='polite'" not in distilled_kb
    assert "\\uf1b2" not in distilled_kb
    assert "Reports module" in distilled_kb
    assert "Problems module" in distilled_kb
    assert "next highest integer" in distilled_kb

    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path)
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        long_url = (
            "https://workarenapublic14.service-now.com/kb/en/workload-rebalance"
            "?sys_kb_id=53aabdd62b227210de74f462fe91bf26&sysparm_stack=no"
            "&query=very_long_query_parameter_that_should_not_crowd_out_content"
        )
        svc.write_text(
            f"[trajectory t-kb env=workarena]\n[t-kb @ {long_url}] action= thought=Read company protocol obs={kb_protocol_obs}",
            source_type="text",
        )
        svc.write_text(
            f"[trajectory t-exp env=workarena]\n[t-exp @ https://workarenapublic14.service-now.com/fm_expense_line.do] action=click('a61') thought=Inspect Expense Line checkboxes obs={expense_obs}",
            source_type="text",
        )
        svc.write_text(
            f"[trajectory t-upg env=workarena]\n[t-upg @ https://workarenapublic14.service-now.com/sys_settings.do] action=save thought=Upgrade api version obs={upgrade_obs}",
            source_type="text",
        )

        # Neither multiselectable=False nor api_version env-state supersession may
        # mark the raw ServiceNow page paragraphs as historical.
        assert svc.store._historical_source_paragraphs() == set()
        assert not any(
            "multiselectable" in (f.namespace.get("env_slot") or "")
            for f in svc.store.list_facts()
        )

        # Legitimate env_state supersession still works cleanly on the Fact node itself.
        api_facts = [
            f for f in svc.store.list_facts() if f.namespace.get("env_slot") == "workarena:api_version"
        ]
        assert len(api_facts) == 2
        live_api = [f for f in api_facts if f.invalid_at is None]
        stale_api = [f for f in api_facts if f.invalid_at is not None]
        assert [f.object_ for f in live_api] == ["2.0"]
        assert [f.object_ for f in stale_api] == ["1.0"]

        # Retrieval surfaces main content within the first 1,500 chars of r.summary.
        kb_res = svc.query(
            "What two modules does our company workflow use to rebalance workload between agents?",
            top_k=5,
        )
        kb_top_cut = "\n".join(r.summary[:1500] for r in kb_res.results[:5])
        assert "Reports" in kb_top_cut and "Problems" in kb_top_cut

        exp_res = svc.query(
            "On an Expense Line record page which field has a checkbox next to it?",
            top_k=5,
        )
        exp_top_cut = "\n".join(r.summary[:1500] for r in exp_res.results[:5])
        assert "Inherited" in exp_top_cut

        # Distinct states on the same page must have unique name_normalized so
        # Lite add() and PostgreSQL normalized-name unique indexes never collide.
        step1 = (
            "[trajectory t-same env=workarena]\n"
            "[t-same @ https://sn.local/incidents] action=click('a1') thought=Open list "
            "obs=RootWebArea 'Incidents | ServiceNow'\n\tStaticText 'INC001'"
        )
        step2 = (
            "[trajectory t-same env=workarena]\n"
            "[t-same @ https://sn.local/incidents] action=click('a2') thought=Filter list "
            "obs=RootWebArea 'Incidents | ServiceNow'\n\tStaticText 'INC002'"
        )
        ext1 = extract_trajectory_memories(
            step1, SourceDocument(type="text", content=step1, source_type=SourceType.WIKI)
        )
        ext2 = extract_trajectory_memories(
            step2, SourceDocument(type="text", content=step2, source_type=SourceType.WIKI)
        )
        assert ext1.functions[0].name_normalized != ext2.functions[0].name_normalized
    finally:
        svc.stop()


def test_trajectory_extractor_handles_gotcha_collisions_in_body_goal_react_obs_and_tables() -> None:
    """Regressions found during adversarial review:
    1) Distinct gotchas sharing a 72-char snippet prefix must have unique name_normalized.
    2) Goal:/Outcome: inside a state's thought/obs must not hijack trajectory-level goal.
    3) ReAct 'Observation:' inside thought= must not split before structural obs=.
    4) Multi-line 'Step 1:' prose inside a [tid @ url] state must not split into extra slices.
    5) WebArena ARIA roles (group/spinbutton/LayoutTable/bare main), \\xa0 NBSP, and
       repeated short table cells (Low | Low | 5 - Planning) must survive cleanly."""
    # 1. Distinct gotchas sharing >72 chars of snippet prefix.
    long_err = "The information in this tab has been changed. This tab contains invalid data on field "
    g1 = (
        "[trajectory t-gotcha env=webarena]\n"
        f"[t-gotcha @ http://shop.local/tab1] action=click('a1') obs=alert '{long_err}SKU'"
    )
    g2 = (
        "[trajectory t-gotcha env=webarena]\n"
        f"[t-gotcha @ http://shop.local/tab2] action=click('a2') obs=alert '{long_err}Price'"
    )
    e1 = extract_trajectory_memories(g1, SourceDocument(type="text", content=g1, source_type=SourceType.WIKI))
    e2 = extract_trajectory_memories(g2, SourceDocument(type="text", content=g2, source_type=SourceType.WIKI))
    gotcha1 = next(f for f in e1.functions if f.domain == "error-gotcha")
    gotcha2 = next(f for f in e2.functions if f.domain == "error-gotcha")
    assert gotcha1.id != gotcha2.id
    assert gotcha1.name_normalized != gotcha2.name_normalized

    # 2, 3, 4. In-body Goal:, ReAct Observation: inside thought=, and Step 1: inside obs=.
    tricky = (
        "[trajectory t-tricky env=workarena]\n"
        "[t-tricky @ https://sn.local/kb/article] action=click('a5') "
        "thought=Observation: the page mentions Goal: keep SLA green. "
        "obs=RootWebArea 'Priority\\xa0Lookup | ServiceNow'\n"
        "\t[10] main\n"
        "\t\t[11] LayoutTable ''\n"
        "\t\t[12] group 'Matrix'\n"
        "\t\t[13] spinbutton 'Qty' value=1, valuemin=0, valuemax=10\n"
        "\t\tStaticText 'Impact'\n"
        "\t\tStaticText 'Low'\n"
        "\t\tStaticText 'Urgency'\n"
        "\t\tStaticText 'Low'\n"
        "\t\tStaticText 'Priority'\n"
        "\t\tStaticText '5 - Planning'\n"
        "\t\tStaticText 'Step 1: Open Reports'\n"
        "Step 2: Reassign in Problems"
    )
    slices = slice_trajectory_states(tricky)
    assert len(slices) == 1
    assert slices[0].goal == ""
    assert "Observation: the page mentions Goal: keep SLA green." in slices[0].thought
    obs = slices[0].observation
    assert "\\xa0" not in obs
    assert "LayoutTable" not in obs
    assert "[12]" not in obs and "[13]" not in obs
    assert "valuemin" not in obs
    # Repeated short table cell value "Low" appears twice (Impact=Low and Urgency=Low).
    assert obs.count("| Low |") >= 2 or obs.count("Low") >= 2
    assert "5 - Planning" in obs
    assert "Step 2: Reassign in Problems" in obs


def test_relation_backfill_procedure_diversity_and_session_exclusion_on_trajectories(tmp_path) -> None:
    """Regressions on QueryPipeline over unlinked trajectory corpora:
    1) QueryScope.RELATION ('Impact') backfills unused budget via rag_search instead of
       starving to 3 hits on an edge-less trajectory corpus.
    2) Repeated polling states of the same (trajectory_id, page_label) round-robin so
       distinct pages fit inside top_k and max_tokens.
    3) Counting queries ('how many stages') skip raw trajectory DOM dumps in session search."""
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path)
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        # Write 5 near-identical polling states of the same page plus 3 distinct target pages.
        for step in range(5):
            svc.write_text(
                f"[trajectory t-poll env=workarena]\n"
                f"[t-poll @ https://sn.local/dm] action=wait({step}) thought=Polling deletion job "
                f"obs=RootWebArea 'DM0001009 | ServiceNow'\n"
                f"\t[1] main ''\n"
                f"\t\tStaticText 'Data Management Deletion Jobs status in progress step {step} "
                + ("padding text " * 60)
                + "'",
                source_type="text",
            )
        svc.write_text(
            "[trajectory t-poll env=workarena]\n"
            "[t-poll @ https://sn.local/dm_done] action=refresh thought=Job finished "
            "obs=RootWebArea 'Deletion Complete | ServiceNow'\n"
            "\t[1] main ''\n"
            "\t\tStaticText 'Data Management Deletion Jobs completion code success'",
            source_type="text",
        )
        for idx in range(4):
            svc.write_text(
                f"[trajectory t-prob-{idx} env=workarena]\n"
                f"[t-prob-{idx} @ https://sn.local/prob/{idx}] action=select thought=Check Impact and Urgency "
                f"obs=RootWebArea 'Create Problem {idx} | ServiceNow'\n"
                f"\t[1] main ''\n"
                f"\t\tStaticText 'Problem form Impact Low Urgency Low Priority 5 - Planning case {idx}'",
                source_type="text",
            )
        svc.write_text(
            "[trajectory t-order env=workarena]\n"
            "[t-order @ https://sn.local/order] action=submit thought=Check MacBook order stages "
            "obs=RootWebArea 'Order Status | ServiceNow'\n"
            "\t[55] navigation 'Global skip links', visible\n"
            "\t\t[56] link 'Skip to main content', clickable\n"
            "\t[195] main ''\n"
            "\t\tStaticText 'MacBook order pipeline has seven remaining stages'",
            source_type="text",
        )

        # 1. RELATION query ('Impact') must not starve to <= 3 hits.
        rel = svc.query(
            "On the Create Problem form if Impact is Low and Urgency is Low what is Priority?",
            top_k=6,
            explain=True,
        )
        assert len(rel.results) >= 4
        assert any("5 - Planning" in r.summary for r in rel.results)

        # 2. Polling states must not occupy all top slots ahead of the completion page.
        dm = svc.query(
            "When Data Management Deletion Jobs completes what is the new field and value?",
            top_k=6,
        )
        top_names = [r.name for r in dm.results[:3]]
        assert any("Deletion Complete" in n for n in top_names)

        # 3. Counting query must surface distilled Procedure rather than raw nav-chrome dump.
        cnt = svc.query("After you place an order for a MacBook how many stages remain?", top_k=5)
        assert cnt.results
        assert "Global skip links" not in cnt.results[0].summary
        assert any("seven remaining stages" in r.summary for r in cnt.results)
    finally:
        svc.stop()


def test_distill_observation_compacts_large_tables_and_hoists_tail_overlays() -> None:
    """Large data tables must not push out tail dropdown menus or dialog checkboxes."""
    table_lines = [
        f"\t[r{i}] button 'Preview record: INC{i:06d}', clickable, visible\n"
        f"\t[l{i}] link 'Open record: INC{i:06d}', clickable, visible\n"
        f"\t[g{i}] gridcell 'Priority 3 - Moderate row {i} description text', visible"
        for i in range(120)
    ]
    raw_a11y = (
        "RootWebArea 'Incidents | ServiceNow'\n"
        "\t[1] main ''\n"
        + "\n".join(table_lines)
        + "\n\t[m1] menu 'Filters', visible\n"
        "\t\t[a807] menuitem 'Incident Mobile', visible\n"
        "\t\t[a808] menuitem 'Incident Portal', visible\n"
        "\t[d1] dialog 'Personalize List Columns', visible\n"
        "\t\t[a1962] checkbox 'Compact rows', clickable, checked='false'\n"
    )
    assert len(raw_a11y) > 15_000
    distilled = distill_observation(raw_a11y, max_chars=5600)
    assert len(distilled) <= 5600
    assert "Incident Mobile" in distilled
    assert "Incident Portal" in distilled
    assert "Compact rows" in distilled


def test_bid_resolution_runbook_autopsy_and_multimodal_visual_cues() -> None:
    """Action BID resolution, failure autopsy, backtrack-recovery, and visual cues."""
    trace = (
        "[trajectory t-runbook env=workarena] Goal: Offboard user and update expenses "
        "Outcome: failure\n"
        "[t-runbook @ https://sn.local/expenses] screenshot=screens/t-runbook/01.png "
        "visual_cue=Red banner showing unsaved record warning "
        "action=go_back() thought=Clicking Execute Now did not work; went back to save\n"
        "obs=[a108] button 'Update', clickable, visible\n"
        "[t-runbook @ https://sn.local/expenses] screenshot=screens/t-runbook/02.png "
        "action=click('a108') thought=Click Update to persist deletion\n"
        "obs=[a108] button 'Update', clickable, visible\n"
        "[t-runbook @ https://sn.local/hardware] screenshot=screens/t-runbook/03.png "
        "action=select_option('a60', 'assigned_to') thought=Switch search dropdown to Assigned to\n"
        "obs=[a60] combobox 'Search field selector' value='for text', visible\n"
    )
    source = SourceDocument(
        type="text",
        content=trace,
        source_type=SourceType.WIKI,
        vision={"page_type": "list_view", "components": [{"type": "chart", "label": "SLA Chart", "data": {"p95": "14h"}}]},
    )
    extracted = extract_trajectory_memories(trace, source, vision=source.vision)
    proc = next(fn for fn in extracted.functions if fn.domain == "procedure")
    proc_body = " ".join(fv.desc for fv in proc.action)
    assert "button 'Update'" in proc_body
    assert "combobox 'Search field selector'" in proc_body
    assert "Red banner showing unsaved record warning" in proc_body
    assert "SLA Chart" in proc_body
    assert "screens/t-runbook/01.png" in proc.namespace.get("screenshot_refs", "")

    gotchas = [fn for fn in extracted.functions if fn.domain == "error-gotcha"]
    gotcha_texts = "\n".join(fv.desc for fn in gotchas for fv in fn.action)
    assert "Recovery/Workaround" in gotcha_texts
    assert "button 'Update'" in gotcha_texts
    assert "Failure Autopsy" in gotcha_texts
    assert "combobox 'Search field selector'" in gotcha_texts


def test_continuation_chunks_filtered_from_session_evidence_and_image_vision_mapped(tmp_path) -> None:
    """\\n\\n-split trajectory chunks never leak into session_search; direct images map vision."""
    from memplex.core.engine import CoreEngine
    from memplex.processing.trajectory_extractor import is_trajectory_continuation_chunk

    assert is_trajectory_continuation_chunk(
        "[a1] button 'Submit'\n[a2] link 'Open record: INC001'\n[a3] gridcell 'Low'"
    )
    assert not is_trajectory_continuation_chunk(
        "User: I moved to Vienna last week.\nAssistant: Congratulations on the new flat!"
    )

    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "traj_cont.json")
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        # Multi-paragraph trajectory containing \\n\\n inside observation.
        multi_para_traj = (
            "[trajectory t-cont env=workarena] Goal: Inspect Incidents\n"
            "[t-cont @ https://sn.local/inc] action=click('a1') thought=Open list "
            "obs=[a1] button 'Filters'\n\n"
            "[a2] menuitem 'Incident Mobile'\n[a3] gridcell 'Active Incident Alpha'\n\n"
            "[a4] gridcell 'Active Incident Beta'\n[a5] link 'Open record: INC009'"
        )
        svc.write_text(multi_para_traj, source_type="text")
        assert svc.store._paragraphs
        assert all(row.get("is_trajectory") is True for row in svc.store._paragraphs.values())

        # Even a legacy untagged continuation row must be excluded from session_search.
        svc.store._paragraphs["legacy:cont:1"] = {
            "id": "legacy:cont:1",
            "raw_text": "[a10] button 'Filters'\n[a11] gridcell 'Active Incident Gamma'",
            "trust_tier": 4,
            "source": "text",
        }
        # Seed a second trajectory so top_k=2 has two distilled Procedures and no fallback fill.
        svc.write_text(
            "[trajectory t-cont-2 env=workarena] Goal: Close Active Incident\n"
            "[t-cont-2 @ https://sn.local/inc2] action=click('a9') thought=Resolve incident "
            "obs=[a9] button 'Resolve'\n\n[a12] gridcell 'Active Incident Delta'",
            source_type="text",
        )
        res = svc.query("How many Active Incident items are there?", top_k=2, explain=True)
        returned_ids = {r.func_id for r in res.results}
        assert "legacy:cont:1" not in returned_ids
        assert all(r.domain == "procedure" for r in res.results)
        session_paths = [
            p for p in (res.explanation or {}).get("retrieval", {}).get("paths", [])
            if p["name"] == "session"
        ]
        assert all(p["candidates"] == 0 for p in session_paths)
    finally:
        svc.stop()

    # Direct image file ingestion preserves extracted vision components as Functions.
    img_path = tmp_path / "shot.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    engine = CoreEngine()
    engine.image_extractor.set_ocr_provider(lambda _p: "ServiceNow Dashboard")
    engine.image_extractor.set_vision_provider(
        lambda _p: {
            "page_type": "dashboard",
            "layout": "two-column",
            "components": [{"type": "button", "label": "Execute Now", "function": "run_delete"}],
        }
    )
    img_extracted = engine.extract(SourceDocument(type="file", source_path=str(img_path)))
    assert any(fn.name == "Execute Now" for fn in img_extracted.functions)


def test_pre_action_bid_resolution_report_infeasible_and_single_slice_runbook() -> None:
    """Pre-action DOM resolves navigation BID clicks; report_infeasible & single-slice backtrack emit runbook gotchas."""
    from memplex.processing.trajectory_extractor import (
        _compact_table_rows,
        enrich_action_with_bids,
    )

    prev_obs = "\t[b469] button 'Look up value for field: Assignment group', visible"
    post_obs = "\t[c10] dialog 'Assignment Groups'"
    # Post-action DOM alone misses b469; pre-action DOM resolves it cleanly.
    assert "[target:" not in enrich_action_with_bids("click('b469')", post_obs)
    enriched = enrich_action_with_bids("click('b469')", prev_obs, fallback_obs=post_obs)
    assert "Look up value for field: Assignment group" in enriched

    # Multi-step trajectory resolves step 1's click against step 0's pre-action DOM.
    multi = (
        "[trajectory t-bid env=workarena] Goal: Assign group\n"
        "[t-bid @ https://sn.local/inc] action=noop() thought=Inspect form "
        f"obs={prev_obs}\n"
        "[t-bid @ https://sn.local/popup] action=click('b469') thought=Open group lookup "
        f"obs={post_obs}"
    )
    slices = slice_trajectory_states(multi)
    assert len(slices) == 2
    assert "Look up value for field: Assignment group" in slices[1].action

    # Single-slice backtrack thought and report_infeasible both emit Runbook / Failure Autopsy gotchas.
    single = (
        "[trajectory t-infeas env=workarena] Goal: Delete locked record\n"
        "[t-infeas @ https://sn.local/rec] action=report_infeasible('No delete button available') "
        "thought=Wrong menu opened, trying another approach instead "
        "obs=heading 'Locked Record'"
    )
    extracted = extract_trajectory_memories(
        single,
        SourceDocument(type="text", content=single, source_type=SourceType.WIKI),
    )
    gotchas = [f for f in extracted.functions if f.domain == "error-gotcha"]
    assert any("Runbook / Workaround" in g.name for g in gotchas)
    assert any("Infeasible action=report_infeasible" in (g.action[0].desc if g.action else "") for g in gotchas)

    # Large table compaction runs linearly and preserves trailing overlay after thousands of gridcells.
    big_table = [f"gridcell 'Row {i} payload value'" for i in range(1200)] + [
        "menuitem 'Export CSV'"
    ]
    compacted, overlays = _compact_table_rows(big_table, max_chars=2400)
    assert "menuitem 'Export CSV'" in compacted
    assert overlays == ["menuitem 'Export CSV'"]
    assert len(compacted) < len(big_table)


def test_identical_controls_at_distinct_visual_states_keep_independent_evidence():
    def procedure(page, shot):
        text = (
            "[trajectory repeat env=workarena]\n"
            f"[repeat @ https://desk.example/{page}] screenshot=shots/{shot}.png "
            "action=click(save) thought=save changes obs=button 'Save'"
        )
        source = SourceDocument(type="text", content=text, source_type=SourceType.WIKI)
        result = extract_trajectory_memories(text, source)
        return next(fn for fn in result.functions if fn.domain == "procedure")

    first = procedure("settings", "a")
    again = procedure("settings", "a")
    changed = procedure("settings", "b")
    elsewhere = procedure("profile", "a")
    assert first.id == again.id
    assert len({first.id, changed.id, elsewhere.id}) == 3
    assert len({first.name_normalized, changed.name_normalized, elsewhere.name_normalized}) == 3
    assert "shots/b.png" in changed.namespace["screenshot_refs"]
    assert "shots/a.png" not in changed.namespace["screenshot_refs"]
