"""Tests for Gap 2: native multimodal visual indexing, AgentRunbook reflection,
and lossless 25KB+ trajectory observation chunking."""

from __future__ import annotations

import json
import os
import struct
import zlib
from pathlib import Path

from memplex.config import MemplexConfig
from memplex.models import Fact
from memplex.processing.multimodal import (
    inspect_image_header,
    resolve_screenshot_path,
)
from memplex.processing.trajectory_extractor import distill_observation_chunks
from memplex.service import MemplexService
from memplex.sleep_time import SleepTimeAgent


def _make_png(width: int = 320, height: int = 180) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_row = b"\x00" + b"\x00\x80\xff" * width
    idat = zlib.compress(raw_row * height)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def test_native_multimodal_screenshot_indexing_traversal_guard_and_retrieval(
    tmp_path: Path, monkeypatch
):
    """Gap 2A: screenshots referenced in trajectories are natively inspected/OCR/vision-indexed
    at write time (without caller-provided source.vision), guarded against path traversal,
    and surfaced via SearchResult.visual_refs + MemplexService.resolve_visual_attachments."""
    screens_root = tmp_path / "web_screens"
    shot_file = screens_root / "traj42" / "0.png"
    shot_file.parent.mkdir(parents=True)
    shot_file.write_bytes(_make_png(320, 180))

    # Zero-dependency native header inspection works without Pillow.
    hdr = inspect_image_header(shot_file)
    assert hdr is not None
    assert (hdr.format, hdr.width, hdr.height, hdr.aspect_label) == ("png", 320, 180, "landscape")

    # Path traversal fails closed.
    assert resolve_screenshot_path("../../etc/passwd", screenshot_root=screens_root) is None
    assert resolve_screenshot_path("screenshots/traj42/0.png", screenshot_root=screens_root) == shot_file.resolve()

    monkeypatch.setenv("MEMPLEX_SCREENSHOT_ROOT", str(screens_root))
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "mm_store")
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        # Register external OCR & Vision providers on CoreEngine's ImageExtractor.
        svc._engine.image_extractor.set_ocr_provider(
            lambda _p: "Quarterly Revenue Chart: $4.8M Q3"
        )
        svc._engine.image_extractor.set_vision_provider(
            lambda _p, prompt=None: {
                "page_type": "analytics_dashboard",
                "layout": "two-column KPI board",
                "components": [
                    {"type": "chart", "label": "Revenue Trend", "data": "$4.8M Q3"},
                ],
            }
        )
        traj = (
            "[trajectory traj42 env=webarena-admin] Goal: inspect Q3 KPI dashboard Outcome: success\n"
            "[traj42 @ https://admin.example/kpi] screenshot=screenshots/traj42/0.png "
            "action=click('tab_q3') thought=check visual chart obs=heading 'Executive Overview'"
        )
        # Note: NO caller-supplied source.vision!
        svc.write_text(traj, source_type="text")

        # Visual/OCR text extracted natively from the screenshot is directly searchable!
        res = svc.query("Revenue Trend $4.8M Q3", top_k=5, explain=False)
        assert res.results
        assert any("screenshots/traj42/0.png" in r.visual_refs for r in res.results)
        assert any("320x180" in r.summary or "$4.8m" in r.summary.lower() for r in res.results)

        # First-class multimodal attachment resolution returns verified base64 PNG/JPEG.
        attachments = svc.resolve_visual_attachments(
            res.results,
            max_images=4,
            screenshot_root=screens_root,
            include_base64=True,
        )
        assert len(attachments) == 1
        assert attachments[0]["ref"] == "screenshots/traj42/0.png"
        assert attachments[0]["exists"] is True
        assert attachments[0]["width"] == 320
        assert attachments[0]["height"] == 180
        assert attachments[0]["media_type"] in {"image/png", "image/jpeg"}
        assert len(attachments[0]["base64"]) > 20
    finally:
        svc.stop()


def test_agentrunbook_cross_trajectory_reflection_and_env_state_reconciliation(
    tmp_path: Path, monkeypatch
):
    """Gap 2B: Cross-trajectory reflection synthesizes error-gotcha playbooks
    (comparing failed vs succeeded runs, both deterministic and LLM-backed),
    reconciles dynamic-environment slot drift across runs, and integrates with SleepTimeAgent."""
    cfg = MemplexConfig()
    cfg.storage.backend = "lite"
    cfg.storage.path = str(tmp_path / "runbook_store")
    cfg.llm.query_enhancement = False
    svc = MemplexService(config=cfg)
    svc.start()
    try:
        # Failed trajectory on ServiceNow incident closure workflow.
        svc.write_text(
            "[trajectory sn_fail_1 env=servicenow] Goal: close resolved incident INC009 Outcome: failure\n"
            "[sn_fail_1 @ https://sn.example/incident/1001] "
            "action=click('Delete Incident') thought=tried direct delete "
            "obs=alert '403 Forbidden: direct delete blocked by ACL policy'",
            source_type="text",
        )
        # Succeeded trajectory on same workflow/route family using Archive button.
        svc.write_text(
            "[trajectory sn_ok_1 env=servicenow] Goal: close resolved incident INC010 Outcome: success\n"
            "[sn_ok_1 @ https://sn.example/incident/1002] "
            "action=click('Resolve and Archive') thought=used archive transition "
            "obs=status 'Incident INC010 closed cleanly'",
            source_type="text",
        )

        # Dynamic environment drift across two timestamps for the same env_slot.
        svc.store.add_fact(
            Fact(
                id="env_old",
                name="EnvState servicenow:api_endpoint",
                domain="env-state",
                subject="api_endpoint",
                predicate="state",
                object_="/api/v1/legacy_tickets",
                namespace={
                    "trajectory_kind": "env_state",
                    "env_slot": "servicenow:api_endpoint",
                    "environment": "servicenow",
                },
                valid_from="2026-01-01T00:00:00+00:00",
                created_at="2026-01-01T00:00:00+00:00",
                updated_at="2026-01-01T00:00:00+00:00",
            )
        )
        svc.store.add_fact(
            Fact(
                id="env_new",
                name="EnvState servicenow:api_endpoint",
                domain="env-state",
                subject="api_endpoint",
                predicate="state",
                object_="/api/v2/incidents",
                namespace={
                    "trajectory_kind": "env_state",
                    "env_slot": "servicenow:api_endpoint",
                    "environment": "servicenow",
                },
                valid_from="2026-02-01T00:00:00+00:00",
                created_at="2026-02-01T00:00:00+00:00",
                updated_at="2026-02-01T00:00:00+00:00",
            )
        )

        # 1. Deterministic offline cross-trajectory reflection + env reconciliation.
        rep1 = svc.reflect_trajectories(complete_fn=None, allow_deterministic=True)
        assert rep1["trajectories_scanned"] >= 2
        assert rep1["groups_analyzed"] >= 1
        assert rep1["runbooks_created"] >= 2  # 1 gotcha runbook + 1 env transition runbook
        assert rep1["env_reconciliations"] == 1
        assert rep1["env_superseded"] == 1

        # Stale env_old is superseded and points to env_new.
        old_fact = svc.store.get_fact("env_old")
        assert old_fact is not None
        assert old_fact.invalid_at is not None
        assert old_fact.namespace.get("premise_superseded")
        assert old_fact.namespace.get("superseded_by") == "env_new"

        # Synthesized gotcha playbook captures both pitfall and verified workaround.
        rb_hits = svc.query("403 Forbidden delete incident workaround", top_k=5, explain=False)
        rb_joined = "\n".join(r.summary for r in rb_hits.results)
        assert "Resolve and Archive" in rb_joined

        # 2. Idempotency: re-running creates zero duplicate runbooks.
        rep2 = svc.reflect_trajectories(complete_fn=None, allow_deterministic=True)
        assert rep2["runbooks_created"] == 0
        assert rep2["env_superseded"] == 0

        # 3. LLM reflection path parses JSON playbooks cleanly & SleepTimeAgent hook runs.
        def fake_reflect_llm(prompt: str) -> str:
            if "FAILED / ERROR TRAJECTORIES" in prompt:
                return json.dumps(
                    [
                        {
                            "title": "ServiceNow ACL Delete Gotcha",
                            "trigger": "Closing ServiceNow incidents",
                            "pitfall": "Clicking Delete Incident triggers 403 Forbidden ACL rejection",
                            "workaround": "Use Resolve and Archive instead of Delete",
                            "confidence": 0.94,
                        }
                    ]
                )
            return "api_endpoint migrated from /api/v1/legacy_tickets to /api/v2/incidents."

        rep_llm = svc.reflect_trajectories(complete_fn=fake_reflect_llm)
        assert rep_llm["llm_used"] is True
        assert rep_llm["runbooks_created"] >= 1

        monkeypatch.setenv("MEMPLEX_RUNBOOK_REFLECTION", "1")
        sleep_rep = SleepTimeAgent(svc).run_once()
        assert sleep_rep["runbook_reflection"]["enabled"] is True
    finally:
        svc.stop()


def test_lossless_25kb_a11y_chunking_eliminates_lme2_cap_truncation():
    """Gap 2C: A 28KB ServiceNow-like accessibility tree loses zero distinct records
    across sequential chunks (vs hard truncation at LME2_A11Y_CAP=6000)."""
    before_embed_model = os.environ.get("MEMPLEX_EMBEDDING_MODEL")
    from scripts.run_lme_v2 import trajectory_to_texts

    # Importing run_lme_v2 must never mutate process-wide embedding env vars.
    assert os.environ.get("MEMPLEX_EMBEDDING_MODEL") == before_embed_model

    lines = ["RootWebArea 'ServiceNow Incident Queue'", "main"]
    # Build >28KB of distinct substantive rows + tail modal marker.
    for i in range(1, 240):
        lines.append(
            f"[r{i}] gridcell 'INC{i:05d}: Cluster node-{i:03d} latency threshold alert "
            f"assigned to platform-sre-squad-{i % 7} region=eu-west-{i % 3}'"
        )
    lines.append("[m999] dialog 'Approval Required: Change Request CHG999888'")
    lines.append("[b999] button 'Approve Final Rollout'")
    big_tree = "\n".join(lines)
    assert len(big_tree) > 25_000

    chunks = distill_observation_chunks(big_tree, chunk_chars=6000, max_chunks=6)
    assert len(chunks) >= 3
    joined = "\n".join(chunks)
    assert "INC00001" in joined
    assert "INC00120" in joined
    assert "INC00239" in joined
    assert "CHG999888" in joined
    assert "Approve Final Rollout" in joined
    # Continuation chunks repeat page title header for self-contained retrieval.
    assert "Page: ServiceNow Incident Queue" in chunks[1]

    # Short page stays 1 chunk (backward-compatible).
    short_chunks = distill_observation_chunks(
        "RootWebArea 'Simple Form'\nbutton 'Save'", chunk_chars=6000, max_chunks=6
    )
    assert len(short_chunks) == 1

    # scripts/run_lme_v2.py::trajectory_to_texts emits all chunks preserving [traj @ url].
    traj = {
        "id": "aa11bb22",
        "environment": "servicenow",
        "goal": "approve change request CHG999888",
        "outcome": "success",
        "states": [
            {
                "url": "https://sn.example/changes",
                "action": "click('b999')",
                "thought": "approve rollout",
                "accessibility_tree": big_tree,
                "screenshot": "screenshots/aa11bb22/0.png",
            }
        ],
    }
    texts = trajectory_to_texts(traj)
    assert len(texts) >= 4  # 1 header + >=3 state chunks
    all_text = "\n".join(texts)
    assert "CHG999888" in all_text
    assert "Approve Final Rollout" in all_text
    assert "screenshot=screenshots/aa11bb22/0.png" in texts[1]
    assert "[aa11bb22 @ https://sn.example/changes]" in texts[-1]


def test_gap2_security_multimodal_header_dedup_and_fact_visual_refs(tmp_path: Path):
    """Verify non-image exfiltration blocking, symlink target checks, JPEG SOS/WebP
    magic validation, alias deduplication, and Fact visual_refs attachment."""
    from memplex.models import SearchResult
    from memplex.processing.multimodal import resolve_visual_attachments
    from memplex.query_pipeline import QueryPipeline
    from memplex.storage.lite.store import LiteMemoryStore

    root = tmp_path / "screens"
    root.mkdir()
    outside = tmp_path / "outside_secret.png"
    outside.write_bytes(_make_png(16, 16))
    (root / ".env").write_text("SECRET=1", encoding="utf-8")
    secret_txt = tmp_path / "secret.txt"
    secret_txt.write_text("top-secret", encoding="utf-8")
    escape_link = root / "escape.png"
    escape_link.symlink_to(outside)
    non_img_link = tmp_path / "disguised.png"
    non_img_link.symlink_to(secret_txt)

    # Non-image inside root and symlink escapes fail closed.
    assert resolve_screenshot_path(".env", screenshot_root=root) is None
    assert resolve_screenshot_path("escape.png", screenshot_root=root) is None
    assert resolve_screenshot_path(str(non_img_link), screenshot_root=None) is None

    # JPEG SOS guard: fake SOF0 marker AFTER 0xFF 0xDA (SOS) must NOT be parsed as dimensions.
    fake_sos_jpeg = (
        b"\xff\xd8\xff\xda\x00\x02"
        + b"\xff\xc0\x00\x0b\x08\x01\x23\x04\x56\x03\x01\x11\x00"
        + b"\xff\xd9"
    )
    jpeg_path = root / "sos_only.jpg"
    jpeg_path.write_bytes(fake_sos_jpeg)
    hdr_j = inspect_image_header(jpeg_path)
    assert hdr_j is not None and hdr_j.format == "jpeg" and (hdr_j.width, hdr_j.height) == (0, 0)

    # Corrupt WebP VP8L missing 0x2F signature byte must return (0, 0).
    bad_webp = b"RIFF\x20\x00\x00\x00WEBPVP8L\x0c\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09"
    webp_path = root / "bad.webp"
    webp_path.write_bytes(bad_webp)
    hdr_w = inspect_image_header(webp_path)
    assert hdr_w is not None and hdr_w.format == "webp" and (hdr_w.width, hdr_w.height) == (0, 0)

    # Alias deduplication: 'screenshots/step1.png' and 'step1.png' refer to the same file.
    real_shot = root / "step1.png"
    real_shot.write_bytes(_make_png(64, 64))
    hits = [
        SearchResult(
            func_id="f1",
            name="f1",
            domain="procedure",
            relevance_score=0.9,
            summary="step 1",
            visual_refs=["screenshots/step1.png"],
        ),
        SearchResult(
            func_id="f2",
            name="f2",
            domain="procedure",
            relevance_score=0.8,
            summary="step 1 cont",
            visual_refs=["step1.png"],
        ),
    ]
    atts = resolve_visual_attachments(hits, screenshot_root=root, include_base64=True)
    assert len(atts) == 1

    # QueryPipeline._attach_visual_refs also inspects Fact nodes via store.get_fact.
    store = LiteMemoryStore(tmp_path / "fact_visual.json")
    store.add_fact(
        Fact(
            id="fact_shot",
            name="Fact with screenshot",
            domain="env-state",
            subject="status_banner",
            predicate="state",
            object_="degraded",
            namespace={"screenshot_refs": "screenshots/step1.png"},
        )
    )
    fact_hit = SearchResult(
        func_id="fact_shot", name="Fact with screenshot", domain="env-state", relevance_score=0.9, summary="degraded"
    )
    QueryPipeline._attach_visual_refs(store, [fact_hit])
    assert fact_hit.visual_refs == ["screenshots/step1.png"]

    # LME-V2 mm_medium images_for_summaries deduplicates repeated chunk screenshots & falls back.
    from scripts.run_lme_v2_mm_medium import images_for_summaries

    t_dir = root / "aa11bb22"
    t_dir.mkdir()
    (t_dir / "0.png").write_bytes(_make_png(32, 32))
    trajs = {
        "aa11bb22": {
            "states": [
                {"state_index": 0, "url": "https://x.test/p", "screenshot": "screenshots/aa11bb22/0.png"}
            ]
        }
    }
    imgs = images_for_summaries(
        ["[aa11bb22 @ https://x.test/p] chunk 1", "[aa11bb22 @ https://x.test/p] chunk 2"],
        trajs,
        max_images=4,
        root=root,
        visual_refs_per_hit=[["screenshots/missing.png"], ["screenshots/aa11bb22/0.png"]],
    )
    assert len(imgs) == 1


def test_gap2_reflection_tenant_isolation_timezone_order_and_multigen_env_supersede(tmp_path: Path):
    """Cross-tenant isolation, UTC timezone ordering, negated-error outcomes,
    multi-generation Env Transition superseding, and small-cap chunking bounds."""
    from memplex.models import FieldValue, Function
    from memplex.processing.runbook_reflection import reflect_trajectories
    from memplex.storage.lite.store import LiteMemoryStore

    store = LiteMemoryStore(tmp_path / "reflect_iso.json")
    # Tenant A failed trajectory, Tenant B succeeded trajectory on same route -> MUST NOT mix!
    store.add(
        Function(
            id="t_a_fail",
            name="Fail A",
            domain="procedure",
            trigger=[FieldValue(desc="close ticket | url=https://sn.example/incident/1")],
            action=[FieldValue(desc="action=click('Delete')")],
            benefit=[FieldValue(desc="Outcome: failure")],
            namespace={"trajectory_id": "ta1", "environment": "servicenow"},
            tenant_id="tenant-a",
        ),
        None,
    )
    store.add(
        Function(
            id="t_b_ok",
            name="Ok B",
            domain="procedure",
            trigger=[FieldValue(desc="close ticket | url=https://sn.example/incident/2")],
            action=[FieldValue(desc="action=click('Archive')")],
            benefit=[FieldValue(desc="Outcome: completed with no errors")],
            namespace={"trajectory_id": "tb1", "environment": "servicenow"},
            tenant_id="tenant-b",
        ),
        None,
    )
    # Tenant A & Tenant B env-state on same slot -> MUST NOT cross-supersede!
    store.add_fact(
        Fact(
            id="env_a",
            name="A host",
            domain="env-state",
            subject="db_host",
            predicate="state",
            object_="a.internal",
            namespace={"env_slot": "db_host"},
            valid_from="2026-01-01T10:00:00Z",
            tenant_id="tenant-a",
        )
    )
    store.add_fact(
        Fact(
            id="env_b",
            name="B host",
            domain="env-state",
            subject="db_host",
            predicate="state",
            object_="b.internal",
            namespace={"env_slot": "db_host"},
            valid_from="2026-01-01T11:00:00Z",
            tenant_id="tenant-b",
        )
    )
    iso_rep = reflect_trajectories(store)
    assert iso_rep.runbooks_created == 0
    assert iso_rep.env_superseded == 0
    assert not store.get_fact("env_a").namespace.get("premise_superseded")

    # Timezone ordering + multi-generation drift (v1 -> v2 -> v3):
    # 12:00+02:00 (= 10:00 UTC) is OLDER than 11:00+00:00 (= 11:00 UTC)!
    store.add_fact(
        Fact(
            id="ver_1",
            name="v1",
            domain="env-state",
            subject="api_ver",
            predicate="state",
            object_="v1",
            namespace={"env_slot": "api_ver"},
            valid_from="2026-01-01T12:00:00+02:00",
            tenant_id="tenant-c",
        )
    )
    store.add_fact(
        Fact(
            id="ver_2",
            name="v2",
            domain="env-state",
            subject="api_ver",
            predicate="state",
            object_="v2",
            namespace={"env_slot": "api_ver"},
            valid_from="2026-01-01T11:00:00+00:00",
            tenant_id="tenant-c",
        )
    )
    rep1 = reflect_trajectories(store)
    assert rep1.env_superseded == 1
    assert store.get_fact("ver_1").namespace.get("superseded_by") == "ver_2"
    assert not store.get_fact("ver_2").namespace.get("premise_superseded")
    first_env_rb_id = rep1.created_ids[0]

    # Generation 3 arrives -> ver_2 AND the first Env Transition runbook get superseded!
    store.add_fact(
        Fact(
            id="ver_3",
            name="v3",
            domain="env-state",
            subject="api_ver",
            predicate="state",
            object_="v3",
            namespace={"env_slot": "api_ver"},
            valid_from="2026-01-02T00:00:00+00:00",
            tenant_id="tenant-c",
        )
    )
    rep2 = reflect_trajectories(store)
    assert rep2.env_superseded == 1
    assert store.get_fact("ver_2").namespace.get("superseded_by") == "ver_3"
    old_rb = store.get(first_env_rb_id)
    assert old_rb is not None and old_rb.namespace.get("premise_superseded")

    # Small chunk_chars cap & overlay dedup in distill_observation_chunks.
    small_lines = ["RootWebArea 'Alert Board'"] + [
        f"[r{i}] gridcell 'Row {i:03d} payload value alpha beta gamma'" for i in range(40)
    ] + ["[d1] dialog 'Unique Confirmation Modal XYZ'"]
    small_chunks = distill_observation_chunks("\n".join(small_lines), chunk_chars=280, max_chunks=4)
    assert all(len(c) <= 280 for c in small_chunks)
    assert sum(c.count("Unique Confirmation Modal XYZ") for c in small_chunks) == 1


def test_runbook_reflection_strips_tid_hash_and_normalizes_urls(tmp_path: Path):
    """Route keys strip [tid#hash] / Procedure / Gotcha scaffolding, normalize
    ephemeral instance subdomains + percent-encoded sys_id/UUID/numeric URLs,
    extract real header goals (not 'env=...'), and stay invariant to backend ordering."""
    from memplex.models import FieldValue, Function, GraphData
    from memplex.processing.runbook_reflection import (
        _collect_trajectory_bundles,
        _extract_route_key,
        reflect_trajectories,
    )
    from memplex.storage.lite.store import LiteMemoryStore

    # 1. [tid#hash] & scaffolding stripping clusters matching workflows without false merges.
    wa_fail = Function(
        id="proc_8f0bcc",
        name='Procedure [00332982#8f0bcc]: Referring to company protocol "Work Assignment: Assign Incidents"',
        domain="procedure",
        trigger=[FieldValue(desc="env=workarena")],
        action=[FieldValue(desc='Goal: Referring to company protocol "Work Assignment: Assign Incidents"')],
        benefit=[FieldValue(desc="Outcome: failure")],
        namespace={"trajectory_kind": "procedure", "trajectory_id": "00332982", "environment": "workarena"},
    )
    wa_ok = Function(
        id="proc_d0b97c",
        name='Procedure [004dd314#d0b97c]: Referring to company protocol "Work Assignment: Assign Incidents"',
        domain="procedure",
        trigger=[FieldValue(desc="env=workarena")],
        action=[FieldValue(desc='Goal: Referring to company protocol "Work Assignment: Assign Incidents"')],
        benefit=[FieldValue(desc="Outcome: success")],
        namespace={"trajectory_kind": "procedure", "trajectory_id": "004dd314", "environment": "workarena"},
    )
    exp_ok = Function(
        id="proc_66eef2",
        name='Procedure [02ab1075#66eef2]: Referring to company protocol "Managing Your Existing Expenses"',
        domain="procedure",
        trigger=[FieldValue(desc="env=workarena")],
        action=[FieldValue(desc='Goal: Referring to company protocol "Managing Your Existing Expenses"')],
        benefit=[FieldValue(desc="Outcome: success")],
        namespace={"trajectory_kind": "procedure", "trajectory_id": "02ab1075", "environment": "workarena"},
    )
    assert _extract_route_key(wa_fail) == _extract_route_key(wa_ok) == "referring_company_protocol_work"
    assert _extract_route_key(exp_ok) == "referring_company_protocol_managing"

    # Gotcha prefixes, inline trajectory_id, and scaffolding-only fallbacks.
    gotcha_a = Function(
        id="g_a",
        name="DO NOT / Gotcha [00fde8f2#9f7920]: Allocate investments to maximize returns",
        domain="error-gotcha",
        trigger=[FieldValue(desc="env=workarena | 00fde8f2")],
        namespace={"trajectory_id": "00fde8f2", "environment": "workarena"},
    )
    gotcha_b = Function(
        id="g_b",
        name="Failure Autopsy / Gotcha [01ef7178#80a420]: Allocate investments to maximize returns",
        domain="error-gotcha",
        trigger=[FieldValue(desc="env=workarena | 01ef7178")],
        namespace={"trajectory_id": "01ef7178", "environment": "workarena"},
    )
    assert _extract_route_key(gotcha_a) == _extract_route_key(gotcha_b) == "allocate_investments_maximize_returns"

    scaffolding_only = Function(
        id="empty_meta",
        name="Procedure [00aa11bb#123456]:",
        domain="procedure",
        trigger=[FieldValue(desc="env=workarena")],
        namespace={"trajectory_id": "00aa11bb"},
    )
    assert _extract_route_key(scaffolding_only) == "general"
    non_id_tag = Function(
        id="urgent_fn",
        name="[URGENT] Close billing ticket",
        domain="procedure",
    )
    assert _extract_route_key(non_id_tag) == "urgent_close_billing_ticket"

    # 2. URL normalization: instance subdomains, %3F/%2F decoding, sys_id/UUID/numeric IDs.
    url_fn_14 = Function(
        id="u14",
        name="Procedure [t1#aaaaaa]: Task",
        domain="procedure",
        trigger=[
            FieldValue(
                desc=(
                    "env=workarena | url=https://workarenapublic14.service-now.com/"
                    "now/nav/ui/classic/params/target/vtb_task.do"
                    "%3Fsys_id%3D6c41e2692b4f7e50de74f462fe91bf5f"
                )
            )
        ],
        namespace={"trajectory_id": "t1", "environment": "workarena"},
    )
    url_fn_17 = Function(
        id="u17",
        name="Procedure [t2#bbbbbb]: Task",
        domain="procedure",
        trigger=[
            FieldValue(
                desc=(
                    "env=workarena | url=workarenapublic17.service-now.com/"
                    "now/nav/ui/classic/params/target%2Fvtb_task.do"
                    "%3Fsys_id%3Dcc010538938bb290cc31fa95dd03d6f4"
                )
            )
        ],
        namespace={"trajectory_id": "t2", "environment": "workarena"},
    )
    url_fn_double = Function(
        id="u_dbl",
        name="Procedure [t3#cccccc]: Task",
        domain="procedure",
        trigger=[
            FieldValue(
                desc=(
                    "url=https://empmassimo20.service-now.com/"
                    "now/nav/ui/classic/params/target%252Fvtb_task.do"
                    "%253Fsys_id%253D171a1f3e3bcbf2901eab3e0eb3e45aa4"
                )
            )
        ],
        namespace={"trajectory_id": "t3", "environment": "workarena"},
    )
    expected_sn = "service-now.com/now/nav/ui/classic/params/target/vtb_task.do"
    assert _extract_route_key(url_fn_14) == expected_sn
    assert _extract_route_key(url_fn_17) == expected_sn
    assert _extract_route_key(url_fn_double) == expected_sn

    # UUIDs, numeric IDs, trailing slashes, and semantic host/port preservation.
    uuid_a = Function(
        id="ua",
        name="A",
        domain="procedure",
        trigger=[
            FieldValue(
                desc="url=https://app01.corp.example/tickets/550e8400-e29b-41d4-a716-446655440000/edit/"
            )
        ],
    )
    uuid_b = Function(
        id="ub",
        name="B",
        domain="procedure",
        trigger=[
            FieldValue(desc="url=app99.corp.example/tickets/123456/edit")
        ],
    )
    assert _extract_route_key(uuid_a) == _extract_route_key(uuid_b) == "app.corp.example/tickets/:id/edit"

    # Distinct services with trailing digits MUST NOT collapse onto the bare apex domain,
    # while non-digit SaaS instance subdomains still normalize to the SaaS apex.
    billing1_fn = Function(
        id="b1",
        name="B1",
        domain="procedure",
        trigger=[FieldValue(desc="url=https://billing1.corp.com/status")],
    )
    auth2_fn = Function(
        id="a2",
        name="A2",
        domain="procedure",
        trigger=[FieldValue(desc="url=https://auth2.corp.com/status")],
    )
    sn_sandbox = Function(
        id="sn_sb",
        name="SB",
        domain="procedure",
        trigger=[
            FieldValue(
                desc="url=https://dev-sandbox.service-now.com/now/nav/ui/classic/params/target/vtb_task.do"
            )
        ],
    )
    assert _extract_route_key(billing1_fn) == "billing.corp.com/status"
    assert _extract_route_key(auth2_fn) == "auth.corp.com/status"
    assert _extract_route_key(sn_sandbox) == expected_sn

    # Malformed brackets, percent-encoded brackets, %23 in path, schemeless %3F, IPv6, %ZZ, Unicode.
    malformed_bracket = Function(
        id="bad_b",
        name="Procedure [t9#112233]: Recover bad bracket route",
        domain="procedure",
        trigger=[FieldValue(desc="url=https://foo[bar]/baz")],
        namespace={"trajectory_id": "t9"},
    )
    encoded_bracket = Function(
        id="enc_b",
        name="Encoded bracket",
        domain="procedure",
        trigger=[FieldValue(desc="url=foo%5B1%5D/bar")],
    )
    encoded_hash = Function(
        id="enc_h",
        name="Encoded hash",
        domain="procedure",
        trigger=[FieldValue(desc="url=https://example.com/path/%23tag/edit#section")],
    )
    schemeless_enc = Function(
        id="rel_enc",
        name="Rel enc",
        domain="procedure",
        trigger=[FieldValue(desc="url=incident.do%3Fsys_id%3Dabc123")],
    )
    ipv6_fn = Function(
        id="v6",
        name="IPv6",
        domain="procedure",
        trigger=[FieldValue(desc="url=http://[::1]:8080/api/123")],
    )
    bad_pct_unicode = Function(
        id="u8",
        name="U8",
        domain="procedure",
        trigger=[FieldValue(desc="url=https://example.com/用户/12345/%ZZ/设置")],
    )
    assert _extract_route_key(malformed_bracket) == "recover_bad_bracket_route"
    assert _extract_route_key(encoded_bracket) == "foo%5b1%5d/bar"
    assert _extract_route_key(encoded_hash) == "example.com/path/#tag/edit"
    assert _extract_route_key(schemeless_enc) == "incident.do"
    assert _extract_route_key(ipv6_fn) == "[::1]:8080/api/:id"
    assert _extract_route_key(bad_pct_unicode) == "example.com/用户/:id/%zz/设置"

    admin_fn = Function(
        id="adm", name="A", domain="procedure", trigger=[FieldValue(desc="url=https://admin.example.com/coffee/facade")]
    )
    billing_fn = Function(
        id="bil", name="B", domain="procedure", trigger=[FieldValue(desc="url=https://billing.example.com/coffee/facade")]
    )
    assert _extract_route_key(admin_fn) == "admin.example.com/coffee/facade"
    assert _extract_route_key(billing_fn) == "billing.example.com/coffee/facade"

    port_a = Function(
        id="pa", name="A", domain="procedure", trigger=[FieldValue(desc="url=http://localhost:9082/")]
    )
    port_b = Function(
        id="pb", name="B", domain="procedure", trigger=[FieldValue(desc="url=http://localhost:9083")]
    )
    ip_fn = Function(
        id="ip", name="IP", domain="procedure", trigger=[FieldValue(desc="url=http://10.0.0.1:8080/jobs/42")]
    )
    assert _extract_route_key(port_a) == "localhost:9082"
    assert _extract_route_key(port_b) == "localhost:9083"
    assert _extract_route_key(ip_fn) == "10.0.0.1:8080/jobs/:id"

    # 3. End-to-end clustering across instance hosts + order invariance (Lite vs Postgres DESC).
    store = LiteMemoryStore(tmp_path / "url_cluster.json")
    nodes = [
        wa_fail,
        Function(
            id="proc_fail_step",
            name="Procedure [00332982#111111]: Assign work",
            domain="procedure",
            trigger=[
                FieldValue(
                    desc=(
                        "env=workarena | url=workarenapublic14.service-now.com/"
                        "now/nav/ui/classic/params/target/vtb_task.do%3Fsys_id%3D6c41e2692b4f7e50de74f462fe91bf5f"
                    )
                )
            ],
            action=[FieldValue(desc="action=click('wrong_save') thought=save failed obs=alert 'ACL denied'")],
            namespace={"trajectory_kind": "procedure", "trajectory_id": "00332982", "environment": "workarena"},
        ),
        Function(
            id="gotcha_fail_step",
            name="Error / Pitfall [00332982#222222]: ACL denied",
            domain="error-gotcha",
            action=[FieldValue(desc="Error / Pitfall: ACL denied on wrong_save")],
            namespace={
                "trajectory_kind": "error_gotcha",
                "trajectory_id": "00332982",
                "environment": "workarena",
                "error_signature": "ACL denied on wrong_save",
            },
        ),
        wa_ok,
        Function(
            id="proc_ok_step",
            name="Procedure [004dd314#333333]: Assign work",
            domain="procedure",
            trigger=[
                FieldValue(
                    desc=(
                        "env=workarena | url=workarenapublic17.service-now.com/"
                        "now/nav/ui/classic/params/target/vtb_task.do%3Fsys_id%3D171a1f3e3bcbf2901eab3e0eb3e45aa4"
                    )
                )
            ],
            action=[FieldValue(desc="action=click('assign_button') thought=assigned obs=status 'Saved'")],
            namespace={"trajectory_kind": "procedure", "trajectory_id": "004dd314", "environment": "workarena"},
        ),
        exp_ok,
    ]
    store.merge(GraphData(nodes=nodes, edges=[]))

    fwd = _collect_trajectory_bundles(nodes)
    rev = _collect_trajectory_bundles(list(reversed(nodes)))
    assert [(b.trajectory_id, b.route_key, b.goal, b.actions) for b in fwd] == [
        (b.trajectory_id, b.route_key, b.goal, b.actions) for b in rev
    ]
    assert all(b.goal != "env=workarena" and "Referring to company protocol" in b.goal for b in fwd)

    rep1 = reflect_trajectories(store)
    assert rep1.trajectories_scanned == 3
    assert rep1.groups_analyzed == 1
    assert rep1.runbooks_created == 1
    rb = store.get(rep1.created_ids[0])
    assert rb is not None
    assert "Work Assignment" in rb.name
    assert "assign_button" in rb.action[0].desc
    assert "00332982" in rb.namespace.get("source_trajectories", "")
    assert "004dd314" in rb.namespace.get("source_trajectories", "")
    assert "02ab1075" not in rb.namespace.get("source_trajectories", "")

    rep2 = reflect_trajectories(store)
    assert rep2.runbooks_created == 0


def test_runbook_reflection_scans_over_2000_function_store_without_truncation(tmp_path: Path):
    """Stores with >2,000 Functions (typical of 50-100 multi-step WorkArena trajectories)
    must not drop tail trajectories or lose runbook idempotency."""
    from memplex.models import FieldValue, Function, GraphData
    from memplex.processing.runbook_reflection import reflect_trajectories
    from memplex.storage.lite.store import LiteMemoryStore

    store = LiteMemoryStore(tmp_path / "large_store.json")
    nodes: list[Function] = []
    # Seed 2,400 distractor Functions across 60 succeeded trajectories (40 steps each)
    # so the target workflow trajectories sit strictly past the legacy limit=2000 cutoff.
    for t_idx in range(60):
        tid = f"bg_{t_idx:04d}"
        for step in range(40):
            nodes.append(
                Function(
                    id=f"fn_{t_idx:04d}_{step:02d}",
                    name=f"Procedure [{tid}#{step:06x}]: Background task {t_idx}",
                    domain="procedure",
                    trigger=[FieldValue(desc="env=workarena")],
                    action=[FieldValue(desc=f"action=click('bg_{step}')")],
                    benefit=[FieldValue(desc="Outcome: success")] if step == 0 else [],
                    namespace={
                        "trajectory_kind": "procedure",
                        "trajectory_id": tid,
                        "environment": "workarena",
                    },
                )
            )

    # Append target failed + succeeded trajectories AFTER function #2,400.
    nodes.extend(
        [
            Function(
                id="tail_fail_hdr",
                name="Procedure [tailf001#aa11bb]: Allocate investments to maximize returns",
                domain="procedure",
                trigger=[FieldValue(desc="env=workarena")],
                action=[FieldValue(desc="Goal: Allocate investments to maximize returns")],
                benefit=[FieldValue(desc="Outcome: failure")],
                namespace={"trajectory_kind": "procedure", "trajectory_id": "tailf001", "environment": "workarena"},
            ),
            Function(
                id="tail_fail_step",
                name="Procedure [tailf001#aa11cc]: Submit form",
                domain="procedure",
                trigger=[
                    FieldValue(
                        desc="env=workarena | url=workarenapublic14.service-now.com/now/nav/ui/home"
                    )
                ],
                action=[FieldValue(desc="action=click('unexpanded_option')")],
                namespace={"trajectory_kind": "procedure", "trajectory_id": "tailf001", "environment": "workarena"},
            ),
            Function(
                id="tail_fail_err",
                name="Error / Pitfall [tailf001#aa11dd]: Listbox not expanded",
                domain="error-gotcha",
                action=[FieldValue(desc="Error / Pitfall: Option click failed while listbox closed")],
                namespace={
                    "trajectory_kind": "error_gotcha",
                    "trajectory_id": "tailf001",
                    "environment": "workarena",
                    "error_signature": "Option click failed while listbox closed",
                },
            ),
            Function(
                id="tail_ok_hdr",
                name="Procedure [tailok02#bb22cc]: Allocate investments to maximize returns",
                domain="procedure",
                trigger=[FieldValue(desc="env=workarena")],
                action=[FieldValue(desc="Goal: Allocate investments to maximize returns")],
                benefit=[FieldValue(desc="Outcome: success")],
                namespace={"trajectory_kind": "procedure", "trajectory_id": "tailok02", "environment": "workarena"},
            ),
            Function(
                id="tail_ok_step",
                name="Procedure [tailok02#bb22dd]: Submit form",
                domain="procedure",
                trigger=[
                    FieldValue(
                        desc="env=workarena | url=workarenapublic17.service-now.com/now/nav/ui/home"
                    )
                ],
                action=[FieldValue(desc="action=click('expand_listbox')")],
                namespace={"trajectory_kind": "procedure", "trajectory_id": "tailok02", "environment": "workarena"},
            ),
        ]
    )
    assert len(nodes) > 2400
    store.merge(GraphData(nodes=nodes, edges=[]))

    rep1 = reflect_trajectories(store, max_trajectories=100)
    assert rep1.trajectories_scanned == 62
    assert rep1.groups_analyzed == 1
    assert rep1.runbooks_created == 1
    rb = store.get(rep1.created_ids[0])
    assert rb is not None
    assert "expand_listbox" in rb.action[0].desc

    # Pass 2 remains strictly idempotent even though the new runbook sits past index 2,400.
    rep2 = reflect_trajectories(store, max_trajectories=100)
    assert rep2.trajectories_scanned == 62
    assert rep2.groups_analyzed == 1
    assert rep2.runbooks_created == 0

    # Store whose list_functions takes no ``limit`` parameter still succeeds via TypeError fallback.
    class _NoLimitStore:
        def __init__(self, funcs: list[Function]) -> None:
            self._funcs = list(funcs)
            self.merged: list[Function] = []

        def list_functions(self) -> list[Function]:
            return list(self._funcs)

        def merge(self, graph: GraphData) -> None:
            self.merged.extend(graph.nodes)

    no_limit = _NoLimitStore(nodes[-5:])
    rep_nl = reflect_trajectories(no_limit)
    assert rep_nl.trajectories_scanned == 2
    assert rep_nl.groups_analyzed == 1
    assert rep_nl.runbooks_created == 1
    assert len(no_limit.merged) == 1


def test_runbook_reflection_dedupes_errors_filters_non_actions_and_reconciles_rollbacks(
    tmp_path: Path,
):
    """Regression coverage for real-corpus runbook quality and env-state edge cases:
    - error_signature + Error/Pitfall action.desc must not duplicate in DO NOT / Pitfall
    - thought=/obs=/empty action= steps must not pollute failed actions or Verified Workaround
    - long (>180 char) actions and '|' inside button labels are extracted cleanly
    - header Outcome: takes precedence over intermediate step benefits
    - case-only env-state duplicates produce 0 drift; v1->v2->v1 rollbacks preserve full timeline."""
    from memplex.models import FieldValue, Function, GraphData
    from memplex.processing.runbook_reflection import (
        _collect_trajectory_bundles,
        reflect_trajectories,
    )
    from memplex.storage.lite.store import LiteMemoryStore

    store = LiteMemoryStore(tmp_path / "quality.json")
    long_action = (
        "send_msg_to_user('Completed full verification across all 12 incident records in queue "
        "and confirmed assignment group mapping matches policy table v3 with zero remaining items')"
    )
    assert len(long_action) > 160
    pipe_action = "click('a42') [target: button 'Save | Submit']"

    nodes = [
        # Failed trajectory: header declares failure; intermediate step has benign benefit;
        # has thought/obs-only steps, empty action=, and gotcha with overlapping error_signature.
        Function(
            id="qf_hdr",
            name="Procedure [qf001#aa1122]: Assign incidents to relevant agents",
            domain="procedure",
            trigger=[FieldValue(desc="env=workarena")],
            action=[FieldValue(desc="Goal: Assign incidents to relevant agents")],
            benefit=[FieldValue(desc="Outcome: failure")],
            namespace={"trajectory_kind": "procedure", "trajectory_id": "qf001", "environment": "workarena"},
        ),
        Function(
            id="qf_s1",
            name="Procedure [qf001#aa1123]: Step 1",
            domain="procedure",
            trigger=[FieldValue(desc="env=workarena | url=workarenapublic14.service-now.com/now/nav/ui/home")],
            action=[
                FieldValue(desc="thought=Opening global search first obs=Page: Home"),
                FieldValue(desc="@ workarenapublic14.service-now.com/home obs=[part 2/2] Page: Home"),
                FieldValue(desc="action= thought=No action taken on initial load obs=Page: Home"),
                FieldValue(desc="action=click('wrong_tab') thought=tried wrong tab obs=error"),
            ],
            benefit=[FieldValue(desc="Outcome: step loaded ok")],
            namespace={"trajectory_kind": "procedure", "trajectory_id": "qf001", "environment": "workarena"},
        ),
        Function(
            id="qf_g1",
            name="Error / Pitfall [qf001#aa1124]: Listbox collapsed",
            domain="error-gotcha",
            action=[
                FieldValue(
                    desc=(
                        "Error / Pitfall: Clicking option failed because listbox was collapsed; "
                        "Recovery/Workaround: use select_option instead"
                    )
                )
            ],
            namespace={
                "trajectory_kind": "error_gotcha",
                "trajectory_id": "qf001",
                "environment": "workarena",
                "error_signature": "Clicking option failed because listbox was collapsed",
            },
        ),
        # Succeeded trajectory with pipe-containing button label and >180-char action.
        Function(
            id="qs_hdr",
            name="Procedure [qs002#bb1122]: Assign incidents to relevant agents",
            domain="procedure",
            trigger=[FieldValue(desc="env=workarena")],
            action=[FieldValue(desc="Goal: Assign incidents to relevant agents")],
            benefit=[FieldValue(desc="Outcome: success")],
            namespace={"trajectory_kind": "procedure", "trajectory_id": "qs002", "environment": "workarena"},
        ),
        Function(
            id="qs_s1",
            name="Procedure [qs002#bb1123]: Step 1",
            domain="procedure",
            trigger=[FieldValue(desc="env=workarena | url=workarenapublic17.service-now.com/now/nav/ui/home")],
            action=[
                FieldValue(desc="thought=Will open KB first obs=Page: Task"),
                FieldValue(desc=f"action={pipe_action} thought=saving form obs=ok"),
                FieldValue(desc=f"action={long_action} thought=reporting obs=ok"),
            ],
            namespace={"trajectory_kind": "procedure", "trajectory_id": "qs002", "environment": "workarena"},
        ),
    ]
    store.merge(GraphData(nodes=nodes, edges=[]))

    bundles = {b.trajectory_id: b for b in _collect_trajectory_bundles(nodes)}
    assert bundles["qf001"].is_failed is True
    assert bundles["qf001"].outcome == "Outcome: failure"
    assert bundles["qf001"].actions == ["click('wrong_tab')"]
    assert len(bundles["qf001"].errors) == 1
    assert "select_option instead" in bundles["qf001"].errors[0]
    assert not bundles["qf001"].errors[0].startswith("Error / Pitfall:")
    assert bundles["qs002"].actions == [pipe_action, long_action[:160]]

    # Case-only env-state duplicate MUST NOT produce a bogus transition.
    store.add_fact(
        Fact(
            id="case_1",
            name="Case 1",
            domain="env-state",
            subject="mode",
            predicate="state",
            object_="Active",
            namespace={"env_slot": "svc:mode"},
            valid_from="2026-01-01T00:00:00Z",
        )
    )
    store.add_fact(
        Fact(
            id="case_2",
            name="Case 2",
            domain="env-state",
            subject="mode",
            predicate="state",
            object_="active",
            namespace={"env_slot": "svc:mode"},
            valid_from="2026-01-02T00:00:00Z",
        )
    )

    # Rollback v1 -> v2 -> v1 MUST preserve full chronological transition timeline.
    for fid, val, ts in (
        ("rb_1", "v1", "2026-01-01T00:00:00Z"),
        ("rb_2", "v2", "2026-01-02T00:00:00Z"),
        ("rb_3", "v1", "2026-01-03T00:00:00Z"),
    ):
        store.add_fact(
            Fact(
                id=fid,
                name=fid,
                domain="env-state",
                subject="release",
                predicate="state",
                object_=val,
                namespace={"env_slot": "svc:release"},
                valid_from=ts,
            )
        )

    rep1 = reflect_trajectories(store)
    assert rep1.trajectories_scanned == 2
    assert rep1.groups_analyzed == 1
    assert rep1.env_reconciliations == 1  # only svc:release, NOT svc:mode
    assert rep1.env_superseded == 1  # only rb_2 superseded
    assert rep1.runbooks_created == 2

    gotcha_rb = next(
        store.get(cid) for cid in rep1.created_ids if cid.startswith("runbook_")
    )
    assert gotcha_rb is not None
    desc = gotcha_rb.action[0].desc
    assert desc.count("Clicking option failed") == 1
    assert "thought=" not in desc
    assert "obs=" not in desc
    assert "Save | Submit" in desc
    assert "send_msg_to_user(" in desc

    env_rb = next(
        store.get(cid) for cid in rep1.created_ids if cid.startswith("envrunbook_")
    )
    assert env_rb is not None
    assert "v1 -> v2 -> v1" in env_rb.action[0].desc
    assert store.get_fact("rb_2").namespace.get("superseded_by") == "rb_3"
    assert not store.get_fact("case_1").namespace.get("premise_superseded")

    rep2 = reflect_trajectories(store)
    assert rep2.runbooks_created == 0
    assert rep2.env_reconciliations == 0
    assert rep2.env_superseded == 0
