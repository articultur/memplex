"""ADR-013 F-series: cross-session entity hubs (product port of v13).

The v13 harness recipe (J 0.894 -> 0.916's largest single-pool lever):
materialize cross-session links as searchable records. Every entity or
recurring theme that spans sessions gets one hub whose text enumerates
the sessions (with dates and short quotes) mentioning it; counting and
list-everything questions then hit the pre-computed enumeration instead
of re-deriving it from raw turns at answer time. The controlled graph
experiment (arXiv 2601.01280) showed cross-session links at session
granularity beat flat memory by +13pp with the same answerer.

Product shape (maintenance pass, like premise_resolution/consolidation):

* Sessions are inferred from the paragraph layer: rows grouped by their
  ``source`` hint, ordered by first-seen timestamp, each summarized to
  the first 1,500 characters of joined text (same budget as the harness
  recipe).
* An LLM pass (``complete_fn``) lists recurring anchors in the frozen
  ``ENTITY || SESSIONS || EVIDENCE`` line format.
* Each anchor becomes a Function whose name leads with the entity (so
  lexical/semantic legs rank it whenever a question names the entity)
  and whose action field carries the enumeration. The id is derived
  from entity+sessions, so re-running the pass never duplicates hubs.
* No query-side gating in v1: the harness's type gating protected
  benchmark pools from hub noise; in the product the entity-leading
  name is the natural gate (questions that do not name the entity do
  not lexically hit the hub).

Disabled by default (``MEMPLEX_ENTITY_HUBS=1``); never raises into the
host.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from memplex.auth import LOCAL_DEVELOPMENT_SUBJECT_ID

logger = logging.getLogger(__name__)

_ENABLED_KEY = "MEMPLEX_ENTITY_HUBS"
_MODE_KEY = "MEMPLEX_ENTITY_HUBS_MODE"
_HUB_KEY = "entity_hub"
_MAX_SESSIONS = 24
_SESSION_CHAR_BUDGET = 1500
_MAX_HUBS = 40

_PROPER_PHRASE_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9'-]{2,}(?:\s+[A-Z][a-zA-Z0-9'-]{1,}){0,2})\b"
)
_CJK_ANCHOR_RE = re.compile(r"[\u4e00-\u9fff]{2,6}")
_HUB_STOP_ENTITIES = frozenset(
    {
        "user", "assistant", "system", "human", "agent", "session", "date",
        "today", "yesterday", "tomorrow", "monday", "tuesday", "wednesday",
        "thursday", "friday", "saturday", "sunday", "january", "february",
        "march", "april", "may", "june", "july", "august", "september",
        "october", "november", "december", "the", "this", "that", "there",
        "here", "what", "when", "where", "which", "who", "how", "why",
        "yes", "no", "okay", "sure", "thanks", "thank", "hello", "please",
        "goal", "outcome", "step", "page", "statictext", "button", "link",
    }
)
_CJK_STOP_ANCHORS = frozenset(
    {"用户", "助手", "今天", "明天", "昨天", "我们", "你们", "他们", "这个", "那个", "什么", "怎么", "可以", "需要", "已经", "但是", "因为", "所以"}
)

_EXTRACT_PROMPT = (
    "List every recurring cross-session anchor in the sessions below: "
    "named entities (person/place/item) AND recurring themes -- "
    "activities, obligations, purchases, errands, plans the user tracks "
    "across sessions (e.g. 'things to pick up', 'trip planning'). "
    "Counting and list-everything questions will use these, so include "
    "every item even if each appears in only ONE session when they "
    "belong to a shared theme. Output one line per anchor in exactly "
    "this format:\n"
    "ENTITY: <name> || SESSIONS: <comma-separated session numbers> || "
    "EVIDENCE: <one short verbatim quote per session>\n"
    "No other text.\n\n{corpus}"
)


@dataclass
class HubReport:
    """What one hub pass did; serializable to dict."""

    enabled: bool = False
    sessions: int = 0
    hubs: int = 0
    created: list[str] = field(default_factory=list)
    skipped_existing: int = 0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "sessions": self.sessions,
            "hubs": self.hubs,
            "created": self.created,
            "skipped_existing": self.skipped_existing,
            "note": self.note,
        }


def parse_hub_lines(text: str) -> list[dict[str, Any]]:
    """Parse the frozen ``ENTITY || SESSIONS || EVIDENCE`` output format."""
    parsed: list[dict[str, Any]] = []
    for line in text.splitlines():
        if "ENTITY:" not in line or "SESSIONS:" not in line:
            continue
        try:
            head, rest = line.split("SESSIONS:", 1)
            entity = head.split("ENTITY:", 1)[1].split("||")[0].strip()
            session_nums, evidence = rest.split("||", 1)
            nums = [
                int(n.strip())
                for n in session_nums.replace("EVIDENCE:", "").split(",")
                if n.strip().isdigit()
            ]
        except (ValueError, IndexError):
            continue
        if entity and nums:
            parsed.append(
                {
                    "entity": entity[:80],
                    "sessions": nums,
                    "evidence": evidence.strip()[:400],
                }
            )
    return parsed[:_MAX_HUBS]


def _session_group_key(row_id: str, row: dict[str, Any]) -> str:
    """Resolve the session bucket key for a paragraph row without collapsing plain writes."""
    origin = row.get("origin_session")
    if isinstance(origin, str) and origin.strip() and origin.strip() != LOCAL_DEVELOPMENT_SUBJECT_ID:
        return f"session:{origin.strip()[:200]}"
    provenance = row.get("provenance")
    doc_id = (
        provenance.get("source_document_id")
        if isinstance(provenance, dict)
        else None
    ) or row.get("capture_document_id")
    if isinstance(doc_id, str) and doc_id.strip():
        return f"doc:{doc_id.strip()[:200]}"
    source = str(row.get("source") or "").strip()[:200]
    if source:
        return f"source:{source}"
    return f"row:{row_id}"


def _sessions_from_paragraphs(
    paragraphs: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Group paragraph rows by session/document/source into chronologically ordered sessions."""
    by_group: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for row_id, row in paragraphs.items():
        if not isinstance(row, dict):
            continue
        if row.get("premise_superseded"):
            continue
        group_key = _session_group_key(row_id, row)
        by_group.setdefault(group_key, []).append((row_id, row))
    sessions: list[dict[str, Any]] = []
    for group_key, raw_pairs in by_group.items():
        pairs = sorted(raw_pairs, key=lambda p: (str(p[1].get("created_at") or ""), p[0]))
        rows = [row for _, row in pairs]
        first_ts = str(rows[0].get("created_at") or "")
        date = first_ts[:10]
        text = " | ".join(str(r.get("raw_text") or "") for r in rows)
        sessions.append(
            {
                "source": group_key,
                "date": date,
                "sort_ts": first_ts,
                "text": text[:_SESSION_CHAR_BUDGET],
                "row_ids": [row_id for row_id, _ in pairs],
            }
        )
    sessions.sort(key=lambda s: (s["sort_ts"], s["source"]))
    return sessions[:_MAX_SESSIONS]


def _extract_session_anchors(text: str) -> dict[str, str]:
    """Return ``{lower_key: display_label}`` candidate anchors in one session text."""
    anchors: dict[str, str] = {}
    for match in _PROPER_PHRASE_RE.finditer(text):
        phrase = match.group(1).strip(" '-\t\n")
        low = phrase.lower()
        words = low.split()
        if not phrase or low in _HUB_STOP_ENTITIES or all(w in _HUB_STOP_ENTITIES for w in words):
            continue
        if len(low) >= 3:
            anchors.setdefault(low, phrase[:80])
    for match in _CJK_ANCHOR_RE.finditer(text):
        run = match.group(0)
        if run not in _CJK_STOP_ANCHORS:
            anchors.setdefault(run, run)
    return anchors


def _quote_for_anchor(text: str, label: str) -> str:
    idx = text.lower().find(label.lower())
    if idx < 0:
        return text[:90].strip()
    start = max(0, idx - 30)
    end = min(len(text), idx + len(label) + 50)
    return text[start:end].strip().replace("\n", " ")


def extract_deterministic_hubs(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Zero-LLM fallback: identify recurring cross-session entities and themes."""
    if len(sessions) < 2:
        return []
    display_by_key: dict[str, str] = {}
    session_hits: dict[str, list[int]] = {}
    for idx, sess in enumerate(sessions):
        for key, label in _extract_session_anchors(str(sess.get("text") or "")).items():
            display_by_key.setdefault(key, label)
            session_hits.setdefault(key, []).append(idx)

    max_common = max(2, int(len(sessions) * 0.85))
    ranked: list[tuple[int, int, str, list[int]]] = []
    for key, nums in session_hits.items():
        if len(nums) < 2:
            continue
        if len(sessions) >= 5 and len(nums) > max_common:
            continue
        label = display_by_key[key]
        ranked.append((len(nums), len(label), label, nums))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2].lower()))

    records: list[dict[str, Any]] = []
    seen_labels: list[str] = []
    for _count, _length, label, nums in ranked:
        low = label.lower()
        if any(low in prev and len(prev) > len(low) for prev in seen_labels):
            continue
        seen_labels.append(low)
        quotes = [
            f"'{_quote_for_anchor(str(sessions[n].get('text') or ''), label)}'"
            for n in nums[:4]
        ]
        records.append(
            {
                "entity": label[:80],
                "sessions": nums,
                "evidence": " | ".join(quotes)[:400],
            }
        )
        if len(records) >= _MAX_HUBS:
            break
    return records


def _deterministic_mode_enabled(allow_deterministic: bool) -> bool:
    if allow_deterministic:
        return True
    mode = os.environ.get(_MODE_KEY, "").strip().lower()
    return mode in {"deterministic", "hybrid", "auto"}


def _resolve_paragraphs(store: Any) -> dict[str, dict[str, Any]] | None:
    """Resolve visible raw paragraphs via ``_paragraphs`` or ``list_paragraphs``."""
    direct = getattr(store, "_paragraphs", None)
    if isinstance(direct, dict):
        return direct
    list_fn = getattr(store, "list_paragraphs", None)
    if callable(list_fn):
        rows = list_fn()
        if isinstance(rows, dict):
            return dict(rows)
    return None


def _hub_exists(store: Any, node_id: str) -> bool:
    """Return True when *node_id* already exists in a Lite or PG store."""
    if node_id in getattr(store, "_functions", {}):
        return True
    get_fn = getattr(store, "get", None)
    if callable(get_fn):
        try:
            return get_fn(node_id) is not None
        except Exception as exc:  # noqa: BLE001 - fail-open idempotency check
            logger.debug("entity-hub lookup failed for %s: %s", node_id, exc)
    return False


def build_entity_hubs(
    store: Any,
    complete_fn: Any = None,
    *,
    force: bool = False,
    allow_deterministic: bool = False,
) -> HubReport:
    """Run one hub-building maintenance pass over *store*.

    *store* is any store exposing ``_paragraphs`` or ``list_paragraphs()``
    plus an ``add`` upsert; *complete_fn* is an optional LLM callable taking a
    prompt and returning text. When *complete_fn* is omitted and
    *allow_deterministic* (or ``MEMPLEX_ENTITY_HUBS_MODE=deterministic|hybrid``)
    is enabled, cross-session anchors are extracted deterministically without
    an external LLM. Facades without a paragraph layer make the pass a no-op
    (reported, never raised).
    """
    if not force and os.environ.get(_ENABLED_KEY) != "1":
        return HubReport(note=f"{_ENABLED_KEY}=1 required (off by default)")
    paragraphs = _resolve_paragraphs(store)
    if not isinstance(paragraphs, dict) or not paragraphs:
        return HubReport(enabled=True, note="no paragraph layer exposed")

    sessions = _sessions_from_paragraphs(paragraphs)
    if len(sessions) < 2:
        return HubReport(
            enabled=True,
            sessions=len(sessions),
            note="hubs need >= 2 sessions (source groups)",
        )

    if callable(complete_fn):
        numbered = [
            f"Session {i} [{s['date']}]: {s['text']}"
            for i, s in enumerate(sessions)
        ]
        corpus = "\n".join(numbered)[:28000]
        try:
            text = complete_fn(_EXTRACT_PROMPT.format(corpus=corpus))
        except Exception as exc:  # noqa: BLE001 - hubs are best-effort
            logger.debug("entity-hub extraction failed: %s", exc)
            return HubReport(enabled=True, sessions=len(sessions), note=f"extraction failed: {exc}")
        records = parse_hub_lines(text or "")
        note = ""
    elif _deterministic_mode_enabled(allow_deterministic):
        records = extract_deterministic_hubs(sessions)
        note = "deterministic"
    else:
        return HubReport(enabled=True, sessions=len(sessions), note="no_llm")

    report = HubReport(enabled=True, sessions=len(sessions), hubs=len(records), note=note)

    from memplex.models import FieldValue, Function, SourceType

    for record in records:
        entity = str(record["entity"])
        nums = [int(n) for n in record["sessions"]]
        node_id = "hub-" + hashlib.sha256(
            f"{entity}|{sorted(nums)}".encode()
        ).hexdigest()[:12]
        if _hub_exists(store, node_id):
            report.skipped_existing += 1
            continue
        first = sessions[nums[0]] if nums[0] < len(sessions) else None
        prefix = f"[{first['date']}] " if first and first.get("date") else ""
        body = (
            f"{prefix}Cross-session entity '{entity}' appears in sessions "
            f"{nums}. {record['evidence']}"
        )[:1500]
        hub = Function(
            id=node_id,
            name=entity,
            name_normalized=entity.lower(),
            domain="entity-hub",
            source_type=SourceType.WIKI,
            # ADR-013: hubs are cross-session conclusions the system
            # synthesized, not user-authored text — the lowest trust tier.
            trust_tier=1,
            action=[FieldValue(desc=body)],
        )
        hub.namespace = {_HUB_KEY: entity}
        # Derivation lineage (ADR-013): the hub's sources are the paragraph
        # rows from every session it enumerates; visibility clamps to the
        # most restrictive source, and revoking any source hides the hub.
        source_row_ids: list[str] = []
        for n in nums:
            if n < len(sessions):
                source_row_ids.extend(sessions[n].get("row_ids") or [])
        hub.source_paragraphs = source_row_ids
        if source_row_ids:
            from types import SimpleNamespace

            from memplex.authorization import AuthorizationGate

            source_views = [
                SimpleNamespace(
                    id=rid,
                    visibility=str(
                        paragraphs[rid].get("visibility") or "workspace"
                    ),
                )
                for rid in source_row_ids
                if rid in paragraphs
            ]
            if source_views:
                try:
                    AuthorizationGate.bind_derivation_lineage(
                        hub, source_views
                    )
                except (ValueError, TypeError) as exc:
                    logger.debug(
                        "entity-hub lineage bind failed for %s: %s", node_id, exc
                    )
        try:
            from memplex.models import SourceDocument

            store.add(hub, SourceDocument(type="hub_update", source_type=hub.source_type))
            report.created.append(node_id)
        except TypeError:
            # Duck-typed stores with a single-argument upsert (test doubles).
            add = getattr(store, "add", None)
            if callable(add):
                add(hub)
                report.created.append(node_id)
    return report
