"""Conservative read-only selection of current personal state from visible evidence.

Canonical slots are recall hints. A slot collision alone does not establish
replacement. Neither facts nor source paragraphs are changed here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from memplex.models import SearchResult
from memplex.retrieval.session_evidence import asks_about_user, collection_subject
from memplex.temporal import PERSONAL_UPDATES, has_limited_scope, query_state_slots

_HISTORY = re.compile(
    r"\b(?:previous(?:ly)?|used to|earlier|before|ago|when|prior|former(?:ly)?|original(?:ly)?|"
    r"was|were|did|ever|then|past|history|between|as of|last (?:year|week|month)|in \d{4})\b"
    r"|以前|之前|过去|曾经|曾在|当时|原来|历史|去年|上个|那时|截至|哪年|何时|\d{4}年", re.IGNORECASE,
)
_UNCERTAIN = re.compile(
    r"[?？]|\b(?:if|would|might|may|could|should|will|plan(?:s|ning)?|consider(?:ing)?|"
    r"thinking of|want to|hope to|wish|not|never|maybe|possibly|also|second|additional|another|"
    r"temporary|temporarily|backup|visiting|visited|vacation|trial|friend|sister|brother|"
    r"partner|wife|husband|daughter|son|coworker|colleague|neighbor|neighbour|they|he|she|"
    r"said|says|example|formerly|previously|used to|assistant|agent)\b"
    r"|n['’]t\b|可能|准备|打算|想要|计划|如果|没[有搬换]|不[是想会]|假如|朋友|同事|另一个|也在|暂时|助手", re.IGNORECASE,
)
# Limit automatic selection to state changes with explicit personal evidence.
# An open-ended interest, a second possession or a related mention can coexist.
_CHANGE: dict[str, re.Pattern[str]] = {
    **PERSONAL_UPDATES,
    "personal:project": re.compile(r"^(?:all my focus is on|my (?:new )?(?:primary|main) project is now)\b", re.IGNORECASE),
    "personal:phone": re.compile(
        r"^(?:i )?(?:setting up|using|switched to) my new .{1,80}\b(?:main|primary)\b"
        r"|^我.{0,12}(?:手机|主力机).{0,8}(?:换成|改用)", re.IGNORECASE,
    ),
    "personal:banking": re.compile(r"^(?:i )?(?:moved|switched|transferred) (?:all )?my accounts? to\b", re.IGNORECASE),
    "personal:timezone": re.compile(
        r"^(?:i )?(?:fully )?(?:shifted|switched|moved) to .{1,70}\b(?:time ?zone|schedule|time)\b"
        r"|^我.{0,12}时区.{0,6}(?:切换到|改成|换成)", re.IGNORECASE,
    ),
    "personal:os": re.compile(
        r"^(?:i )?(?:reformatted|reinstalled|switched) (?:my laptop|my computer|everything|my system) (?:to|with)\b"
        r"|^我.{0,12}(?:操作系统|发行版).{0,8}(?:改用|换成|切换到)", re.IGNORECASE,
    ),
}


def historical_state_query(query: str) -> bool:
    return _HISTORY.search(query) is not None


def current_slot(query: str) -> str | None:
    """Do not resolve broad, historical, collective or multi-property questions."""
    if len(query) > 220 or not asks_about_user(query) or historical_state_query(query) or collection_subject(query):
        return None
    slots = query_state_slots(query)
    if len(slots) != 1 or slots[0] not in _CHANGE:
        return None
    if not re.search(
        r"\b(?:who|where|what|which)\b|哪|什么|谁|何处", query, re.IGNORECASE,
    ):
        return None
    if re.search(
        r"\b(?:compare|list|all|and|or|why|how|suggest|recommend|should|could|would|friends?|sisters?|"
        r"brothers?|wife|husband|coworkers?|colleagues?|partners?|daughters?|sons?|"
        r"work on|benefits?|products?|policy|policies|about)\b|朋友|家人|同事|如果|建议|应该|产品|福利",
        query, re.IGNORECASE,
    ):
        return None
    return slots[0]


def _source_time(node: Any) -> datetime | None:
    provenance = node.provenance or {}
    value = provenance.get("reference_datetime") or node.updated_at or node.created_at
    try:
        parsed = datetime.fromisoformat(str(value))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return None


def _statement(node: Any) -> str:
    # Preserve first-person syntax from the source instead of concatenating
    # the truncated display name with the full duplicate action.
    texts = [node.name or "", getattr(node, "preference", "") or ""]
    texts.extend(field.desc for field in getattr(node, "action", ()) if field.status == "active" and field.desc)
    return max(texts, key=len).strip()


@dataclass(frozen=True)
class CurrentEvidence:
    head: SearchResult
    older: frozenset[str]

    def prioritize(self, results: list[SearchResult]) -> list[SearchResult]:
        """Only reorder a surviving head. Never reintroduce a removed result."""
        head = next((hit for hit in results if hit.func_id == self.head.func_id), None)
        if head is None:
            return results
        return [head, *(hit for hit in results if hit.func_id != head.func_id and hit.func_id not in self.older)]


def choose_current(slot: str, candidates: list[tuple[Any, SearchResult]]) -> CurrentEvidence | None:
    """Resolve one unambiguous change within one authorized identity and visibility."""
    dated = [(ts, n, hit) for n, hit in candidates if (ts := _source_time(n)) is not None]
    if not dated or len(dated) != len(candidates):
        return None
    dated.sort(key=lambda item: item[0], reverse=True)
    stamp, newest, head = dated[0]
    statement = _statement(newest)
    if (not statement or len(statement) > 600 or _UNCERTAIN.search(statement)
            or has_limited_scope(statement) or not _CHANGE[slot].search(statement)):
        return None
    scope = (newest.tenant_id, newest.workspace_id, newest.owner_subject_id, newest.visibility)
    older: set[str] = set()
    for ts, node, _ in dated[1:]:
        if ts == stamp or node.trust_tier > newest.trust_tier:
            return None
        body = _statement(node)
        if (node.tenant_id, node.workspace_id, node.owner_subject_id, node.visibility) != scope:
            continue
        if _UNCERTAIN.search(body) or not (asks_about_user(body) or _CHANGE[slot].search(body)):
            continue
        older.add(node.id)
        older.update(node.source_paragraphs or ())
    older.difference_update(newest.source_paragraphs or ())
    return CurrentEvidence(head, frozenset(older))
