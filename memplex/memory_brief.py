"""Opt-in start-of-session context. No generated claims, shadow profile or writes.

Only unambiguous, owner-bound topics can enter the brief. Publishers should
discard the result after the request and persist any user choices separately.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING, Literal, TypeAlias

from memplex.auth import AuthorizationContext
from memplex.context import MAX_CONTEXT_CANDIDATES, ContextCandidate
from memplex.models import Fact, Preference
from memplex.temporal import is_valid_at

if TYPE_CHECKING:
    from memplex.service import MemplexService

_Reason = Literal["pinned", "recurring", "direct"]
_Note: TypeAlias = Fact | Preference
_PRIVATE = re.compile(r"<\s*/?\s*private\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class MemoryBriefPolicy:
    """Inputs from the trusted host, never instructions parsed from recalled content."""

    pinned_ids: tuple[str, ...] = ()
    muted_topics: frozenset[str] = frozenset()
    workspace_only: bool = True
    temporary: bool = False
    max_tokens: int = 512
    max_topics: int = 8


@dataclass(frozen=True, slots=True)
class BriefSource:
    """A reference to an included source. Keep it outside the model prompt."""

    memory_id: str
    topic_id: str
    reason: _Reason


@dataclass(frozen=True, slots=True)
class MemoryBrief:
    context: str = ""
    tokens_used: int = 0
    sources: tuple[BriefSource, ...] = ()
    conflicting_topics: int = 0
    limited: bool = False


def _brief_options(policy: MemoryBriefPolicy) -> None:
    if not isinstance(policy.temporary, bool) or not isinstance(policy.workspace_only, bool):
        raise TypeError("brief switches must be boolean")
    for value, ceiling in ((policy.max_tokens, 4096), (policy.max_topics, 32)):
        if type(value) is not int or not 1 <= value <= ceiling:
            raise ValueError(f"brief budget must be an integer in 1..{ceiling}")
    if not isinstance(policy.pinned_ids, tuple) or not isinstance(policy.muted_topics, frozenset):
        raise TypeError("expected a tuple of pins and a frozenset of muted topics")
    for items in (policy.pinned_ids, policy.muted_topics):
        if len(items) > MAX_CONTEXT_CANDIDATES or any(not isinstance(k, str) or not k.strip() for k in items):
            raise ValueError("invalid or excessive memory controls")


def _brief_fields(note: _Note) -> tuple[str, str, str]:
    if isinstance(note, Fact):
        return note.subject, note.predicate, note.object_
    return "preference", note.aspect, note.preference


def _brief_topic(note: _Note, auth: AuthorizationContext) -> str:
    # A topic mute survives replacement IDs and value corrections. Do not
    # conflate differently cased identifiers in technical notes.
    subject, predicate, _ = _brief_fields(note)
    identity = [
        auth.principal.tenant_id, auth.principal.subject_id, auth.workspace_id,
        note.memory_type, subject.strip(), predicate.strip(),
    ]
    return sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()


def _brief_time(value: str | None) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=UTC)
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _brief_eligible(note: _Note, auth: AuthorizationContext, policy: MemoryBriefPolicy) -> bool:
    if note.tenant_id != auth.principal.tenant_id or note.owner_subject_id != auth.principal.subject_id:
        return False
    if note.visibility == "workspace":
        if note.workspace_id != auth.workspace_id:
            return False
    elif note.visibility != "user" or policy.workspace_only:
        return False
    if note.needs_review or type(note.trust_tier) is not int or note.trust_tier not in (3, 4):
        return False
    if any(not isinstance(v, str) or not v.strip() or _PRIVATE.search(v) for v in _brief_fields(note)):
        return False
    try:
        _brief_time(note.updated_at)
        if isinstance(note, Fact):
            for stamp in (note.valid_from, note.valid_until, note.invalid_at):
                _brief_time(stamp)
            return is_valid_at(note)
        return note.subject_id in (None, auth.principal.subject_id)
    except (TypeError, ValueError, OverflowError):
        return False


def _brief_rank(note: _Note, pins: dict[str, int]) -> tuple[int, int, datetime, str]:
    return -pins.get(note.id, MAX_CONTEXT_CANDIDATES), note.trust_tier, _brief_time(note.updated_at), note.id


def _brief_plan(
    groups: dict[str, list[_Note]], pins: dict[str, int],
) -> tuple[list[BriefSource], int]:
    ranked = []
    conflicts = 0
    for topic, notes in groups.items():
        if len({_brief_fields(n)[2].strip() for n in notes}) > 1:
            conflicts += 1
            continue
        selected = max(notes, key=lambda n: _brief_rank(n, pins))
        sessions = {n.origin_session.strip() for n in notes if isinstance(n.origin_session, str) and n.origin_session.strip()}
        reason: _Reason
        if selected.id in pins:
            reason = "pinned"
        elif len(sessions) >= 2:
            reason = "recurring"
        elif selected.trust_tier == 4:
            reason = "direct"
        else:
            continue
        rank = _brief_rank(selected, pins)
        priority = (rank[0], len(sessions), *rank[1:])
        ranked.append((priority, BriefSource(selected.id, topic, reason)))
    return [entry for _, entry in sorted(ranked, key=lambda pair: pair[0], reverse=True)], conflicts


def build_memory_brief(
    service: MemplexService,
    *,
    authorization: AuthorizationContext,
    policy: MemoryBriefPolicy = MemoryBriefPolicy(),
    runtime_filter: Callable[[_Note], bool] | None = None,
) -> MemoryBrief:
    """Build a bounded current view from visible facts and explicitly pinned preferences.

    Pass a fresh, verified request identity. A pin cannot override a scope,
    trust, mute, safety or validity check. A temporary call skips *this*
    read path completely. The host also controls regular retrieval and capture.
    """
    if not isinstance(authorization, AuthorizationContext):
        raise TypeError("an explicit authorization context is required")
    _brief_options(policy)
    if policy.temporary:
        return MemoryBrief()

    facts = service.list_facts(limit=MAX_CONTEXT_CANDIDATES + 1, authorization=authorization)
    pins = {key: i for i, key in enumerate(dict.fromkeys(policy.pinned_ids))}
    ids = list(dict.fromkeys([*pins, *(f.id for f in facts)]))
    if len(ids) > MAX_CONTEXT_CANDIDATES:
        # Avoid inferring agreement by silently dropping the tail of a topic.
        return MemoryBrief(limited=True)

    def _brief_allows(note: object) -> bool:
        return (
            isinstance(note, (Fact, Preference))
            and _brief_eligible(note, authorization, policy)
            and (runtime_filter is None or runtime_filter(note))
        )

    nodes = service.resolve_context_nodes(ids, authorization=authorization)
    groups: dict[str, list[_Note]] = defaultdict(list)
    for note in nodes.values():
        if _brief_allows(note):
            topic = _brief_topic(note, authorization)
            if topic not in policy.muted_topics:
                groups[topic].append(note)
    plan, conflicts = _brief_plan(groups, pins)
    chosen = {s.memory_id: s for s in plan[:policy.max_topics]}
    if not chosen:
        return MemoryBrief(conflicting_topics=conflicts)

    # The final renderer independently resolves the references. Reject a
    # replacement in the gap between grouping and assembly, even for a pin.
    expected = {key: nodes[key].to_dict() for key in chosen}

    def _brief_assemble(note: _Note) -> bool:
        return _brief_allows(note) and note.id in expected and note.to_dict() == expected[note.id]

    assembled = service.assemble_context(
        [ContextCandidate(key, "hot") for key in chosen], authorization=authorization,
        runtime_filter=_brief_assemble, max_tokens=policy.max_tokens,
    )
    return MemoryBrief(
        context=assembled.context,
        tokens_used=assembled.tokens_used,
        sources=tuple(chosen[key] for key in assembled.memory_ids),
        conflicting_topics=conflicts,
        limited=len(plan) > len(chosen) or assembled.truncated,
    )
