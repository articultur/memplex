"""Bounded context assembly from current, authorized source snapshots.

The caller supplies candidates in priority order (hot first, then retrieval
rank). This leaf owns projection, current safety, complete wrappers and the
final character-based estimate. It never imports storage or host adapters.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from hashlib import sha256
from itertools import islice
from threading import Lock
from types import MappingProxyType
from typing import Any, Literal
from unicodedata import category

from memplex.capture_identity import is_captured
from memplex.llm.injection_guard import IndirectInjectionGuard, InjectionRiskRegistry
from memplex.models import (
    Fact,
    Function,
    Observation,
    Preference,
    QueryResult,
    SearchResult,
    SourceType,
)
from memplex.retrieval.session_evidence import (
    canonical_report_date,
    needs_source_dates,
    reading_guidance,
    report_source_key,
    transcript_header_date,
)
from memplex.temporal import is_valid_at

# Matches the existing model-facing retrieval candidate ceiling without a
# forbidden dependency on adapters. The service separately bounds lineage.
MAX_CONTEXT_CANDIDATES = 500


@dataclass(frozen=True)
class ContextCandidate:
    """A source reference, never a cached text or authorization copy."""

    memory_id: str
    origin: Literal["hot", "retrieval", "source_date"]


def retrieval_candidates(results: Sequence[SearchResult]) -> tuple[ContextCandidate, ...]:
    """Keep body and date references separate; neither caches rendered data."""
    primary = [ContextCandidate(hit.func_id, "retrieval") for hit in results]
    dates = dict.fromkeys(hit.report_date_reference for hit in results if hit.report_date_reference)
    return (*primary, *(ContextCandidate(ref, "source_date") for ref in dates))


@dataclass(frozen=True)
class ContextCacheKey:
    """Actual authorization identity and normalized query, without display defaults."""

    storage_namespace: str
    tenant_id: str
    subject_id: str
    workspace_id: str | None
    agent_id: str | None
    session_id: str | None
    normalized_query: str


def _valid_cached_candidates(value: Any) -> bool:
    """Reject historic rendered payloads and incompatible/body-bearing records."""
    return (
        type(value) is tuple and len(value) <= MAX_CONTEXT_CANDIDATES
        and all(
            type(candidate) is ContextCandidate
            and type(candidate.memory_id) is str
            and type(candidate.origin) is str
            and candidate.origin in {"hot", "retrieval", "source_date"}
            for candidate in value
        )
    )


class ContextCandidateCache:
    """Service-local bounded FIFO of source references, never rendered context.

    Replacing a key preserves its original FIFO age; pop consumes it. Input
    traversal/validation happens before locking. No source lookup, rendering,
    database or model work occurs under the cache lock.
    """

    def __init__(self, max_entries: int = 64) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = Lock()
        self._entries: dict[ContextCacheKey, tuple[ContextCandidate, ...]] = {}

    def put(self, key: ContextCacheKey, candidates: Sequence[ContextCandidate]) -> None:
        # islice bounds traversal even for a lazy/unbounded sequence; never
        # first materialize the whole input or call its potentially costly len.
        bounded = tuple(islice(candidates, MAX_CONTEXT_CANDIDATES))
        valid = _valid_cached_candidates(bounded)
        with self._lock:
            if not valid:
                self._entries.pop(key, None)
                return
            self._entries[key] = bounded
            while len(self._entries) > self._max_entries:
                del self._entries[next(iter(self._entries))]

    def pop(self, key: ContextCacheKey) -> tuple[ContextCandidate, ...] | None:
        with self._lock:
            candidates = self._entries.pop(key, None)
        return candidates if _valid_cached_candidates(candidates) else None

    def invalidate(self, memory_id: str | None = None) -> None:
        with self._lock:
            if memory_id is None:
                self._entries.clear()
                return
            for key, candidates in tuple(self._entries.items()):
                if not _valid_cached_candidates(candidates) or any(
                    candidate.memory_id == memory_id for candidate in candidates
                ):
                    del self._entries[key]


@dataclass(frozen=True)
class ContextFragment:
    """One accepted current snapshot projection, including its exact wrapper."""

    memory_id: str
    name: str
    domain: str
    # Historic raw sources may retain an unknown string (still LOW trust).
    source_type: Any
    context: str
    tokens_used: int
    source_reported_at: str | None = None


@dataclass(frozen=True)
class ContextAssembly:
    """Final model context; diagnostics contain aggregate reasons only."""

    context: str
    memory_ids: tuple[str, ...]
    tokens_used: int
    truncated: bool
    dropped: Mapping[str, int]
    fragments: tuple[ContextFragment, ...] = ()
    evidence_guidance: str = ""
    budget_omitted: tuple[ContextFragment, ...] = ()

    def outline(self, max_items: int = 20) -> tuple[dict[str, Any], ...]:
        """Layer-1 progressive-disclosure TOC over accepted/budget-trimmed fragments."""
        cap = max(0, int(max_items))
        if cap == 0:
            return ()
        entries: list[dict[str, Any]] = []
        for included, items in ((True, self.fragments), (False, self.budget_omitted)):
            for item in items:
                if len(entries) >= cap:
                    return tuple(entries)
                entry: dict[str, Any] = {
                    "id": item.memory_id,
                    "name": item.name,
                    "domain": item.domain,
                    "est_tokens": item.tokens_used,
                    "included": included,
                }
                if item.source_reported_at:
                    entry["source_reported_at"] = item.source_reported_at
                entries.append(entry)
        return tuple(entries)

    def for_question(
        self, query: str, max_tokens: int, *, reference_date: date | None = None,
    ) -> ContextAssembly:
        """Render dates within budget. Offline callers supply the question's calendar date."""
        if max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        if reference_date is not None and type(reference_date) is not date:
            raise TypeError("reference_date must be a calendar date")
        if self.tokens_used > max_tokens:
            kept: list[ContextFragment] = []
            trimmed: list[ContextFragment] = []
            body = ""
            for fragment in self.fragments:
                proposed = f"{body}\n\n{fragment.context}" if body else fragment.context
                if estimate_context_tokens(proposed) <= max_tokens:
                    kept.append(fragment)
                    body = proposed
                else:
                    trimmed.append(fragment)
            drops = Counter(self.dropped)
            removed = len(self.fragments) - len(kept)
            if removed:
                drops["budget"] += removed
            bounded = replace(self, context=body, memory_ids=tuple(f.memory_id for f in kept), fragments=tuple(kept),
                              tokens_used=estimate_context_tokens(body), truncated=self.truncated or bool(removed),
                              dropped=MappingProxyType(dict(drops)), evidence_guidance="",
                              budget_omitted=(*trimmed, *self.budget_omitted))
            return bounded.for_question(query, max_tokens, reference_date=reference_date)
        if not self.fragments:
            return self
        plain = "\n\n".join(f.context for f in self.fragments)
        if not needs_source_dates(query):
            return (replace(self, context=plain, tokens_used=estimate_context_tokens(plain), evidence_guidance="")
                    if self.context != plain else self)
        dates = {f.source_reported_at for f in self.fragments if f.source_reported_at}
        note = reading_guidance(query) if len(dates) > 1 else ""
        if dates and reference_date is not None:
            calendar = _calendar_view(self, query, reference_date, note, max_tokens)
            if calendar is not None:
                return calendar
        dated_parts = tuple(
            f"[Source reported {f.source_reported_at}]\n{f.context}" if f.source_reported_at else f.context
            for f in self.fragments
        )
        dated = "\n\n".join(dated_parts)
        if estimate_context_tokens(dated) <= max_tokens:
            return _render_reports(self, dated, note, max_tokens)
        prefix = _fit_dated_prefix(self, dated_parts, note, max_tokens)
        if prefix is None:
            return _render_reports(self, plain, note, max_tokens)
        return prefix


_INTERVAL = re.compile(
    r"\b(?:how many (?:days|weeks|months|years)|how (?:long|much time)|before|after|ago|order|"
    r"when|first|what (?:day|date|month)|between|earlier|more recently)\b"
    r"|之前|之后|时间顺序|先后|最早|多久|何时|哪[天年月]|(?:多少|几)(?:天|周|个月|年)",
    re.IGNORECASE,
)
_AS_OF = re.compile(r"\bas of\b|截至|截止", re.IGNORECASE)
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _calendar_position(reported: date, reference: date, chinese: bool) -> str:
    """Compare written calendar dates. No time zone shift or inferred event date."""
    delta = (reference - reported).days
    days = abs(delta)
    if chinese:
        weekday = "星期" + "一二三四五六日"[reported.weekday()]
        position = "提问当天" if not days else f"提问{'前' if delta > 0 else '后'} {days} 天"
        return f"{weekday}，{position}"
    weekday = _WEEKDAYS[reported.weekday()]
    if not days:
        return f"{weekday}, query day"
    duration = f"{days} day" + ("s" if days != 1 else "")
    if days % 7 == 0:
        duration += f" ({days // 7} week{'s' if days != 7 else ''})"
    return f"{weekday}, {duration} {'before' if delta > 0 else 'after'} query"


def _calendar_view(
    source: ContextAssembly, query: str, reference: date, note: str, budget: int,
) -> ContextAssembly | None:
    """Add calendar arithmetic outside quotes, subject to the existing evidence retention limit."""
    if not _INTERVAL.search(query) or _AS_OF.search(query):
        return None
    chinese = bool(re.search(r"[\u4e00-\u9fff]", query))
    guide = (
        "相对时间以每条记录的报告日期为基准。先确定事件日期，再比较或计算间隔。"
        "报告日期本身不能证明事件发生的时间。计算距今时长时使用提问日期。"
        if chinese else
        "Interpret relative times from each source's report date. Derive the event dates, then compare "
        "or subtract them. Report dates alone do not establish when events took place. "
        "Use the question date for elapsed time."
    )
    guide = f"{note}\n{guide}" if note else guide
    parts = []
    for fragment in source.fragments:
        stamp = canonical_report_date(fragment.source_reported_at)
        if stamp is None:
            parts.append(fragment.context)
            continue
        position = _calendar_position(date.fromisoformat(stamp[:10]), reference, chinese)
        parts.append(f"[Source reported {stamp}] [{position}]\n{fragment.context}")
    body = "\n\n".join(parts)
    if estimate_context_tokens(f"{guide}\n\n{body}") > budget:
        available = budget - estimate_context_tokens(f"{guide}\n\n")
        fitted = _fit_dated_prefix(source, tuple(parts), "", available)
        if fitted is None:
            return None
        source, body = fitted, fitted.context
    return _render_reports(source, body, guide, budget)


def _render_reports(assembly: ContextAssembly, text: str, note: str, budget: int) -> ContextAssembly:
    """Guidance is optional and can never displace evidence."""
    if note and estimate_context_tokens(f"{note}\n\n{text}") <= budget:
        text = f"{note}\n\n{text}"
    else:
        note = ""
    return replace(assembly, context=text, tokens_used=estimate_context_tokens(text), evidence_guidance=note)


def _fit_dated_prefix(
    assembly: ContextAssembly, parts: tuple[str, ...], note: str, budget: int,
) -> ContextAssembly | None:
    """Keep the dates of leading reports when a small tail crowds them out.

    Retain at least seven eighths of the original body, keep complete
    fragments in rank order and require a real comparison across dates.
    """
    length = sum(map(len, parts)) + 2 * (len(parts) - 1)
    plain_size = sum(len(f.context) for f in assembly.fragments)
    tail_size = 0
    for index in range(len(parts) - 1, 1, -1):
        tail_size += len(assembly.fragments[index].context)
        if tail_size * 8 > plain_size:
            return None
        length -= len(parts[index]) + 2
        if length // 4 + 1 > budget:
            continue
        kept, omitted = assembly.fragments[:index], assembly.fragments[index:]
        if len({f.source_reported_at for f in kept if f.source_reported_at}) < 2:
            return None
        drops = Counter(assembly.dropped)
        drops["budget"] += len(omitted)
        bounded = replace(
            assembly, fragments=kept, memory_ids=tuple(f.memory_id for f in kept),
            truncated=True, dropped=MappingProxyType(dict(drops)), budget_omitted=(*omitted, *assembly.budget_omitted),
        )
        return _render_reports(bounded, "\n\n".join(parts[:index]), note, budget)
    return None


def estimate_context_tokens(text: str) -> int:
    """Estimate characters, including all wrappers; not a model tokenizer."""
    return len(text) // 4 + 1 if text else 0


def _join_text(values: Sequence[Any], separator: str = " ") -> str:
    """Project only text, rejecting malformed model-visible fields."""
    parts: list[str] = []
    for value in values:
        if value is None:
            continue
        if not isinstance(value, str):
            raise TypeError("context text fields must be strings")
        if value.strip():
            parts.append(value.strip())
    return separator.join(parts)


def _verified_dialogue(node: Function, fields: list[str]) -> str | None:
    """Undo role grouping only when active text reconstructs the exact capture.

    A function's roles can split one answer across multiple fields and put
    the assistant before the request. Never fetch an old paragraph or recover
    deactivated text. If the order is ambiguous, keep the usual projection.
    """
    if not node.content_hash or not is_captured(node):
        return None
    users = [field for field in fields if field.startswith("User: ")]
    replies = [field for field in fields if field.startswith("Assistant: ")]
    if len(users) != 1 or len(replies) != 1:
        return None
    rest = [field for field in fields if not field.startswith(("User: ", "Assistant: "))]
    dialogue = users[0] + "\n" + " ".join([replies[0], *rest])
    if sha256(dialogue.encode()).hexdigest() != node.content_hash:
        return None
    title = "" if dialogue.startswith(node.name) else node.name
    return _join_text([title, node.domain, dialogue], "\n")


def current_node_text(node: Any) -> str:
    """Project the supported node's current body, excluding private metadata."""
    if isinstance(node, Function):
        fields = [
            value.desc
            for role in (node.trigger, node.condition, node.action, node.benefit)
            for value in role if value.status == "active"
        ]
        if dialogue := _verified_dialogue(node, fields):
            return dialogue
        # Rule-based captures can use the same text as both title and trigger.
        # Keep the first identical field and preserve the order of distinct fields.
        parts = (_join_text([value]) for value in (node.name, node.domain, *fields))
        return "\n".join(dict.fromkeys(part for part in parts if part))
    if isinstance(node, Fact):
        return _join_text([node.subject, node.predicate, node.object_]) or _join_text([node.name])
    if isinstance(node, Preference):
        # Direct captures can put the same utterance in both preference fields.
        parts = (_join_text([value]) for value in (node.aspect, node.preference))
        return " ".join(dict.fromkeys(part for part in parts if part)) or _join_text([node.name])
    if isinstance(node, Observation):
        return _join_text([node.event, node.context]) or _join_text([node.name])
    if getattr(node, "memory_type", None) == "paragraph":
        if getattr(node, "context_historical", False):
            return ""
        return _join_text([node.raw_text])
    return ""


class _SnapshotLookup:
    """The guard can only re-read the already-resolved current snapshot."""

    def __init__(self, nodes: Mapping[str, Any]) -> None:
        self._nodes = nodes

    def get(self, memory_id: str) -> Any:
        return self._nodes.get(memory_id)


def _candidate_ids(
    candidates: Sequence[ContextCandidate], dropped: Counter[str],
) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.origin == "source_date":
            continue
        memory_id = candidate.memory_id
        if memory_id in seen:
            dropped["duplicate"] += 1
        elif len(ids) >= MAX_CONTEXT_CANDIDATES:
            dropped["candidate_limit"] += 1
        else:
            seen.add(memory_id)
            ids.append(memory_id)
    return ids


def _reported_at(node: Any, source_dates: Mapping[tuple, set[str]]) -> str | None:
    if isinstance(node, Observation):
        return canonical_report_date(node.observed_at)
    if isinstance(node, Fact) and (node.provenance or {}).get("extraction") == "factual_capture_v1":
        return canonical_report_date(node.provenance.get("reference_datetime"))
    if getattr(node, "memory_type", "") == "paragraph" and source_dates:
        key = report_source_key(node.to_dict())
        stamps = source_dates.get(key, set()) if key is not None else set()
        return next(iter(stamps)) if len(stamps) == 1 else None
    return None


def _current_source_dates(refs: Sequence[str], nodes: Mapping[str, Any], *, allow: Callable[[Any], bool],
                          now: datetime, lookup: _SnapshotLookup, risk_registry: InjectionRiskRegistry | None) -> dict[tuple, set[str]]:
    dates: dict[tuple, set[str]] = {}
    for ref in refs:
        node = nodes.get(ref)
        if node is None or getattr(node, "memory_type", "") != "paragraph":
            continue
        fragment, _ = _current_fragment(ref, node, allow=allow, now=now, lookup=lookup, risk_registry=risk_registry)
        if fragment is not None and (stamp := transcript_header_date(node.raw_text)) and (key := report_source_key(node.to_dict())):
            dates.setdefault(key, set()).add(stamp)
    return dates


def _current_fragment(
    memory_id: str,
    node: Any,
    *,
    allow: Callable[[Any], bool],
    now: datetime,
    lookup: _SnapshotLookup,
    risk_registry: InjectionRiskRegistry | None,
) -> tuple[ContextFragment | None, str]:
    """Return a complete wrapper or one internal drop reason for this node."""
    try:
        if not memory_id or node is None or getattr(node, "id", None) != memory_id:
            return None, "missing"
        if not allow(node):
            return None, "denied"
        if isinstance(node, Fact) and not is_valid_at(node, now):
            return None, "expired"
        text = current_node_text(node)
        if not text:
            return None, "empty"
        name = _join_text([getattr(node, "name", "")])
        domain = _join_text([getattr(node, "domain", "")])
        source_type = getattr(node, "source_type", "wiki")
        if not isinstance(source_type, (SourceType, str)):
            raise TypeError("context source metadata must be immutable text or SourceType")
        # Public search also exposes these current metadata fields. Apply the
        # same framing/scanner boundary to that complete projected surface.
        projected = _join_text([
            name, domain, text,
            source_type.value if isinstance(source_type, SourceType) else source_type,
        ], "\n")
        # The existing scanner handles instruction attacks; also protect its
        # trusted framing from literal markers and header/control characters.
        if (any(char in "[]|\"'" or category(char) in {"Cc", "Cf", "Zl", "Zp"}
                for char in memory_id)
                or "[MEMORY START" in projected or "[MEMORY END]" in projected):
            return None, "unsafe"
        # Projection joins fields differently from the node's serialized
        # surface. Scan the exact model-visible body as well as retaining
        # the guard's complete-node and risk-registry decision below.
        if IndirectInjectionGuard.scan(projected):
            if risk_registry is not None:
                risk_registry.mark(memory_id)
            return None, "unsafe"
        result = SearchResult(
            func_id=memory_id, name="", domain="", relevance_score=0.0, summary=text,
        )
        fragment = IndirectInjectionGuard.filter_and_wrap(
            [result], lookup, risk_registry=risk_registry,
        )
        if not fragment:
            return None, "unsafe"
        return ContextFragment(
            memory_id=memory_id,
            name=name, domain=domain,
            source_type=source_type,
            context=fragment, tokens_used=estimate_context_tokens(fragment),
        ), ""
    except Exception:  # noqa: BLE001 - one malformed or unreadable node fails closed
        return None, "lookup_error"


def assemble_context(
    candidates: Sequence[ContextCandidate],
    *,
    resolve: Callable[[Sequence[str]], Mapping[str, Any]],
    allow: Callable[[Any], bool],
    max_tokens: int,
    now: datetime,
    risk_registry: InjectionRiskRegistry | None = None,
) -> ContextAssembly:
    """Resolve once, render current sources, and admit only whole fragments.

    Resolver failures propagate: a whole-service storage error is never
    disguised as a successful cached recall. Individual malformed nodes are
    omitted. Oversized fragments do not prevent later smaller ones fitting.
    """
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    dropped: Counter[str] = Counter()
    ids = _candidate_ids(candidates, dropped)
    refs = dict.fromkeys(c.memory_id for c in islice(candidates, MAX_CONTEXT_CANDIDATES) if c.origin == "source_date")
    read_ids = list(islice(dict.fromkeys([*ids, *refs]), MAX_CONTEXT_CANDIDATES))
    nodes = dict(resolve(read_ids)) if ids else {}
    lookup = _SnapshotLookup(nodes)
    dates = _current_source_dates(tuple(refs), nodes, allow=allow, now=now, lookup=lookup, risk_registry=risk_registry)
    context_chars = 0
    fragments: list[ContextFragment] = []
    omitted_for_budget: list[ContextFragment] = []
    for memory_id in ids:
        fragment, reason = _current_fragment(
            memory_id, nodes.get(memory_id), allow=allow, now=now,
            lookup=lookup, risk_registry=risk_registry,
        )
        if fragment is None:
            dropped[reason] += 1
            continue
        stamp = _reported_at(nodes[memory_id], dates)
        stamped = replace(fragment, source_reported_at=stamp) if stamp else fragment
        proposed_chars = context_chars + (2 if fragments else 0) + len(fragment.context)
        if proposed_chars // 4 + 1 > max_tokens:
            dropped["budget"] += 1
            omitted_for_budget.append(stamped)
            continue
        context_chars = proposed_chars
        fragments.append(stamped)
    context = "\n\n".join(fragment.context for fragment in fragments)
    return ContextAssembly(
        context=context, memory_ids=tuple(fragment.memory_id for fragment in fragments),
        tokens_used=estimate_context_tokens(context),
        truncated=bool(dropped["budget"] or dropped["candidate_limit"]),
        dropped=MappingProxyType(dict(dropped)), fragments=tuple(fragments),
        budget_omitted=tuple(omitted_for_budget),
    )


def project_context_results(
    result: QueryResult, assembled: ContextAssembly, *, selected_top_k: int, query: str = "",
) -> QueryResult:
    """Replace ranked bodies/metadata with accepted fragments, retaining scores."""
    scores: dict[str, float] = {}
    for candidate in result.results:
        scores.setdefault(candidate.func_id, candidate.relevance_score)
    result.results = [
        SearchResult(
            func_id=item.memory_id, name=item.name, domain=item.domain,
            relevance_score=scores[item.memory_id], summary=item.context,
            source_type=item.source_type, token_estimate=item.tokens_used,
            source_reported_at=item.source_reported_at,
        )
        for item in assembled.fragments
    ]
    result.tokens_used = assembled.tokens_used
    result.evidence_guidance = assembled.for_question(query, result.max_tokens).evidence_guidance
    result.truncated = result.truncated or assembled.truncated
    redact_context_explanation(result, selected_top_k=selected_top_k)
    return result


def redact_context_explanation(result: QueryResult, *, selected_top_k: int) -> None:
    """Expose record metadata only for accepted current fragments.

    Aggregate retrieval diagnostics remain separate from the memory budget.
    No rejected identity can survive only in the public explanation.
    """
    explanation = result.explanation
    if not isinstance(explanation, dict):
        return
    visible_ids = {item.func_id for item in result.results}
    explanation["results"] = [
        {
            "id": item.func_id,
            "name": item.name,
            "score": item.relevance_score,
            "domain": item.domain,
            "token_estimate": item.token_estimate,
            "source_type": getattr(item.source_type, "value", str(item.source_type)),
        }
        for item in result.results
    ]
    # Per-path candidate refs carry record ids and must be scrubbed to
    # the same authorized set -- a denied record cannot survive there.
    retrieval = explanation.get("retrieval")
    if isinstance(retrieval, dict):
        for path in retrieval.get("paths") or []:
            if not isinstance(path, dict):
                continue
            refs = path.get("candidate_refs")
            if isinstance(refs, list):
                path["candidate_refs"] = [
                    ref
                    for ref in refs
                    if isinstance(ref, dict) and ref.get("id") in visible_ids
                ]
    budget = explanation.get("budget")
    if isinstance(budget, dict):
        budget["max_tokens"] = result.max_tokens
        budget["tokens_used"] = result.tokens_used
        budget["truncated"] = result.truncated
    selection = explanation.get("selection")
    if isinstance(selection, dict):
        selection["public_top_k_limit"] = selected_top_k
        selection["after_runtime_authorization"] = len(result.results)
        selection["after_token_budget"] = len(result.results)
    boundaries = explanation.get("boundaries")
    if isinstance(boundaries, dict):
        boundaries["runtime_authorization"] = (
            "Record metadata is projected only after current source and caller authorization."
        )

