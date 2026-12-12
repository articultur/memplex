"""OpenIE entity-relation triple extraction & multi-hop knowledge graph builder (Gap 3).

Complements Memplex's heuristic ``GraphBuilder`` edges (``REFERENCES``,
``DEPENDS_ON``, ``ASSOCIATED_WITH``, ``SEMANTIC_SIMILAR``) and 3-hop bounded
Personalized PageRank (``MultiPathRetriever.graph_search``) by extracting
explicit ``(subject, predicate, object)`` entity-relation triples and materialising
multi-hop entity bridges across separate memories:

- **Directed chain bridges** (``A --[rel1]--> E`` and ``E --[rel2]--> B``):
  links the Function holding ``A -> E`` to the Function holding ``E -> B`` with
  a high-weight ``REFERENCES`` edge carrying exact OpenIE chain evidence.
- **Shared-entity bridges** (``A`` and ``B`` both reference canonical entity ``E``):
  links them with an ``ASSOCIATED_WITH`` edge (degree-capped to avoid hairball
  hubs).
- **Optional structured Fact emission**: persists extracted triples as typed
  ``Fact`` nodes (``domain="openie"``) for direct factual/temporal recall.

Supports both LLM-backed OpenIE (when a real ``complete_fn`` is available) and a
zero-LLM deterministic SVO / entity-phrase extractor so offline/local deployments
gain multi-hop entity bridging without external API dependencies.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from memplex.models import EdgeType, Fact, Function, GraphData, GraphEdge
from memplex.premise_resolution import is_premise_superseded
from memplex.temporal import is_generic_fact_slot

logger = logging.getLogger(__name__)

_OPENIE_PROMPT = (
    "Extract concise factual entity-relation triples (subject, predicate, object) "
    "from the text below for a multi-hop knowledge graph.\n"
    "Rules:\n"
    "- Keep concrete named entities, projects, services, people, teams, places, or tools.\n"
    "- Omit vague pronouns (I, we, it, this, they) as subjects unless resolved by context.\n"
    "- Return ONLY a JSON array of objects with keys: subject, predicate, object, confidence.\n"
    "- Return [] when no factual entity-relation triple is present.\n\n"
    "Text:\n{text}\n\nJSON:"
)

_LEADING_DET_RE = re.compile(
    r"^(?:the|a|an|my|our|your|his|her|their|this|that|these|those)\s+",
    re.IGNORECASE,
)
_ENTITY_CLEAN_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

_GENERIC_ENTITIES: frozenset[str] = frozenset(
    {
        "i",
        "me",
        "my",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "she",
        "it",
        "they",
        "them",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "user",
        "assistant",
        "system",
        "something",
        "anything",
        "everything",
        "nothing",
        "someone",
        "everyone",
        "none",
        "null",
        "true",
        "false",
        "我",
        "我们",
        "你",
        "他",
        "她",
        "它",
        "这",
        "那",
    }
)

# Bounded, linear-time English & Chinese entity-relation patterns.
# Stop-connector lookahead prevents a greedy object atom from swallowing a
# coordinated second clause (e.g. "A uses Redis and B uses Postgres").
_EN_STOP_CONNECTOR = r"(?:and|or|but|while|whereas|because|which|that|when|where|since)\b"
_EN_ENTITY_WORD = rf"\b(?!{_EN_STOP_CONNECTOR})[A-Za-z0-9][A-Za-z0-9_./:&+-]*"
_EN_ENTITY_ATOM = rf"{_EN_ENTITY_WORD}(?:[ \t]+{_EN_ENTITY_WORD}){{0,4}}"
_EN_REL_RE = re.compile(
    rf"(?P<subject>{_EN_ENTITY_ATOM})[ \t]+"
    r"(?P<predicate>"
    r"works[ \t]+(?:at|for|with|on)|leads|manages|reports[ \t]+to|owns|maintains|"
    r"uses|runs[ \t]+on|deployed[ \t]+(?:to|on|in)|hosted[ \t]+(?:on|in)|"
    r"connects[ \t]+to|depends[ \t]+(?:on|upon)|calls|reads[ \t]+from|writes[ \t]+to|"
    r"backed[ \t]+by|migrated[ \t]+to|moved[ \t]+to|lives[ \t]+in|located[ \t]+in|"
    r"belongs[ \t]+to|part[ \t]+of|built[ \t]+with|powered[ \t]+by|routes[ \t]+to|"
    r"authenticates[ \t]+(?:via|with)|integrates[ \t]+with|is[ \t]+(?:located|hosted|deployed)[ \t]+in"
    r")[ \t]+"
    rf"(?P<object>{_EN_ENTITY_ATOM})",
    re.IGNORECASE,
)

_ZH_ENTITY_ATOM = r"[\u4e00-\u9fffA-Za-z0-9_./-]{2,24}"
_ZH_REL_RE = re.compile(
    rf"(?P<subject>{_ZH_ENTITY_ATOM})[ \t]*"
    r"(?P<predicate>负责|领导|汇报给|就职于|位于|住在|使用|依赖|运行在|部署在|托管在|连接到|迁移到|属于|基于)"
    rf"[ \t]*(?P<object>{_ZH_ENTITY_ATOM})"
)
_CLAUSE_SPLIT_RE = re.compile(r"[\n.;!?。；！？]+")
_TRAILING_CONNECTOR_RE = re.compile(
    r"\s+(?:and|or|but|with|which|that|because|while|when|where|since|after|before)\b.*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class OpenIETriple:
    """One extracted entity-relation triple."""

    subject: str
    predicate: str
    object_: str
    confidence: float = 0.85
    source_node_id: str = ""
    evidence: str = ""


@dataclass
class OpenIEGraphReport:
    """Structured summary returned by :func:`build_openie_graph`."""

    enabled: bool = True
    nodes_scanned: int = 0
    triples_extracted: int = 0
    facts_created: int = 0
    edges_created: int = 0
    entity_bridges: int = 0
    llm_used: bool = False
    note: str = ""
    created_fact_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "nodes_scanned": self.nodes_scanned,
            "triples_extracted": self.triples_extracted,
            "facts_created": self.facts_created,
            "edges_created": self.edges_created,
            "entity_bridges": self.entity_bridges,
            "llm_used": self.llm_used,
            "note": self.note,
            "created_fact_ids": list(self.created_fact_ids),
        }


def normalize_entity(text: str) -> str:
    """Canonicalize an entity surface form for cross-memory graph alignment."""
    cleaned = (text or "").strip(" \t\r\n'\"`.,;:()[]{}")
    if not cleaned or len(cleaned) > 120:
        return ""
    cleaned = _LEADING_DET_RE.sub("", cleaned).strip()
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in _GENERIC_ENTITIES:
        return ""
    key = _ENTITY_CLEAN_RE.sub("_", low).strip("_")
    if len(key) < 2 or key in _GENERIC_ENTITIES:
        return ""
    return key


def _clean_entity_surface(raw: str) -> str:
    cleaned = _TRAILING_CONNECTOR_RE.sub("", (raw or "").strip())
    cleaned = _LEADING_DET_RE.sub("", cleaned).strip(" \t\r\n'\"`.,;:()[]{}")
    return re.sub(r"\s+", " ", cleaned)[:120]


def _normalize_predicate(predicate: str) -> str:
    return re.sub(r"\s+", "_", (predicate or "").strip().lower()).strip("_")[:60]


def extract_triples_deterministic(
    text: str,
    *,
    source_node_id: str = "",
    max_triples: int = 12,
) -> list[OpenIETriple]:
    """Extract high-precision entity-relation triples with zero LLM dependency."""
    if not text or len(text.strip()) < 6:
        return []
    triples: list[OpenIETriple] = []
    seen: set[tuple[str, str, str]] = set()
    for clause in _CLAUSE_SPLIT_RE.split(text):
        snippet = clause.strip()
        if len(snippet) < 6:
            continue
        for match in _EN_REL_RE.finditer(snippet):
            subj = _clean_entity_surface(match.group("subject"))
            pred = _normalize_predicate(match.group("predicate"))
            obj = _clean_entity_surface(match.group("object"))
            _append_triple_if_valid(
                triples,
                seen,
                subject=subj,
                predicate=pred,
                obj=obj,
                confidence=0.80,
                source_node_id=source_node_id,
                evidence=snippet[:200],
            )
            if len(triples) >= max_triples:
                return triples
        if not snippet.isascii():
            for match in _ZH_REL_RE.finditer(snippet):
                subj = _clean_entity_surface(match.group("subject"))
                pred = _normalize_predicate(match.group("predicate"))
                obj = _clean_entity_surface(match.group("object"))
                _append_triple_if_valid(
                    triples,
                    seen,
                    subject=subj,
                    predicate=pred,
                    obj=obj,
                    confidence=0.80,
                    source_node_id=source_node_id,
                    evidence=snippet[:200],
                )
                if len(triples) >= max_triples:
                    return triples
    return triples


def _append_triple_if_valid(
    triples: list[OpenIETriple],
    seen: set[tuple[str, str, str]],
    *,
    subject: str,
    predicate: str,
    obj: str,
    confidence: float,
    source_node_id: str,
    evidence: str,
) -> None:
    s_key = normalize_entity(subject)
    o_key = normalize_entity(obj)
    if not s_key or not o_key or s_key == o_key or not predicate:
        return
    if is_generic_fact_slot(subject, predicate):
        return
    dedup = (s_key, predicate, o_key)
    if dedup in seen:
        return
    seen.add(dedup)
    triples.append(
        OpenIETriple(
            subject=subject,
            predicate=predicate,
            object_=obj,
            confidence=max(0.5, min(1.0, float(confidence))),
            source_node_id=source_node_id,
            evidence=evidence,
        )
    )


def _parse_llm_triples_json(raw: str) -> list[dict[str, Any]]:
    text = (raw or "").strip()
    if not text:
        return []
    fenced = _CODE_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
    except ValueError:
        return []
    return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []


def extract_triples_llm(
    text: str,
    complete_fn: Callable[[str], str],
    *,
    source_node_id: str = "",
    max_triples: int = 12,
) -> list[OpenIETriple]:
    """Extract OpenIE entity-relation triples via *complete_fn* (fail-soft on errors)."""
    cleaned = (text or "").strip()
    if len(cleaned) < 8:
        return []
    try:
        raw = complete_fn(_OPENIE_PROMPT.format(text=cleaned[:2400]))
    except Exception as exc:  # noqa: BLE001 - OpenIE degrades cleanly
        logger.debug("openie LLM extraction failed for %s: %s", source_node_id, exc)
        return []
    items = _parse_llm_triples_json(str(raw or ""))
    triples: list[OpenIETriple] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items:
        subj = _clean_entity_surface(str(item.get("subject") or ""))
        pred = _normalize_predicate(str(item.get("predicate") or item.get("relation") or ""))
        obj = _clean_entity_surface(str(item.get("object") or item.get("object_") or ""))
        raw_conf = item.get("confidence", 0.90)
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            conf = 0.90
        _append_triple_if_valid(
            triples,
            seen,
            subject=subj,
            predicate=pred,
            obj=obj,
            confidence=conf,
            source_node_id=source_node_id,
            evidence=cleaned[:200],
        )
        if len(triples) >= max_triples:
            break
    return triples


def extract_openie_triples(
    text: str,
    *,
    complete_fn: Callable[[str], str] | None = None,
    source_node_id: str = "",
    allow_deterministic: bool = True,
    max_triples: int = 12,
) -> list[OpenIETriple]:
    """Run LLM OpenIE when available and optionally merge deterministic triples."""
    triples: list[OpenIETriple] = []
    seen: set[tuple[str, str, str]] = set()
    if complete_fn is not None:
        for triple in extract_triples_llm(
            text,
            complete_fn,
            source_node_id=source_node_id,
            max_triples=max_triples,
        ):
            key = (normalize_entity(triple.subject), triple.predicate, normalize_entity(triple.object_))
            if key not in seen:
                seen.add(key)
                triples.append(triple)
    if allow_deterministic and len(triples) < max_triples:
        for triple in extract_triples_deterministic(
            text,
            source_node_id=source_node_id,
            max_triples=max_triples,
        ):
            key = (normalize_entity(triple.subject), triple.predicate, normalize_entity(triple.object_))
            if key not in seen:
                seen.add(key)
                triples.append(triple)
            if len(triples) >= max_triples:
                break
    return triples


def _function_text(func: Function) -> str:
    parts = [func.name]
    for fv in (*(func.trigger or ()), *(func.action or ()), *(func.benefit or ())):
        if getattr(fv, "status", "active") == "active" and fv.desc and fv.desc not in parts:
            parts.append(fv.desc)
    return " . ".join(p.strip() for p in parts if p and p.strip())[:2400]


def _existing_edge_keys(store: Any) -> set[tuple[str, str, str]]:
    try:
        graph = store.get_graph()
        return {
            (str(e.source), str(e.target), str(e.edge_type))
            for e in (getattr(graph, "edges", None) or ())
        }
    except Exception:  # noqa: BLE001 - best-effort dedup
        return set()


def _identity_scope_key(node: Any) -> tuple[str, str, str, str, str]:
    """Return strict multi-tenant / workspace / owner / visibility isolation tuple."""
    return (
        str(getattr(node, "tenant_id", "") or "").strip(),
        str(getattr(node, "workspace_id", "") or "").strip(),
        str(getattr(node, "owner_subject_id", "") or "").strip(),
        str(getattr(node, "owner", "") or "").strip(),
        str(getattr(node, "visibility", "") or "").strip().lower(),
    )


def _load_existing_openie_facts(
    store: Any,
    valid_func_ids: set[str],
) -> tuple[set[str], list[OpenIETriple]]:
    """Read existing live OpenIE facts for idempotent dedup and incremental LLM bridging."""
    list_facts = getattr(store, "list_facts", None)
    if not callable(list_facts):
        return set(), []
    try:
        raw_facts = list(list_facts(limit=100000))
    except TypeError:
        raw_facts = list(list_facts())
    except Exception:  # noqa: BLE001 - best-effort maintenance
        return set(), []

    existing_ids: set[str] = set()
    cached_triples: list[OpenIETriple] = []
    for fact in raw_facts:
        if not isinstance(fact, Fact) or not fact.id:
            continue
        ns = fact.namespace if isinstance(fact.namespace, dict) else {}
        if fact.domain != "openie" and ns.get("openie") != "true":
            continue
        existing_ids.add(fact.id)
        if is_premise_superseded(fact) or fact.invalid_at:
            continue
        src_id = str(ns.get("openie_source_id") or "").strip()
        if src_id and src_id in valid_func_ids and fact.subject and fact.predicate and fact.object_:
            cached_triples.append(
                OpenIETriple(
                    subject=fact.subject,
                    predicate=fact.predicate,
                    object_=fact.object_,
                    confidence=float(fact.confidence or 0.85),
                    source_node_id=src_id,
                    evidence=fact.name[:200],
                )
            )
    return existing_ids, cached_triples


def _build_entity_bridge_edges(
    entity_index: dict[tuple[tuple[str, str, str, str, str], str], list[tuple[str, str, OpenIETriple]]],
    *,
    valid_func_ids: set[str],
    existing_keys: set[tuple[str, str, str]],
    max_edges_per_entity: int,
    scope_counts: dict[tuple[str, str, str, str, str], int],
) -> tuple[list[GraphEdge], int]:
    """Convert shared/chained OpenIE entities into scope-isolated Function->Function GraphEdges."""
    edges: list[GraphEdge] = []
    emitted_keys = set(existing_keys)
    bridges = 0
    now = datetime.now(UTC)

    for (scope, entity_key), mentions in sorted(entity_index.items()):
        total_in_scope = scope_counts.get(scope, 0)
        max_hub_degree = max(12, total_in_scope // 4) if total_in_scope >= 20 else total_in_scope + 1
        unique_funcs = list(dict.fromkeys(fid for fid, _role, _t in mentions if fid in valid_func_ids))
        if len(unique_funcs) < 2 or len(unique_funcs) > max_hub_degree:
            continue
        bridges += 1
        outgoing = [(fid, t) for fid, role, t in mentions if role == "object" and fid in valid_func_ids]
        incoming = [(fid, t) for fid, role, t in mentions if role == "subject" and fid in valid_func_ids]
        entity_edges = 0

        # 1. Directed multi-hop chains: (func_a: X -> E) ==> (func_b: E -> Y)
        for src_id, t_out in outgoing:
            for dst_id, t_in in incoming:
                if src_id == dst_id or entity_edges >= max_edges_per_entity:
                    continue
                edge_type = EdgeType.REFERENCES.value
                key = (src_id, dst_id, edge_type)
                if key in emitted_keys:
                    continue
                emitted_keys.add(key)
                weight = round(min(0.98, max(0.75, (t_out.confidence + t_in.confidence) / 2.0)), 3)
                evidence = (
                    f"openie_chain: {t_out.subject} --[{t_out.predicate}]--> "
                    f"{entity_key} --[{t_in.predicate}]--> {t_in.object_}"
                )[:260]
                edges.append(
                    GraphEdge(
                        source=src_id,
                        target=dst_id,
                        edge_type=edge_type,
                        weight=weight,
                        evidence=[evidence],
                        created_at=now,
                    )
                )
                entity_edges += 1

        # 2. Shared-entity association between distinct Functions mentioning E.
        for idx, src_id in enumerate(unique_funcs):
            for dst_id in unique_funcs[idx + 1 :]:
                if entity_edges >= max_edges_per_entity:
                    break
                if (
                    (src_id, dst_id, EdgeType.REFERENCES.value) in emitted_keys
                    or (dst_id, src_id, EdgeType.REFERENCES.value) in emitted_keys
                ):
                    continue
                edge_type = EdgeType.ASSOCIATED_WITH.value
                key = (src_id, dst_id, edge_type)
                rev_key = (dst_id, src_id, edge_type)
                if key in emitted_keys or rev_key in emitted_keys:
                    continue
                emitted_keys.add(key)
                edges.append(
                    GraphEdge(
                        source=src_id,
                        target=dst_id,
                        edge_type=edge_type,
                        weight=0.80,
                        evidence=[f"openie_entity: {entity_key}"],
                        created_at=now,
                    )
                )
                entity_edges += 1
    return edges, bridges


def _persist_openie_facts(
    store: Any,
    triples: list[OpenIETriple],
    func_by_id: dict[str, Function],
    *,
    existing_fact_ids: set[str] | None = None,
) -> list[str]:
    add_fact = getattr(store, "add_fact", None)
    if not callable(add_fact):
        return []
    now = datetime.now(UTC).isoformat()
    created: list[str] = []
    seen_ids: set[str] = set(existing_fact_ids or ())
    for triple in triples:
        s_key = normalize_entity(triple.subject)
        o_key = normalize_entity(triple.object_)
        src_func = func_by_id.get(triple.source_node_id)
        scope_sig = "|".join(_identity_scope_key(src_func)) if src_func is not None else ""
        seed = f"openie|{scope_sig}|{s_key}|{triple.predicate}|{o_key}"
        fact_id = f"openie_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:16]}"
        if fact_id in seen_ids:
            continue
        seen_ids.add(fact_id)
        fact = Fact(
            id=fact_id,
            name=f"{triple.subject} {triple.predicate} {triple.object_}"[:120],
            domain="openie",
            subject=triple.subject[:120],
            predicate=triple.predicate[:60],
            object_=triple.object_[:240],
            confidence=triple.confidence,
            source_paragraphs=list(src_func.source_paragraphs) if src_func else [],
            content_hash=fact_id,
            namespace={
                "openie": "true",
                "openie_subject_key": s_key,
                "openie_object_key": o_key,
                **({"openie_source_id": triple.source_node_id} if triple.source_node_id else {}),
            },
            valid_from=now,
            created_at=now,
            updated_at=now,
        )
        if src_func is not None:
            fact.owner = src_func.owner
            fact.tenant_id = src_func.tenant_id
            fact.owner_subject_id = src_func.owner_subject_id
            fact.workspace_id = src_func.workspace_id
            fact.visibility = src_func.visibility
            fact.origin_session = src_func.origin_session
            fact.trust_tier = src_func.trust_tier
        try:
            add_fact(fact)
            created.append(fact_id)
        except Exception as exc:  # noqa: BLE001 - best-effort fact persistence
            logger.debug("openie fact persistence failed for %s: %s", fact_id, exc)
    return created


def _select_live_functions(
    all_funcs: list[Any],
    target_functions: list[Function] | None,
    max_nodes: int,
) -> list[Function]:
    """Select up to *max_nodes* live non-domain functions, always prioritizing *target_functions*."""
    limit = max(1, max_nodes)
    eligible: dict[str, Function] = {}
    for fn in all_funcs:
        if (
            isinstance(fn, Function)
            and fn.id
            and not fn.id.startswith("domain_")
            and not is_premise_superseded(fn)
        ):
            eligible[fn.id] = fn

    selected: list[Function] = []
    seen: set[str] = set()
    for fn in target_functions or ():
        if (
            isinstance(fn, Function)
            and fn.id
            and not fn.id.startswith("domain_")
            and not is_premise_superseded(fn)
            and fn.id not in seen
        ):
            selected.append(eligible.get(fn.id, fn))
            seen.add(fn.id)
            if len(selected) >= limit:
                return selected

    for fid, fn in eligible.items():
        if fid in seen:
            continue
        selected.append(fn)
        seen.add(fid)
        if len(selected) >= limit:
            break
    return selected


def _index_triple_mentions(
    entity_index: dict[tuple[tuple[str, str, str, str, str], str], list[tuple[str, str, OpenIETriple]]],
    scope: tuple[str, str, str, str, str],
    fn_id: str,
    triple: OpenIETriple,
) -> None:
    s_key = normalize_entity(triple.subject)
    o_key = normalize_entity(triple.object_)
    if s_key:
        entity_index.setdefault((scope, s_key), []).append((fn_id, "subject", triple))
    if o_key:
        entity_index.setdefault((scope, o_key), []).append((fn_id, "object", triple))


def build_openie_graph(
    store: Any,
    complete_fn: Callable[[str], str] | None = None,
    *,
    allow_deterministic: bool = True,
    persist_facts: bool = True,
    max_nodes: int = 200,
    max_edges_per_entity: int = 12,
    target_functions: list[Function] | None = None,
) -> OpenIEGraphReport:
    """Extract OpenIE entity-relation triples and materialize scope-isolated multi-hop GraphEdges."""
    try:
        all_funcs = list(store.list_functions(limit=max(max_nodes, 1000)))
    except Exception as exc:  # noqa: BLE001 - best-effort maintenance
        logger.debug("openie list_functions failed: %s", exc)
        return OpenIEGraphReport(enabled=True, note=f"list_functions failed: {exc}")

    live_funcs = _select_live_functions(all_funcs, target_functions, max_nodes)
    if not live_funcs:
        return OpenIEGraphReport(enabled=True, note="no_functions")

    func_by_id = {fn.id: fn for fn in live_funcs}
    target_ids = {fn.id for fn in target_functions} if target_functions else set(func_by_id)
    scope_by_id = {fn.id: _identity_scope_key(fn) for fn in live_funcs}
    scope_counts: dict[tuple[str, str, str, str, str], int] = {}
    for scope in scope_by_id.values():
        scope_counts[scope] = scope_counts.get(scope, 0) + 1

    existing_fact_ids, persisted_triples = _load_existing_openie_facts(store, set(func_by_id))
    entity_index: dict[tuple[tuple[str, str, str, str, str], str], list[tuple[str, str, OpenIETriple]]] = {}
    seen_per_func: dict[str, set[tuple[str, str, str]]] = {}
    all_triples: list[OpenIETriple] = []

    for triple in persisted_triples:
        fn_id = triple.source_node_id
        t_key = (normalize_entity(triple.subject), triple.predicate, normalize_entity(triple.object_))
        seen_per_func.setdefault(fn_id, set()).add(t_key)
        _index_triple_mentions(entity_index, scope_by_id[fn_id], fn_id, triple)

    for fn in live_funcs:
        text = _function_text(fn)
        # Only invoke LLM for targeted nodes (incremental write-time efficiency);
        # existing corpus nodes contribute deterministic + previously persisted LLM triples.
        fn_complete = complete_fn if fn.id in target_ids else None
        triples = extract_openie_triples(
            text,
            complete_fn=fn_complete,
            source_node_id=fn.id,
            allow_deterministic=allow_deterministic,
        )
        fn_seen = seen_per_func.setdefault(fn.id, set())
        for triple in triples:
            all_triples.append(triple)
            t_key = (
                normalize_entity(triple.subject),
                triple.predicate,
                normalize_entity(triple.object_),
            )
            if t_key in fn_seen:
                continue
            fn_seen.add(t_key)
            _index_triple_mentions(entity_index, scope_by_id[fn.id], fn.id, triple)

    existing_keys = _existing_edge_keys(store)
    new_edges, bridges = _build_entity_bridge_edges(
        entity_index,
        valid_func_ids=set(func_by_id),
        existing_keys=existing_keys,
        max_edges_per_entity=max_edges_per_entity,
        scope_counts=scope_counts,
    )
    if new_edges:
        try:
            store.merge(GraphData(nodes=[], edges=new_edges))
        except Exception as exc:  # noqa: BLE001 - logged degradation
            logger.debug("openie edge merge failed: %s", exc)
            new_edges = []

    target_triples = [t for t in all_triples if t.source_node_id in target_ids]
    created_facts = (
        _persist_openie_facts(
            store, target_triples, func_by_id, existing_fact_ids=existing_fact_ids
        )
        if persist_facts
        else []
    )
    return OpenIEGraphReport(
        enabled=True,
        nodes_scanned=len(live_funcs),
        triples_extracted=len(all_triples),
        facts_created=len(created_facts),
        edges_created=len(new_edges),
        entity_bridges=bridges,
        llm_used=complete_fn is not None,
        created_fact_ids=created_facts,
    )
