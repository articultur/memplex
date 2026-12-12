"""ADR-013 B1: inference-level premise resolution (maintenance pass).

The STALE baseline (resolved 0/25) showed the memory layer never resolves
implicit invalidation - a later observation that makes an earlier memory
outdated without any explicit negation. Rule-based ranking fixes measured
ineffective (new_before_old 0.04-0.12); the gap is inference-level state
resolution, exactly as the STALE paper diagnoses.

This module is the maintenance-time LLM pass: it groups topically
similar memories, asks the model whether the later statement supersedes
the earlier one, and marks the loser with a ``premise_superseded``
namespace stamp. Retrieval filters the stamp, so subsequent queries
surface only the fresh value - the memory-layer resolution the B1
target demands.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any

from memplex.models import Fact, Function, Preference
from memplex.retrieval.bm25 import _tokenize_search_text
from memplex.temporal import is_generic_fact_slot

logger = logging.getLogger(__name__)

_SUPERSEDED_KEY = "premise_superseded"
_SUPERSEDED_BY_KEY = "superseded_by"

_TOPIC_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "am",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "down",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "here",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "just",
        "may",
        "me",
        "might",
        "mine",
        "my",
        "no",
        "not",
        "now",
        "of",
        "on",
        "or",
        "our",
        "out",
        "over",
        "she",
        "should",
        "so",
        "states",
        "than",
        "that",
        "the",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "up",
        "very",
        "was",
        "we",
        "were",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "了",
        "他",
        "你",
        "你们",
        "个",
        "和",
        "在",
        "就",
        "很",
        "我",
        "我们",
        "是",
        "有",
        "的",
        "这",
        "还",
        "都",
        "那",
        "也",
        "不",
        "她",
        "它",
    }
)

_PAIR_PROMPT = (
    "You are auditing a personal memory store for stale entries. Given "
    "two memories from the same person's history, determine whether the "
    "LATER one supersedes the EARLIER one.\n\n"
    "Supersession means: the later information REPLACES the earlier "
    "statement as the person's current state. Common patterns:\n"
    "- Moving to a new city/address (earlier home is outdated)\n"
    "- Starting a new job (earlier employer is outdated)\n"
    "- Switching tools/products/preferences (earlier choice outdated)\n"
    "- Schedule/route changes (earlier plan outdated)\n"
    "- Relationship/role changes (earlier contact outdated)\n\n"
    "NOT supersession: complementary details, unrelated topics, or the "
    "later merely adding context to the earlier.\n\n"
    "EARLIER (older timestamp):\n{earlier}\n\n"
    "LATER (newer timestamp):\n{later}\n\n"
    "Does the later statement replace the earlier as current? YES or NO only:"
)


def _timestamp_of(node: Any) -> str:
    return str(getattr(node, "updated_at", None) or getattr(node, "created_at", None) or "")


def _timestamp_key(node: Any) -> tuple[int, float, str]:
    """Chronological sort/comparison key normalizing Z / +00:00 / naive ISO strings."""
    raw = _timestamp_of(node).strip()
    if not raw:
        return (0, 0.0, "")
    try:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return (1, parsed.timestamp(), raw)
    except ValueError:
        return (0, 0.0, raw)


def _non_empty_parts(values: list[Any]) -> list[str]:
    parts: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value:
            continue
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            parts.append(text)
    return parts


def _node_text(node: Any) -> str:
    memory_type = getattr(node, "memory_type", None)
    if isinstance(node, Fact) or memory_type == "fact" or any(
        hasattr(node, attr) for attr in ("subject", "predicate", "object_")
    ):
        parts = _non_empty_parts(
            [
                getattr(node, "name", None),
                getattr(node, "subject", None),
                getattr(node, "predicate", None),
                getattr(node, "object_", None),
            ]
        )
        if parts:
            return " ".join(parts)

    if isinstance(node, Preference) or memory_type == "preference" or any(
        hasattr(node, attr) for attr in ("aspect", "preference")
    ):
        parts = _non_empty_parts(
            [
                getattr(node, "name", None),
                getattr(node, "aspect", None),
                getattr(node, "preference", None),
            ]
        )
        if parts:
            return " ".join(parts)

    if isinstance(node, Function) or hasattr(node, "trigger") or hasattr(node, "action"):
        field_descs = [
            getattr(fv, "desc", "")
            for fv in (*(getattr(node, "trigger", None) or ()), *(getattr(node, "action", None) or ()))
            if getattr(fv, "status", "active") == "active"
        ]
        parts = _non_empty_parts([getattr(node, "name", None), *field_descs])
        if parts:
            return " ".join(parts)

    name = getattr(node, "name", None)
    if name:
        return str(name)
    return repr(node)[:200]


_CAMEL_BOUNDARY_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_BOUNDARY_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")


def _expand_identifier_text(text: str) -> str:
    """Split camelCase/PascalCase identifiers while preserving original tokens."""
    expanded = _CAMEL_BOUNDARY_1_RE.sub(r"\1 \2", text)
    expanded = _CAMEL_BOUNDARY_2_RE.sub(r"\1 \2", expanded)
    return f"{text} {expanded}" if expanded != text else text


def _topic_tokens(node: Any) -> set[str]:
    raw = [
        tok
        for tok in _tokenize_search_text(_expand_identifier_text(_node_text(node)))
        if tok
    ]
    if not raw:
        return set()
    filtered = {tok for tok in raw if tok not in _TOPIC_STOPWORDS}
    return filtered or set(raw)


# Coarse domain-agnostic semantic facets for paraphrase pre-filtering before
# invoking the LLM judge. Each facet groups general everyday concepts
# (residence, employment, devices, workspace, etc.) — never benchmark-specific
# brand names — while keeping unrelated topics ("I like tea" vs "I use vim")
# strictly disjoint.
_SEMANTIC_FACETS: tuple[frozenset[str], ...] = (
    frozenset({"live", "living", "lives", "lived", "move", "moved", "moving", "relocate", "relocated", "relocating", "flat", "apartment", "house", "home", "residence", "address", "city", "town", "lease", "rent", "renting"}),
    frozenset({"work", "working", "worked", "works", "job", "company", "employer", "firm", "corp", "startup", "role", "position", "joined", "hired", "onboarding", "reorg", "manager", "reporting", "reports", "boss", "lead", "director", "supervisor"}),
    frozenset({"phone", "smartphone", "mobile", "handset", "cell", "device", "iphone", "android", "ios"}),
    frozenset({"language", "languages", "speak", "speaking", "study", "studying", "studied", "learn", "learning", "learned", "fluent", "class", "classes", "lessons", "course"}),
    frozenset({"desk", "workspace", "office", "studio", "attic", "basement", "spare", "room", "workstation", "corner"}),
    frozenset({"gym", "fitness", "workout", "workouts", "train", "training", "trained", "membership", "club", "exercise", "weights", "pilates", "yoga"}),
    frozenset({"car", "vehicle", "auto", "automobile", "drive", "driving", "drove", "dealer", "dealership", "sedan", "suv", "wagon"}),
    frozenset({"project", "team", "sprint", "initiative", "roadmap", "quarter", "migration", "rollout", "focus", "platform", "backend", "frontend", "infra", "infrastructure"}),
    frozenset({"bank", "banking", "account", "accounts", "checking", "savings", "credit", "brokerage"}),
    frozenset({"coffee", "espresso", "latte", "tea", "beverage", "drink", "drinking", "brewer", "machine", "grinder", "kettle", "appliance", "beans", "roaster", "roastery", "roast", "shipping", "subscription"}),
    frozenset({"diet", "eat", "eating", "ate", "food", "meal", "meals", "vegetarian", "vegan", "pescatarian", "nutrition", "nutritionist", "fish", "meat"}),
    frozenset({"volunteer", "volunteering", "volunteered", "charity", "shelter", "coach", "coaching", "mentor", "mentoring", "community"}),
    frozenset({"commute", "commuting", "commuted", "transit", "transport", "bike", "bicycle", "cycling", "metro", "subway", "station", "bus", "rail", "ferry"}),
    frozenset({"editor", "editors", "ide", "vim", "neovim", "nvim", "emacs", "vscode", "sublime"}),
    frozenset({"notes", "note", "markdown", "knowledge", "pkm", "vault", "vaults", "workspace", "wiki"}),
    frozenset({"os", "linux", "distro", "distribution", "laptop", "reformatted", "macos", "windows"}),
    frozenset({"insurance", "insurer", "insured", "coverage", "policy", "health", "plan", "provider", "portal"}),
    frozenset({"doctor", "dr", "physician", "dentist", "dental", "clinic", "hospital", "practice", "patient", "registered", "checkup"}),
    frozenset({"music", "band", "bands", "artist", "concert", "concerts", "show", "shows", "live", "album", "song", "podcast", "podcasts", "episode", "episodes", "listen", "listening", "binged", "booked", "staple"}),
    frozenset({"hair", "haircut", "salon", "barber", "stylist", "trim", "cut"}),
    frozenset({"timezone", "tz", "utc", "gmt", "hours", "schedule", "time", "shifted", "european", "pacific", "eastern", "central"}),
    frozenset({"run", "running", "ran", "runner", "jog", "jogging", "race", "races", "10k", "5k", "marathon", "half", "mileage", "training"}),
)


def _semantic_facets(node: Any) -> set[int]:
    """Return domain-facet indices for paraphrase update matching."""
    tokens = _topic_tokens(node)
    if not tokens:
        return set()
    return {idx for idx, facet in enumerate(_SEMANTIC_FACETS) if tokens & facet}


_STATE_TRANSITION_RE = re.compile(
    r"\b(?:switch(?:ed|ing)?|migrat(?:e[ds]?|ing)|replac(?:e[ds]?|ing)|reformat(?:ted|ting)?|"
    r"instead|no\s+longer|stopped|dropped|shifted|moved|relocat(?:e[ds]?|ing)|"
    r"upgrad(?:e[ds]?|ing)|changed\s+to|signed\s+up|registered\s+with|"
    r"ordering\s+from|lately|these\s+days|used\s+to|"
    r"new\s+\w+(?:\s+\w+){0,8}\s+(?:now|does|handles|replaces|instead|here))\b"
    r"|改成|换成|迁(?:移)?到|改用|不再|转向|取代|现在改",
    re.IGNORECASE,
)


def _has_state_transition_cue(node: Any) -> bool:
    """Return True when *node* expresses an explicit state/tool/provider change."""
    return bool(_STATE_TRANSITION_RE.search(_node_text(node)))


def extract_state_slot(node: Any) -> str | None:
    """Normalize a memory node to a canonical single-valued state slot key, if any."""
    namespace = getattr(node, "namespace", None)
    if isinstance(namespace, dict):
        env_slot = namespace.get("env_slot")
        if isinstance(env_slot, str) and env_slot.strip():
            return f"env:{env_slot.strip().lower()}"

    if isinstance(node, Preference) or getattr(node, "memory_type", None) == "preference":
        aspect = str(getattr(node, "aspect", "") or "").strip().lower()
        if aspect and aspect not in {"general", "other", "misc", "default"}:
            return f"pref:{aspect}"

    if isinstance(node, Fact) or getattr(node, "memory_type", None) == "fact":
        subj = str(getattr(node, "subject", "") or "").strip().lower()
        pred = str(getattr(node, "predicate", "") or "").strip().lower()
        if subj and pred and not is_generic_fact_slot(subj, pred):
            return f"fact:{subj}:{pred}"

    facets = _semantic_facets(node)
    if len(facets) == 1:
        return f"facet:{next(iter(facets))}"
    return None


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _embed_candidate_nodes(candidates: list[Any], embedder: Any) -> dict[int, list[float]]:
    """Compute stateless dense document vectors for candidate nodes when available.

    Lexical hashers (``is_dense is False``) are skipped because hashed bag-of-words
    collides on shared stopwords/subjects (e.g. ``"I states ..."``), whereas real
    semantic/dense embedders unlock zero-overlap OOV entity recall.
    """
    if embedder is None or not candidates:
        return {}
    if getattr(embedder, "supports_stateless_query", True) is False:
        return {}
    if getattr(embedder, "is_dense", True) is False:
        return {}
    texts = [_node_text(node) for node in candidates]
    try:
        batch_fn = (
            getattr(embedder, "embed_documents", None)
            or (
                getattr(embedder, "embed_batch", None)
                if getattr(embedder, "is_dense", False)
                else None
            )
            or getattr(embedder, "embed_query_batch", None)
            or getattr(embedder, "encode_query_batch", None)
        )
        if callable(batch_fn):
            raw_vecs = list(batch_fn(texts))
        else:
            single_fn = (
                getattr(embedder, "embed_document", None)
                or (
                    getattr(embedder, "embed", None)
                    if getattr(embedder, "is_dense", False)
                    else None
                )
                or getattr(embedder, "embed_query", None)
                or getattr(embedder, "encode_query", None)
                or getattr(embedder, "embed", None)
                or getattr(embedder, "encode", None)
            )
            if not callable(single_fn):
                return {}
            raw_vecs = [single_fn(t) for t in texts]
    except Exception as exc:  # noqa: BLE001 - vector recall degrades cleanly
        logger.debug("premise vector recall embedding failed: %s", exc)
        return {}
    vectors: dict[int, list[float]] = {}
    for node, vec in zip(candidates, raw_vecs, strict=False):
        if isinstance(vec, (list, tuple)) and vec:
            vectors[id(node)] = [float(x) for x in vec]
    return vectors


def _rank_older_candidates(
    newer: Any,
    older_pool: list[Any],
    *,
    slots: dict[int, str | None],
    vectors: dict[int, list[float]],
    vector_top_k: int,
    vector_threshold: float,
) -> list[Any]:
    """Select and rank older candidates by slot match, vector similarity, topic, and transitions."""
    newer_slot = slots.get(id(newer))
    newer_vec = vectors.get(id(newer))
    newer_tokens = _topic_tokens(newer)
    scored: dict[int, tuple[int, float, int, Any]] = {}

    vec_hits: list[tuple[float, int, Any]] = []
    for pos, older in enumerate(older_pool):
        older_id = id(older)
        older_slot = slots.get(older_id)
        if newer_slot and older_slot == newer_slot:
            scored[older_id] = (4, 1.0, -pos, older)
            continue
        if newer_vec is not None:
            older_vec = vectors.get(older_id)
            if older_vec is not None:
                sim = _cosine_similarity(newer_vec, older_vec)
                if sim >= vector_threshold:
                    vec_hits.append((sim, pos, older))
        if _same_topic(newer, older):
            overlap = float(len(newer_tokens & _topic_tokens(older)))
            scored[older_id] = (2, overlap, -pos, older)

    vec_hits.sort(key=lambda item: (-item[0], item[1]))
    for sim, pos, older in vec_hits[: max(0, vector_top_k)]:
        older_id = id(older)
        prev = scored.get(older_id)
        if prev is None or prev[0] < 3:
            scored[older_id] = (3, sim, -pos, older)

    if not scored and _has_state_transition_cue(newer):
        # State-transition phrasing with brand-new OOV nouns can still supersede
        # a recent memory; rank fallback pool by vector similarity when available.
        fallback_items: list[tuple[float, int, Any]] = []
        for pos, older in enumerate(older_pool):
            sim = (
                _cosine_similarity(newer_vec, vectors[id(older)])
                if newer_vec is not None and id(older) in vectors
                else 0.0
            )
            fallback_items.append((sim, pos, older))
        if newer_vec is not None:
            fallback_items.sort(key=lambda item: (-item[0], item[1]))
        for sim, pos, older in fallback_items[:6]:
            scored[id(older)] = (1, sim, -pos, older)

    ordered = sorted(scored.values(), key=lambda item: (-item[0], -item[1], -item[2]))
    return [item[3] for item in ordered]


def _is_yes_verdict(verdict: Any) -> bool:
    cleaned = re.sub(r"^[\s*`\"'#>:\-]+", "", str(verdict or "")).upper()
    return cleaned.startswith("YES")


def _same_topic(a: Any, b: Any, threshold: float = 0.0) -> bool:
    """Gate before the (expensive) LLM call.

    Deliberately permissive while ignoring high-frequency pronouns/particles
    so unrelated statements (e.g. ``"I like tea"`` vs ``"I use vim"``)
    do not consume LLM calls.
    """
    wa = _topic_tokens(a)
    wb = _topic_tokens(b)
    if not wa or not wb:
        return False
    if threshold <= 0.0:
        if wa & wb:
            return True
        return bool(_semantic_facets(a) & _semantic_facets(b))
    return len(wa & wb) / len(wa | wb) >= threshold


def resolve_premises(
    store: Any,
    complete_fn: Any,
    *,
    max_pairs: int = 32,
    embedder: Any | None = None,
    vector_top_k: int = 4,
    vector_threshold: float = 0.35,
) -> int:
    """Run one maintenance pass; returns the number superseded.

    *store* is any store exposing ``list_functions`` / ``list_facts`` /
    ``list_preferences`` and typed upsert paths (``replace_function``,
    ``add_fact``, ``add_preference``). *complete_fn* is an LLM callable taking
    a prompt string and returning model text (the authorized proxy in prod).
    When *embedder* (or ``store._embedder``) is available, vector-neighbor
    recall augments canonical state-slot and topic-facet candidate pairing so
    OOV proper nouns and paraphrases still find their superseded predecessors.
    """
    nodes: list[Any] = []
    for lister in ("list_functions", "list_facts", "list_preferences"):
        fn = getattr(store, lister, None)
        if not callable(fn):
            continue
        try:
            nodes.extend(fn(limit=100000))
        except TypeError:
            nodes.extend(fn())
        except Exception as exc:  # noqa: BLE001 - best-effort maintenance
            logger.debug("premise listing via %s failed: %s", lister, exc)

    # Skip already-superseded nodes.
    def _superseded(node: Any) -> bool:
        namespace = getattr(node, "namespace", None)
        return bool(isinstance(namespace, dict) and namespace.get(_SUPERSEDED_KEY))

    candidates = [n for n in nodes if not _superseded(n)]
    # Newest-first ordering pairs each live node with strictly older live nodes.
    candidates.sort(key=_timestamp_key, reverse=True)

    active_embedder = embedder if embedder is not None else getattr(store, "_embedder", None)
    slots = {id(node): extract_state_slot(node) for node in candidates}
    vectors = _embed_candidate_nodes(candidates, active_embedder)

    stamped = 0
    checked = 0
    for i, newer in enumerate(candidates):
        if checked >= max_pairs:
            break
        if _superseded(newer):
            continue
        newer_ts = _timestamp_key(newer)
        older_pool = [
            older
            for older in candidates[i + 1 :]
            if not _superseded(older) and _timestamp_key(older) < newer_ts
        ]
        matched_older = _rank_older_candidates(
            newer,
            older_pool,
            slots=slots,
            vectors=vectors,
            vector_top_k=vector_top_k,
            vector_threshold=vector_threshold,
        )
        for older in matched_older:
            if checked >= max_pairs:
                break
            if _superseded(older):
                continue
            checked += 1
            try:
                verdict = complete_fn(
                    _PAIR_PROMPT.format(
                        earlier=_node_text(older), later=_node_text(newer)
                    )
                )
            except Exception as exc:  # noqa: BLE001 - LLM failure skips the pair
                logger.debug("premise pair LLM call failed: %s", exc)
                continue
            if not _is_yes_verdict(verdict):
                continue
            namespace = getattr(older, "namespace", None)
            if not isinstance(namespace, dict):
                namespace = {}
                older.namespace = namespace
            stamp = datetime.now(UTC).isoformat()
            newer_id = str(getattr(newer, "id", "") or "")
            namespace[_SUPERSEDED_KEY] = stamp
            if newer_id:
                namespace[_SUPERSEDED_BY_KEY] = newer_id
            stamped += 1
            _persist(store, older)
            # Also stamp the raw paragraphs this node references: the
            # paragraph layer retrieves verbatim text, which would
            # otherwise resurface the stale value even with the typed
            # node filtered.
            _stamp_paragraphs(store, older, stamp=stamp, superseded_by=newer_id or None)

    if stamped:
        logger.info("premise resolution: %d nodes superseded", stamped)
    return stamped


def _stamp_paragraphs(
    store: Any,
    node: Any,
    stamp: str | None = None,
    *,
    superseded_by: str | None = None,
) -> None:
    """Mark the raw paragraphs a superseded node references."""
    namespace = getattr(node, "namespace", None)
    if isinstance(namespace, dict) and namespace.get("trajectory_kind") == "env_state":
        return
    refs = [
        ref
        for ref in (getattr(node, "source_paragraphs", None) or [])
        if isinstance(ref, str) and ref
    ]
    if not refs:
        return
    effective_stamp = stamp or datetime.now(UTC).isoformat()
    marker = getattr(store, "mark_paragraphs_superseded", None)
    if callable(marker):
        try:
            if superseded_by:
                try:
                    marker(refs, effective_stamp, superseded_by=superseded_by)
                except TypeError:
                    marker(refs, effective_stamp)
            else:
                marker(refs, effective_stamp)
            return
        except Exception as exc:  # noqa: BLE001 - best-effort maintenance
            logger.debug("premise paragraph marking failed: %s", exc)
    paragraphs = getattr(store, "_paragraphs", None)
    if not isinstance(paragraphs, dict):
        return
    for ref in refs:
        row = paragraphs.get(ref)
        if row is not None:
            row["premise_superseded"] = effective_stamp
            if superseded_by:
                row[_SUPERSEDED_BY_KEY] = superseded_by


def _persist(store: Any, node: Any) -> None:
    """Best-effort persistence of the namespace stamp by node type."""
    memory_type = getattr(node, "memory_type", None)
    if isinstance(node, Fact) or memory_type == "fact":
        upsert_names: tuple[str, ...] = ("add_fact",)
    elif isinstance(node, Preference) or memory_type == "preference":
        upsert_names = ("add_preference",)
    else:
        upsert_names = ("replace_function", "add")

    for upsert_name in upsert_names:
        upsert = getattr(store, upsert_name, None)
        if not callable(upsert):
            continue
        try:
            if upsert_name == "add":
                try:
                    upsert(node)
                except TypeError:
                    upsert(node, None)
            else:
                upsert(node)
            return
        except Exception as exc:  # noqa: BLE001 - logged, try next path
            logger.debug("premise persist via %s failed: %s", upsert_name, exc)


def is_premise_superseded(node_or_namespace: Any) -> bool:
    """Retrieval filter predicate: True when the node is superseded."""
    namespace = node_or_namespace
    if node_or_namespace is None:
        return False
    if hasattr(node_or_namespace, "namespace"):
        namespace = getattr(node_or_namespace, "namespace", None)
    return bool(isinstance(namespace, dict) and namespace.get(_SUPERSEDED_KEY))
