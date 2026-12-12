"""Bi-temporal fact validity (Zep/Graphiti-style supersede semantics).

Business time vs system time:
- ``valid_from`` / ``invalid_at`` on :class:`~memplex.models.Fact` describe
  the interval a fact was TRUE in the world (business time).
- ``created_at`` / ``updated_at`` (inherited) record when the system learned
  it (system time). Keeping both axes means a query can ask both "what did we
  believe on date X" and "what was true on date X".

Semantics:
- A stored fact with ``invalid_at is None`` is currently valid.
- When a new fact arrives with the same (subject, predicate) and a different
  object, the stored one is **superseded, not deleted**: ``invalid_at`` is
  stamped with the new fact's ``valid_from``. Supersession is blocked across
  tenant boundaries — the caller passes the facts its store scope returned.
- ``as_of`` filtering selects facts valid at an arbitrary point in time,
  which is what makes "agent 改口" (changed its mind) history auditable.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import UTC, datetime, timezone
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from memplex.models import Fact


class _StateSlotSpec(NamedTuple):
    slot: str
    primary_terms: frozenset[str]
    secondary_terms: frozenset[str]
    query_terms: frozenset[str]
    require_first_person: bool = False


_FIRST_PERSON_TOKENS: frozenset[str] = frozenset({"i", "my", "me", "mine", "we", "our", "ours", "im", "ive", "m"})
_RESIDENCE_PHRASE_RE = re.compile(r"\b(?:i|we)\s+(?:live|lived|am\s+living|are\s+living)\s+in\b", re.IGNORECASE)
_EMPLOYER_PHRASE_RE = re.compile(r"\b(?:i|we)\s+(?:work|worked|am\s+working|are\s+working)\s+(?:at|for)\b", re.IGNORECASE)
_FITNESS_PHRASE_RE = re.compile(r"\b(?:i|we)\s+(?:train|trained|work\s+out)\s+at\b", re.IGNORECASE)
_VEHICLE_PHRASE_RE = re.compile(r"\b(?:i|we)\s+(?:drive|drove|am\s+driving)\s+(?:a|an|my|our)\b", re.IGNORECASE)

# General, domain-agnostic single-valued personal state slots.
# Never contains benchmark brand names or entity literals; primary terms carry
# weight 2.0 and broader contextual terms carry weight 1.0 to resolve polysemy
# (e.g. "eat vegetarian at home" -> personal:diet rather than personal:residence)
# while avoiding false positives on technical/engineering prose (e.g. "server is
# running", "chart shows latency", "RLS policy", "database migration").
_STATE_SLOT_SPECS: tuple[_StateSlotSpec, ...] = (
    _StateSlotSpec(
        "personal:residence",
        frozenset({"relocate", "relocated", "relocating", "residence", "apartment", "flat", "lease", "renting"}),
        frozenset({"live", "living", "lives", "lived", "move", "moved", "moving", "house", "home", "city", "town", "rent", "boxes"}),
        frozenset({"live", "living", "residence", "address", "city", "apartment", "flat"}),
    ),
    _StateSlotSpec(
        "personal:employer",
        frozenset({"employer", "onboarding", "hired"}),
        frozenset({"work", "working", "worked", "works", "company", "firm", "corp", "startup", "job", "role", "position", "joined"}),
        frozenset({"company", "employer", "work", "job"}),
    ),
    _StateSlotSpec(
        "personal:manager",
        frozenset({"manager", "boss", "supervisor", "reorg"}),
        frozenset({"reporting", "reports", "lead", "director"}),
        frozenset({"manager", "boss", "supervisor"}),
    ),
    _StateSlotSpec(
        "personal:phone",
        frozenset({"smartphone", "handset"}),
        frozenset({"phone", "mobile", "cell", "device", "primary", "daily"}),
        frozenset({"phone", "smartphone", "mobile", "handset"}),
    ),
    _StateSlotSpec(
        "personal:language",
        frozenset({"fluent", "japanese", "portuguese", "spanish", "french", "german", "mandarin", "korean", "italian"}),
        frozenset({"language", "languages", "lessons", "learning", "learn", "learned", "study", "studying", "studied", "class", "classes", "course", "speak", "speaking", "chinese"}),
        frozenset({"language", "languages", "learning"}),
    ),
    _StateSlotSpec(
        "personal:home_office",
        frozenset({"attic", "workstation"}),
        frozenset({"office", "home", "studio", "desk", "workspace", "room", "wired", "basement", "spare"}),
        frozenset({"office", "desk", "workspace", "workstation"}),
    ),
    _StateSlotSpec(
        "personal:fitness",
        frozenset({"gym", "fitness", "workout", "workouts", "pilates", "yoga", "crossfit"}),
        frozenset({"train", "training", "trained", "session", "exercise", "club", "membership", "weights"}),
        frozenset({"gym", "fitness", "workout"}),
    ),
    _StateSlotSpec(
        "personal:vehicle",
        frozenset({"automobile", "dealership", "sedan", "suv", "hatchback"}),
        frozenset({"car", "vehicle", "dealer", "wagon", "drive", "driving", "drove", "auto"}),
        frozenset({"car", "vehicle", "drive"}),
    ),
    _StateSlotSpec(
        "personal:project",
        frozenset(),
        frozenset({"project", "main", "focus", "quarter", "initiative", "sprint", "roadmap", "rollout", "migration"}),
        frozenset({"project", "initiative"}),
        require_first_person=True,
    ),
    _StateSlotSpec(
        "personal:banking",
        frozenset({"banking", "checking", "brokerage"}),
        frozenset({"bank", "savings", "account", "accounts", "credit", "moved"}),
        frozenset({"bank", "banking"}),
    ),
    _StateSlotSpec(
        "personal:coffee_machine",
        frozenset({"espresso", "brewer", "grinder"}),
        frozenset({"coffee", "machine", "appliance", "latte", "kettle"}),
        frozenset({"espresso", "machine", "brewer"}),
    ),
    _StateSlotSpec(
        "personal:coffee_beans",
        frozenset({"roastery", "roaster"}),
        frozenset({"coffee", "roast", "beans", "shipping", "subscription", "ordering"}),
        frozenset({"beans", "roastery", "roaster"}),
    ),
    _StateSlotSpec(
        "personal:volunteer",
        frozenset({"volunteer", "volunteering", "volunteered", "charity", "shelter", "coaching", "mentoring"}),
        frozenset({"coach", "mentor", "community", "youth", "saturdays"}),
        frozenset({"volunteer", "volunteering", "charity"}),
    ),
    _StateSlotSpec(
        "personal:commute",
        frozenset({"commute", "commuting", "commuted", "subway", "bicycle", "cycling", "ferry"}),
        frozenset({"metro", "bike", "transit", "station", "bus", "rail", "line", "transport"}),
        frozenset({"commute", "commuting", "transit"}),
    ),
    _StateSlotSpec(
        "personal:editor",
        frozenset({"neovim", "nvim", "emacs", "vscode", "sublime"}),
        frozenset({"editor", "editors", "ide", "vim", "code", "coding"}),
        frozenset({"editor", "editors", "ide"}),
    ),
    _StateSlotSpec(
        "personal:notes",
        frozenset({"vaults", "pkm"}),
        frozenset({"notes", "note", "vault", "knowledge", "workspace", "wiki", "markdown", "keep"}),
        frozenset({"notes", "note", "vault", "pkm"}),
        require_first_person=True,
    ),
    _StateSlotSpec(
        "personal:os",
        frozenset({"linux", "distro", "macos"}),
        frozenset({"os", "laptop", "runs", "desktop", "distribution", "windows", "reformatted"}),
        frozenset({"linux", "distro", "distribution", "os"}),
    ),
    _StateSlotSpec(
        "personal:insurance",
        frozenset({"insurance", "insurer", "insured"}),
        frozenset({"health", "coverage", "policy", "plan", "provider", "portal"}),
        frozenset({"insurance", "insurer", "coverage"}),
    ),
    _StateSlotSpec(
        "personal:diet",
        frozenset({"diet", "vegetarian", "vegan", "pescatarian", "nutrition", "nutritionist"}),
        frozenset({"eat", "eating", "ate", "food", "meal", "meals", "fish", "meat"}),
        frozenset({"diet", "nutrition", "vegetarian", "vegan"}),
    ),
    _StateSlotSpec(
        "personal:music",
        frozenset({"band", "bands", "concert", "concerts", "album"}),
        frozenset({"music", "shows", "artist", "song", "follow", "booked", "lately", "live"}),
        frozenset({"band", "bands", "music", "artist"}),
    ),
    _StateSlotSpec(
        "personal:podcast",
        frozenset({"podcast", "podcasts", "binged"}),
        frozenset({"episode", "episodes", "listen", "listening", "staple", "daily"}),
        frozenset({"podcast", "podcasts"}),
    ),
    _StateSlotSpec(
        "personal:haircut",
        frozenset({"haircut", "salon", "barber", "stylist"}),
        frozenset({"hair", "cut", "trim"}),
        frozenset({"hair", "haircut", "salon", "barber"}),
    ),
    _StateSlotSpec(
        "personal:timezone",
        frozenset({"timezone", "tz", "utc", "gmt"}),
        frozenset({"european", "pacific", "eastern", "central", "shifted", "schedule", "hours", "time"}),
        frozenset({"timezone", "tz"}),
    ),
    _StateSlotSpec(
        "personal:running_goal",
        frozenset({"marathon", "10k", "5k", "jogging"}),
        frozenset({"running", "runner", "mileage", "run", "ran", "race", "races", "half", "goal", "training"}),
        frozenset({"running", "marathon", "10k", "5k", "race"}),
    ),
    _StateSlotSpec(
        "personal:dentist",
        frozenset({"dentist", "dental"}),
        frozenset({"dr", "doctor", "clinic", "practice", "registered", "checkup"}),
        frozenset({"dentist", "dental"}),
    ),
)
_SLOT_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_SLOT_CAMEL_1_RE = re.compile(r"([a-z0-9])([A-Z])")
_SLOT_CAMEL_2_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")


def _slot_tokens(text: str) -> set[str]:
    expanded = _SLOT_CAMEL_2_RE.sub(r"\1 \2", _SLOT_CAMEL_1_RE.sub(r"\1 \2", text))
    return {tok.lower() for tok in _SLOT_TOKEN_RE.findall(expanded) if tok}


def _phrase_slot_boosts(text: str) -> dict[str, int]:
    boosts: dict[str, int] = {}
    if _RESIDENCE_PHRASE_RE.search(text):
        boosts["personal:residence"] = 1
    if _EMPLOYER_PHRASE_RE.search(text):
        boosts["personal:employer"] = 1
    if _FITNESS_PHRASE_RE.search(text):
        boosts["personal:fitness"] = 1
    if _VEHICLE_PHRASE_RE.search(text):
        boosts["personal:vehicle"] = 1
    return boosts


def extract_canonical_state_slot(
    text: str,
    *,
    subject: str = "",
    predicate: str = "",
    aspect: str = "",
) -> str | None:
    """Normalize a declarative/state-update statement to a canonical state slot key."""
    combined = " ".join(p for p in (text, subject, aspect) if p).strip()
    if not combined or len(combined) > 600:
        return None
    tokens = _slot_tokens(combined)
    if not tokens:
        return None
    has_first_person = bool(tokens & _FIRST_PERSON_TOKENS)
    phrase_boosts = _phrase_slot_boosts(combined)
    scored: list[tuple[float, int, str]] = []
    for spec in _STATE_SLOT_SPECS:
        if spec.require_first_person and not has_first_person:
            continue
        prim = len(tokens & spec.primary_terms) + phrase_boosts.get(spec.slot, 0)
        sec = len(tokens & spec.secondary_terms)
        # Require either a primary concept hit or >=2 corroborating secondary hits.
        if prim == 0 and sec < 2:
            continue
        score = prim * 2.0 + sec * 1.0
        scored.append((score, prim, spec.slot))
    if not scored:
        if aspect and aspect.strip().lower() not in {"general", "other", "misc", "default"}:
            return f"pref:{aspect.strip().lower()}"
        if subject and predicate and not is_generic_fact_slot(subject, predicate):
            return f"fact:{subject.strip().lower()}:{predicate.strip().lower()}"
        return None
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    best_score, best_prim, best_slot = scored[0]
    if len(scored) >= 2 and scored[1][0] == best_score and scored[1][1] == best_prim:
        return None
    return best_slot


def query_state_slots(query: str) -> tuple[str, ...]:
    """Return canonical state slot(s) targeted by a short state lookup question."""
    cleaned = (query or "").strip()
    if not cleaned or len(cleaned) > 220:
        return ()
    tokens = _slot_tokens(cleaned)
    if not tokens:
        return ()
    # Phrase disambiguation for multi-word slots before token scoring.
    low = cleaned.lower()
    if "coffee machine" in low or "espresso machine" in low:
        return ("personal:coffee_machine",)
    if "coffee beans" in low:
        return ("personal:coffee_beans",)
    if "home office" in low:
        return ("personal:home_office",)
    if "hair cut" in low or "haircut" in low:
        return ("personal:haircut",)
    if "running goal" in low:
        return ("personal:running_goal",)
    if "time zone" in low or "timezone" in low:
        return ("personal:timezone",)
    matched: list[tuple[int, str]] = []
    for spec in _STATE_SLOT_SPECS:
        hits = len(tokens & spec.query_terms)
        if hits > 0:
            matched.append((hits, spec.slot))
    if not matched:
        return ()
    matched.sort(key=lambda item: (-item[0], item[1]))
    top_hits = matched[0][0]
    return tuple(slot for hits, slot in matched if hits == top_hits)[:2]

_SPEAKER_PREFIX_RE = re.compile(
    r"^(?:[\s*#>`\-]+|(?:user|assistant|system|human|ai)\s*:\s*)+",
    re.IGNORECASE,
)
_DISCOURSE_PREFIX_RE = re.compile(
    r"^(?:sure|yes|no|well|ok|okay|actually|also|remember|note|please|keep\s+in\s+mind\s+that|"
    r"based\s+on\s+[^,]{1,40})[\s,:\-]*",
    re.IGNORECASE,
)
_NON_REFERENTIAL_SUBJECTS: frozenset[str] = frozenset(
    {
        "here", "there", "this", "that", "these", "those", "it", "they",
        "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "one", "some", "many", "all", "both", "each", "another", "other", "others",
        "something", "anything", "everything", "nothing", "someone", "anyone",
        "everyone", "below", "above", "following", "the following",
        "这", "那", "这里", "那里", "这些", "那些", "什么", "哪些", "谁",
        "怎么", "如何", "以下", "如下",
    }
)
_DEICTIC_TAIL_WORDS: frozenset[str] = frozenset(
    {"here", "there", "this", "that", "these", "those", "what", "which", "who"}
)


def is_generic_fact_slot(subject: str, predicate: str) -> bool:
    """Return True when *(subject, predicate)* is too generic for auto-supersession.

    Prose paragraphs extracted via copula splitting frequently produce deictic,
    interrogative, or discourse-marker subjects (e.g. ``"here"``/``"are"``,
    ``"these"``/``"are"``, ``"User: What"``/``"is"``, ``"Assistant: It"``/``"is"``)
    or the generic fallback predicate ``"states"``. Treating such slots as
    single-valued contradictions silently invalidates unrelated history.
    """
    pred = (predicate or "").strip().lower()
    if pred == "states":
        return True
    cleaned = _SPEAKER_PREFIX_RE.sub("", (subject or "").strip()).strip()
    for _ in range(2):
        next_cleaned = _DISCOURSE_PREFIX_RE.sub("", cleaned).strip()
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned
    cleaned = cleaned.strip(" \t\n\r*#>`\"'.,:;!?()[]{}").lower()
    if not cleaned or cleaned in _NON_REFERENTIAL_SUBJECTS:
        return True
    words = cleaned.split()
    return bool(len(words) <= 4 and words[-1] in _DEICTIC_TAIL_WORDS)


def now_iso() -> str:
    """UTC now in the canonical ISO form used across memplex timestamps."""
    return datetime.now(UTC).isoformat()


def _key(fact: Fact) -> tuple[str, str]:
    """Stable contradiction key: same subject+predicate (or scoped env_slot) ⇒ same claim slot."""
    pred = (getattr(fact, "predicate", "") or "").strip().lower()
    namespace = getattr(fact, "namespace", None)
    if isinstance(namespace, dict):
        env_slot = namespace.get("env_slot")
        if isinstance(env_slot, str) and env_slot.strip():
            return (f"env_slot:{env_slot.strip().lower()}", pred)
    return (
        (getattr(fact, "subject", "") or "").strip().lower(),
        pred,
    )


def is_valid_at(fact: Fact, as_of: datetime | None = None) -> bool:
    """Whether *fact*'s business-time interval covers *as_of* (default now).

    Invalid dates on the fields are treated as absent rather than raising:
    a malformed stamp must never hide a fact from a security-relevant read.
    """
    when = as_of or datetime.now(UTC)

    def parse(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed

    start = parse(getattr(fact, "valid_from", None))
    end = parse(getattr(fact, "invalid_at", None))
    shelf = parse(getattr(fact, "valid_until", None))  # pre-existing expiry field
    if start is not None and when < start:
        return False
    if end is not None and when >= end:
        return False
    return not (shelf is not None and when >= shelf)


def supersede_contradicted(
    new_fact: Fact, existing: Iterable[Fact], *, now: str | None = None
) -> list[Fact]:
    """Return the stored facts *new_fact* supersedes, stamped ``invalid_at``.

    Mutation contract: only facts sharing the (subject, predicate) slot that
    are still valid AND carry a different id are superseded; the caller
    persists the returned facts (upsert by id). ``valid_until`` expiry is a
    separate concern — a fact past its own shelf life is not "contradicted".
    """
    stamp = now or now_iso()
    slot = _key(new_fact)
    if is_generic_fact_slot(slot[0], slot[1]):
        return []
    new_id = getattr(new_fact, "id", None)
    new_obj = (getattr(new_fact, "object_", "") or "").strip().lower()
    superseded: list[Fact] = []
    for fact in existing:
        if getattr(fact, "id", None) == new_id:
            continue
        if _key(fact) != slot:
            continue
        if getattr(fact, "invalid_at", None) is not None:
            continue  # already superseded
        if not is_valid_at(fact):
            continue  # expired by its own valid_until
        if (getattr(fact, "object_", "") or "").strip().lower() == new_obj:
            continue  # identical-value re-observation is corroboration, not contradiction
        fact.invalid_at = stamp
        if slot[0].startswith("env_slot:") and isinstance(new_id, str) and new_id:
            ns = getattr(fact, "namespace", None)
            if isinstance(ns, dict):
                ns["superseded_by"] = new_id
        superseded.append(fact)
    return superseded


def facts_valid_at(facts: Iterable[Fact], as_of: datetime | None = None) -> list[Fact]:
    """Filter an iterable of facts down to those valid at *as_of*."""
    return [fact for fact in facts if is_valid_at(fact, as_of)]
