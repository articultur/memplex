"""Shared trust-tier and premise-supersession ranking policies (ADR-013 / B1)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from memplex.models import SearchResult
from memplex.models.memory import _coerce_trust_tier


def safe_trust_tier(data: Mapping[str, Any]) -> int:
    """Validate and return a stored node's ``trust_tier``, defaulting to 3."""
    return _coerce_trust_tier(data.get("trust_tier", 3))


def is_premise_superseded_data(data: object) -> bool:
    """Return True when a serialized node's namespace marks it premise-superseded."""
    if not isinstance(data, Mapping):
        return False
    namespace = data.get("namespace")
    return isinstance(namespace, Mapping) and bool(namespace.get("premise_superseded"))


def apply_trust_penalty(results: list[SearchResult]) -> list[SearchResult]:
    """ADR-013: low-trust tiers cannot out-rank the user's history.

    Multiplies the relevance of tier<=2 results by ``MEMPLEX_TRUST_PENALTY``
    (default 0.5; ``<=0`` or ``>=1`` disables) and re-sorts deterministically.
    """
    try:
        penalty = float(os.environ.get("MEMPLEX_TRUST_PENALTY", "0.5"))
    except ValueError:
        penalty = 0.5
    if penalty <= 0.0 or penalty >= 1.0:
        return results
    for result in results:
        if result.trust_tier <= 2:
            result.relevance_score *= penalty
    results.sort(key=lambda r: (-r.relevance_score, r.func_id))
    return results


def trust_quota() -> int:
    """ADR-013 F2b: return the active low-trust window cap, or -1 when off."""
    try:
        return int(os.environ.get("MEMPLEX_TRUST_QUOTA", "-1"))
    except ValueError:
        return -1


def trust_tier2_cap() -> int:
    """ADR-013 F2b write-side: return unconsolidated tier<=2 row cap, or 0 when off."""
    try:
        cap = int(os.environ.get("MEMPLEX_TRUST_TIER2_CAP", "0"))
    except ValueError:
        return 0
    return max(0, cap)


def paragraph_fusion_mode() -> str:
    """ADR-013 S2 fusion policy: fallback (default), mixed, primary, or off."""
    mode = os.environ.get("MEMPLEX_PARAGRAPH_FUSION", "fallback")
    return mode if mode in {"fallback", "mixed", "primary", "off"} else "fallback"


def pg_preference_fusion_enabled() -> bool:
    """Default-on flag to fuse scoped Preference recall into PG ``vector_search``.

    Set ``MEMPLEX_PG_PREFERENCE_FUSION=0`` to opt out back to Functions+Facts only.
    """
    return os.environ.get("MEMPLEX_PG_PREFERENCE_FUSION", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def pg_typed_dense_enabled() -> bool:
    """Opt-in flag for bounded in-process dense cosine scoring on PG typed nodes."""
    return os.environ.get("MEMPLEX_PG_TYPED_DENSE", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def enforce_trust_quota(results: list[SearchResult], top_k: int) -> list[SearchResult]:
    """ADR-013 F2b: bound tier<=2 occupancy of the top-k window."""
    quota = trust_quota()
    if quota < 0:
        return results
    window: list[SearchResult] = []
    low_in_window = 0
    for result in results:
        if len(window) >= top_k:
            break
        if result.trust_tier <= 2 and low_in_window >= quota:
            continue
        window.append(result)
        if result.trust_tier <= 2:
            low_in_window += 1
    return window
