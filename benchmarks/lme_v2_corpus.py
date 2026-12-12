"""Shared LongMemEval-V2 trajectory projection and scoped corpus selection."""
from __future__ import annotations

import os
from typing import Any


def trajectory_index_mode() -> str:
    mode = os.environ.get("LME2_A11Y_INDEX", "observations")
    if mode not in ("observations", "actions"):
        raise ValueError("LME2_A11Y_INDEX must be observations or actions")
    return mode


def write_trajectory_text(service: Any, text: str) -> None:
    """Keep the original corpus authoritative when comparing action projections."""
    if trajectory_index_mode() == "observations":
        service.write_text(text, source_type="text")
        return
    from memplex.processing.trajectory_extractor import TrajectoryActionDocument

    service.write(TrajectoryActionDocument(type="text", content=text))


def trajectory_to_texts(traj: dict) -> list[str]:
    """State-level text projection (matches the official slice granularity).

    Distills the full accessibility tree into lossless sequential chunks
    (``LME2_A11Y_CAP`` per chunk, up to ``LME2_A11Y_MAX_CHUNKS``) so 25KB+
    ServiceNow/WebArena pages never silently drop controls, form fields,
    table rows, modals, or tail alerts; resolves opaque browser action bids
    against the raw tree before stripping bid tags.
    """
    from memplex.processing.trajectory_extractor import (
        distill_observation_chunks,
        enrich_action_with_bids,
    )

    env = traj.get("environment", "")
    outcome = traj.get("outcome", "")
    header = (
        f"[trajectory {traj['id']} env={env}] "
        f"Goal: {traj.get('goal', '')} Outcome: {outcome}"
    )
    texts = [header]
    a11y_cap = int(os.environ.get("LME2_A11Y_CAP", "6000"))
    a11y_max_chunks = max(1, int(os.environ.get("LME2_A11Y_MAX_CHUNKS", "6")))
    states = traj.get("states", [])
    prev_a11y = ""
    for idx, state in enumerate(states):
        url = state.get("url", "")
        raw_a11y = state.get("accessibility_tree") or ""
        action = enrich_action_with_bids(
            state.get("action") or "",
            prev_a11y or raw_a11y,
            fallback_obs=raw_a11y if prev_a11y else "",
        )
        prev_a11y = raw_a11y
        thought = state.get("thought") or ""
        a11y_chunks = distill_observation_chunks(
            raw_a11y, chunk_chars=a11y_cap, max_chunks=a11y_max_chunks
        )
        shot = state.get("screenshot") or ""
        env_prefix = f"[trajectory {traj['id']} env={env}]"
        if outcome and idx == len(states) - 1:
            env_prefix += f" Outcome: {outcome}"
        shot_part = f" screenshot={shot}" if shot else ""
        for chunk_idx, a11y in enumerate(a11y_chunks):
            if chunk_idx == 0:
                texts.append(
                    f"{env_prefix}\n[{traj['id']} @ {url}]{shot_part} "
                    f"action={action} thought={thought} obs={a11y}"
                )
            else:
                texts.append(
                    f"{env_prefix}\n[{traj['id']} @ {url}]{shot_part} "
                    f"action={action} obs={a11y}"
                )
    return texts


def retrieval_corpora(
    questions: list[dict], haystack: dict[str, list[str]], *, union: bool,
) -> dict[str, list[str]]:
    """An explicit union is an exploratory protocol, never an accuracy bound."""
    if not union:
        return {q["id"]: haystack[q["id"]] for q in questions}
    groups: dict[str, set[str]] = {}
    for q in questions:
        groups.setdefault(q["domain"], set()).update(haystack[q["id"]])
    return {q["id"]: sorted(groups[q["domain"]]) for q in questions}
