"""Prepare an isolated Lite store for reading previously exported conversations.

The caller owns the original transcript. This search view normalizes prose
and preserves speaker boundaries. It is unsuitable for exact code or layout.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from datetime import date, datetime

from memplex.auth import local_development_context
from memplex.context import ContextAssembly, retrieval_candidates
from memplex.llm.injection_guard import IndirectInjectionGuard
from memplex.privacy import strip_private_tags
from memplex.service import MemplexService

_WINDOW = 1200


def _utterances(messages: Iterable[tuple[str, str]]) -> Iterator[tuple[str, str]]:
    for role, body in messages:
        if role not in ("user", "assistant"):
            raise ValueError("only user and assistant messages are supported")
        # Redact and inspect the whole utterance before any size-based split.
        body = " ".join(strip_private_tags(body).split())
        if (re.search(r"</?private>", body, re.IGNORECASE) or "[MEMORY START" in body or "[MEMORY END]" in body
                or IndirectInjectionGuard.scan(body)):
            raise ValueError("review redaction, framing or unsafe content before importing")
        if body:
            yield role, body


def _exchange_chunks(messages: Iterable[tuple[str, str]]) -> Iterator[str]:
    block = ""
    for role, text in _utterances(messages):
        prefix = role + ": "
        if block and (role == "user" or len(block) + len(prefix) + 100 > _WINDOW):
            yield block
            block = ""
        while text:
            opening = (block + "\n" if block else "") + prefix
            room = _WINDOW - len(opening)
            cut = text.rfind(" ", room // 2, room + 1) if len(text) > room else len(text)
            cut = room if cut < 0 else cut
            block = opening + text[:cut]
            text = text[cut:].lstrip()
            if text:
                yield block
                block = ""
    if block:
        yield block


def format_transcript(recorded: date, messages: Iterable[tuple[str, str]]) -> str:
    """Return one search document per session, with a date attached to every exchange."""
    if type(recorded) not in (date, datetime):
        raise TypeError("use a trusted date or datetime")
    stamp = recorded.isoformat()
    chunks = [f"{body}\n(Recorded {stamp})" for body in _exchange_chunks(messages)]
    if not chunks:
        raise ValueError("no transcript content after redaction")
    return "\n\n".join([f"Session date: {stamp}", *chunks])


def transcript_context(
    service: MemplexService, question: str, reference_date: date, *, max_tokens: int = 4000,
) -> ContextAssembly:
    """Use the normal current-source and safety checks on a single-owner local archive."""
    hits = service.query(question, top_k=24, max_tokens=max_tokens, orchestrated=False).results
    current = service.assemble_context(
        retrieval_candidates(hits),
        authorization=local_development_context(),
        runtime_filter=lambda _: True,
        max_tokens=max_tokens,
    )
    return current.for_question(question, max_tokens, reference_date=reference_date)


if __name__ == "__main__":
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from memplex.config import MemplexConfig

    config = MemplexConfig()
    config.storage.backend = "lite"
    config.embedding.model = "hashed"
    config.llm.factual_capture = False
    config.llm.query_enhancement = False
    with TemporaryDirectory(prefix="memplex-transcript-") as work:
        config.storage.path = str(Path(work) / "archive.json")
        store = MemplexService(config=config)
        store.start()
        try:
            for day, device in enumerate(("emulator", "console"), 1):
                document = format_transcript(date(2025, 1, day), [
                    ("user", f"Where do I save the {device} trace?"),
                    ("assistant", f"Use snapshots-{device}. <private>local path</private>"),
                ])
                # Mixed transcripts get the conservative assistant trust tier.
                store.write_text(document, author_role="assistant")
            view = transcript_context(store, "What did you suggest for the emulator trace?", date(2025, 2, 1))
            print(view.context)
            raise SystemExit(int("snapshots-emulator" not in view.context or "local path" in view.context))
        finally:
            store.stop()
