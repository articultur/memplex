"""Local search helpers for the lite storage backend."""

from __future__ import annotations

import math
import os
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from hashlib import sha1
from pathlib import Path
from typing import TypeVar

from memplex.auth import LOCAL_DEVELOPMENT_SUBJECT_ID
from memplex.models import Function, SearchResult, SourceType
from memplex.retrieval.session_evidence import (
    asks_about_user,
    collection_subject,
    conversation_subject,
    has_dialogue_texts,
    needs_source_dates,
    quantity_report_weight,
    report_date_reference,
    requested_quantity,
    starts_with_user_turn,
)

_TOKEN_RE = re.compile(r"[a-z0-9_./:-]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_IDENTIFIER_PARTS = re.compile(r"[_\-./:]+")
_BM25_K1 = 1.5
_BM25_B = 0.75
_MAX_SQLITE_QUERY_TERMS = 64
# bm25() ranks differing by less than this are treated as tied, so identical
# documents share one positional weight instead of decaying by row order.
_BM25_TIE_EPSILON = 1e-9
_Key = TypeVar("_Key")
_Document = TypeVar("_Document")


def _fts_field_weights() -> tuple[float, float, float] | None:
    """MEMPLEX_FTS_FIELD_WEIGHTS: bm25 column weights for (name, domain,
    body). Default "1,1,1" is byte-identical to unweighted ranking; an
    unparsable value fails closed to the default (never to None-weights
    mismatch).
    """
    raw = os.environ.get("MEMPLEX_FTS_FIELD_WEIGHTS", "1,1,1")
    try:
        parts = [float(p) for p in raw.split(",")]
    except ValueError:
        return (1.0, 1.0, 1.0)
    if len(parts) != 3 or not all(p >= 0.0 for p in parts):
        return (1.0, 1.0, 1.0)
    return (parts[0], parts[1], parts[2])


def _tokenize_search_text(text: str) -> list[str]:
    """Tokenize text for local BM25 search without external dependencies."""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        part = match.group(0)
        tokens.append(part)

        # The two token patterns are disjoint. A CJK match contains only
        # ideographs, so its first character identifies the whole run.
        if "\u4e00" <= part[0] <= "\u9fff":
            tokens.extend(part)
            for size in (2, 3):
                tokens.extend(part[i : i + size] for i in range(len(part) - size + 1))
        elif not part.isalnum():
            tokens.extend(piece for piece in _IDENTIFIER_PARTS.split(part) if piece)

    return tokens


def _character_ngrams(text: str, size: int = 3) -> set[str]:
    """Return compact character n-grams for fuzzy local matching."""
    normalized = re.sub(r"\s+", "", text.lower())
    if len(normalized) < size:
        return {normalized} if normalized else set()
    return {normalized[i : i + size] for i in range(len(normalized) - size + 1)}


def _encoded_trigram_tokens(text: str) -> list[str]:
    """Encode fuzzy trigrams as FTS-safe ASCII tokens."""
    return ["tri" + gram.encode("utf-8").hex() for gram in sorted(_character_ngrams(text)) if gram]


def _sqlite_match_query(tokens: list[str]) -> str:
    """Build a safe OR query for SQLite FTS5 MATCH."""
    unique_tokens = list(dict.fromkeys(token for token in tokens if token))
    quoted = [
        '"' + token.replace('"', '""') + '"' for token in unique_tokens[:_MAX_SQLITE_QUERY_TERMS]
    ]
    return " OR ".join(quoted)


def _recency_tiebreak(value: object) -> str:
    """Normalise an ``updated_at`` value for descending tie-break sorting.

    ISO-8601 strings sort chronologically; datetimes are converted to ISO
    first. Missing values sort as the oldest.
    """
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


class SQLiteFTSIndex:
    """SQLite FTS5 sidecar index for LiteMemoryStore search."""

    def __init__(
        self,
        path: Path,
        functions: dict[str, Function],
        text_factory: Callable[[Function], str],
    ) -> None:
        self._path = path
        self._functions = functions
        self._text_factory = text_factory
        self._signature: tuple | None = None
        # Per-func signatures from the last index build. Empty until the
        # first build; used by _ensure_index to upsert/delete only changed
        # rows instead of rebuilding the whole FTS5 table on every write.
        self._indexed_sigs: dict = {}
        self._disabled = False

    def search(self, text: str, top_k: int) -> list[tuple[str, float]]:
        """Return ``(func_id, score)`` matches from FTS5 BM25 plus trigrams."""
        query_terms = _tokenize_search_text(text)
        trigram_terms = _encoded_trigram_tokens(text)
        if not query_terms and not trigram_terms:
            return []

        conn = self._ensure_index()
        if conn is None:
            return []

        try:
            scores: dict[str, float] = {}
            limit = max(top_k * 4, top_k)
            self._score_match_query(
                conn=conn,
                table="memplex_fts",
                tokens=query_terms,
                weight=2.0,
                limit=limit,
                scores=scores,
                field_weights=_fts_field_weights(),
            )
            self._score_match_query(
                conn=conn,
                table="memplex_trigram",
                tokens=trigram_terms,
                weight=0.75,
                limit=limit,
                scores=scores,
            )

            query_lower = text.lower()
            if query_lower:
                for func_id in list(scores):
                    func = self._functions.get(func_id)
                    if func is None:
                        continue
                    if query_lower in self._text_factory(func).lower():
                        scores[func_id] += 1.0

            def _sort_key(item: tuple[str, float]) -> tuple[float, str]:
                func = self._functions.get(item[0])
                return (item[1], _recency_tiebreak(getattr(func, "updated_at", None)))

            return sorted(scores.items(), key=_sort_key, reverse=True)[:top_k]
        finally:
            conn.close()

    def rebuild(self) -> None:
        """Force a full rebuild of the FTS5 sidecar.

        Clears the per-function signature cache and the whole-store
        signature so the incremental diff in ``_ensure_index`` re-indexes
        every function, then runs the rebuild immediately.  Used by the
        background worker's BUILD_INDEX handler.
        """
        self._indexed_sigs = {}
        self._signature = None
        conn = self._ensure_index()
        if conn is not None:
            conn.close()

    def _score_match_query(
        self,
        *,
        conn: sqlite3.Connection,
        table: str,
        tokens: list[str],
        weight: float,
        limit: int,
        scores: dict[str, float],
        field_weights: tuple[float, float, float] | None = None,
    ) -> None:
        match_query = _sqlite_match_query(tokens)
        if not match_query:
            return
        if table == "memplex_fts" and field_weights is not None:
            # bm25() column weights ride as bound parameters; the leading
            # UNINDEXED func_id column can never match, so its weight
            # slot is 0. (noqa: single SQL literal, no interpolation)
            rows = conn.execute(
                "SELECT func_id, bm25(memplex_fts, ?, ?, ?, ?) AS rank FROM memplex_fts WHERE memplex_fts MATCH ? ORDER BY rank LIMIT ?",
                (0.0, field_weights[0], field_weights[1], field_weights[2], match_query, limit),
            ).fetchall()
        elif table == "memplex_fts":
            rows = conn.execute(
                "SELECT func_id, bm25(memplex_fts) AS rank FROM memplex_fts WHERE memplex_fts MATCH ? ORDER BY rank LIMIT ?",
                (match_query, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT func_id, bm25(memplex_trigram) AS rank FROM memplex_trigram WHERE memplex_trigram MATCH ? ORDER BY rank LIMIT ?",
                (match_query, limit),
            ).fetchall()
        prev_rank: float | None = None
        group_start = 0
        for idx, row in enumerate(rows):
            rank = float(row["rank"])
            # Tied bm25 ranks share the group's positional weight; without
            # this, identical documents are artificially ordered by rowid
            # (insertion order), which biases scores toward older entries.
            if prev_rank is None or abs(rank - prev_rank) > _BM25_TIE_EPSILON:
                prev_rank = rank
                group_start = idx
            scores[str(row["func_id"])] = scores.get(str(row["func_id"]), 0.0) + (
                weight / (group_start + 1)
            )

    def _ensure_index(self) -> sqlite3.Connection | None:
        """Open and refresh the SQLite FTS5 sidecar for the current snapshot."""
        signature = self._search_signature()
        if self._disabled and self._signature == signature:
            return None

        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memplex_fts USING fts5(
                    func_id UNINDEXED,
                    name,
                    domain,
                    body,
                    tokenize='unicode61'
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memplex_trigram USING fts5(
                    func_id UNINDEXED,
                    trigrams,
                    tokenize='unicode61'
                )
                """
            )
            if self._signature != signature:
                # Incremental diff against the last indexed per-func state.
                # First build (_indexed_sigs empty) upserts every func; later
                # builds only touch funcs whose signature changed or that
                # were added/removed -- O(changes) instead of O(N) per write.
                current_sigs = self._per_func_signatures()
                indexed = self._indexed_sigs
                cleared_stale_sidecar = not indexed
                if cleared_stale_sidecar:
                    # A new process can inherit a stale persistent sidecar.
                    # Clear it before reindexing the current committed pair.
                    conn.execute("DELETE FROM memplex_fts")
                    conn.execute("DELETE FROM memplex_trigram")
                to_upsert = [fid for fid, sig in current_sigs.items() if indexed.get(fid) != sig]
                to_remove = [fid for fid in indexed if fid not in current_sigs]
                for fid in to_upsert:
                    func = self._functions.get(fid)
                    if func is None:
                        continue
                    func_text = self._text_factory(func)
                    conn.execute("DELETE FROM memplex_fts WHERE func_id = ?", (fid,))
                    conn.execute("DELETE FROM memplex_trigram WHERE func_id = ?", (fid,))
                    conn.execute(
                        """
                        INSERT INTO memplex_fts(func_id, name, domain, body)
                        VALUES (?, ?, ?, ?)
                        """,
                        (fid, func.name, func.domain or "", func_text),
                    )
                    conn.execute(
                        """
                        INSERT INTO memplex_trigram(func_id, trigrams)
                        VALUES (?, ?)
                        """,
                        (fid, " ".join(_encoded_trigram_tokens(func_text))),
                    )
                for fid in to_remove:
                    conn.execute("DELETE FROM memplex_fts WHERE func_id = ?", (fid,))
                    conn.execute("DELETE FROM memplex_trigram WHERE func_id = ?", (fid,))
                # Deleting a stale sidecar's final rows is itself a durable
                # cache mutation.  Commit even when the authoritative pair is
                # empty, otherwise close() rolls the DELETE back.
                if cleared_stale_sidecar or to_upsert or to_remove:
                    conn.commit()
                self._indexed_sigs = current_sigs
                self._signature = signature
                self._disabled = False
            return conn
        except sqlite3.DatabaseError:
            conn.close()
            # Search is an acceleration cache, never a source of truth.
            # Recreate a corrupt sidecar from the published JSON snapshot.
            for candidate in (
                self._path,
                self._path.with_name(self._path.name + "-wal"),
                self._path.with_name(self._path.name + "-shm"),
            ):
                candidate.unlink(missing_ok=True)
            self._indexed_sigs = {}
            self._signature = None
            return self._ensure_index()
        except sqlite3.Error:
            conn.close()
            self._disabled = True
            raise

    def _per_func_signatures(self) -> dict:
        """Per-func signature map: {func_id: (version, updated_at, hash)}.

        Used by _ensure_index for incremental upsert/delete diffing.
        """
        sigs: dict = {}
        for func in self._functions.values():
            search_text = self._text_factory(func)
            sigs[func.id] = (
                func.version,
                func.updated_at or "",
                func.content_hash or "",
                sha1(search_text.encode("utf-8")).hexdigest(),
            )
        return sigs

    def _search_signature(self) -> tuple:
        """Return a compact whole-store signature for fast no-change short-circuit."""
        return tuple(sorted(self._per_func_signatures().items()))


def local_bm25_search(
    *,
    text: str,
    functions: Mapping[_Key, _Document],
    text_factory: Callable[[_Document], str],
    top_k: int,
    bm25_only: bool = False,
) -> list[tuple[_Document, str, float]]:
    """Rank documents with BM25 and optional phrase and trigram boosts."""
    query_terms = _tokenize_search_text(text)
    query_term_counts = Counter(query_terms)
    query_ngrams = set() if bm25_only else _character_ngrams(text)
    if not query_terms and not query_ngrams:
        return []

    documents: list[tuple[_Document, str, Counter[str], int, set[str]]] = []
    document_frequency: Counter[str] = Counter()
    for func in functions.values():
        func_text = text_factory(func)
        func_terms = _tokenize_search_text(func_text)
        term_counts = Counter(func_terms)
        documents.append(
            (
                func,
                func_text,
                term_counts,
                max(len(func_terms), 1),
                _character_ngrams(func_text) if query_ngrams else set(),
            )
        )
        for term in query_term_counts:
            if term in term_counts:
                document_frequency[term] += 1

    if not documents:
        return []

    doc_count = len(documents)
    avg_doc_len = sum(doc_len for _, _, _, doc_len, _ in documents) / doc_count
    query_lower = text.lower()
    raw_scores: list[tuple[float, _Document, str]] = []

    for func, func_text, term_counts, doc_len, doc_ngrams in documents:
        bm25 = 0.0
        for term, query_count in query_term_counts.items():
            term_frequency = term_counts.get(term, 0)
            if term_frequency <= 0:
                continue
            df = document_frequency[term]
            idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
            denom = term_frequency + _BM25_K1 * (1 - _BM25_B + _BM25_B * (doc_len / avg_doc_len))
            bm25 += query_count * idf * ((term_frequency * (_BM25_K1 + 1)) / denom)

        phrase_boost = 0.0
        func_lower = func_text.lower()
        if not bm25_only and query_lower and query_lower in func_lower:
            phrase_boost = 1.0

        ngram_overlap = 0.0
        if query_ngrams and doc_ngrams:
            ngram_overlap = len(query_ngrams & doc_ngrams) / len(query_ngrams)

        score = bm25 + phrase_boost + (0.75 * ngram_overlap)
        if score > 0:
            raw_scores.append((score, func, func_text))

    raw_scores.sort(key=lambda x: (x[0], _recency_tiebreak(getattr(x[1], "updated_at", None))), reverse=True)
    return [(func, func_text, score) for score, func, func_text in raw_scores[:top_k]]


def has_dialogue(rows: Iterable[dict]) -> bool:
    """Recognize captured exchanges without relying on a host or import format."""
    return has_dialogue_texts(row["raw_text"] for row in rows)


def _source_group(row: dict) -> tuple:
    provenance = row.get("provenance") or {}
    session = row.get("origin_session")
    if session and session != LOCAL_DEVELOPMENT_SUBJECT_ID:
        unit = ("session", session)
    elif provenance.get("source_document_id"):
        unit = ("document", provenance["source_document_id"])
    else:
        unit = ("capture", row.get("created_at") or row["id"])
    return (row.get("tenant_id"), row.get("workspace_id"), row.get("owner_subject_id"),
            provenance.get("agent_id"), *unit)


def rank_session_passages(text: str, rows: Iterable[dict], limit: int, *, conversations_only: bool) -> list[SearchResult]:
    """Rank committed source documents, then select evidence using corpus-wide passage weights.

    Identity, visibility and validity are established by the caller. A passage
    retains its own ID and full verbatim body even when its source ranked first.
    """
    groups: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        groups.setdefault(_source_group(row), {})[row["id"]] = row
    if len(groups) < 2 and not conversations_only:
        return []
    topic = collection_subject(text) or conversation_subject(text)
    selected = local_bm25_search(text=topic, functions=groups, top_k=limit, bm25_only=True,
                                 text_factory=lambda group: "\n".join(row["raw_text"] for row in group.values()))
    if conversations_only and not any(has_dialogue(group.values()) for group, _, _ in selected):
        return []
    candidates = {pid: row for group, _, _ in selected for pid, row in group.items()}
    ranked = local_bm25_search(text=topic, functions=candidates, top_k=len(candidates), bm25_only=True,
                               text_factory=lambda row: row["raw_text"])
    user_question = asks_about_user(text)
    quantity = requested_quantity(text)
    if user_question or quantity is not None:
        def passage_score(item: tuple[dict, str, float]) -> float:
            _, body, score = item
            if user_question and starts_with_user_turn(body):
                score *= 1.4
            return score * quantity_report_weight(body, quantity) if quantity is not None else score

        ranked.sort(key=passage_score, reverse=True)
    best: dict[tuple, tuple[dict, str]] = {}
    for row, body, _ in ranked:
        best.setdefault(_source_group(row), (row, body))
    hits = []
    dated_query = needs_source_dates(text)
    for group, _, score in selected:
        key = _source_group(next(iter(group.values())))
        if key not in best:
            continue
        row, body = best[key]
        hits.append(SearchResult(
            func_id=row["id"], name=body[:50], domain="", summary=body,
            relevance_score=score / (score + 1.0), origin=row.get("origin_session") or "",
            source_type=SourceType.WIKI, trust_tier=row.get("trust_tier", 3),
            created_at=row.get("created_at"), updated_at=row.get("created_at"),
            report_date_reference=report_date_reference(group.values()) if dated_query else None,
        ))
    return hits
