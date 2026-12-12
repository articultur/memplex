"""Local search helpers for the lite storage backend."""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Callable
from hashlib import sha1
from pathlib import Path
from typing import Any

from memplex.models import Function
from memplex.retrieval.bm25 import (
    _BM25_B,
    _BM25_K1,
    _IDENTIFIER_PARTS,
    _TOKEN_RE,
    _character_ngrams,
    _filter_query_terms,
    _recency_tiebreak,
    _tokenize_search_text,
    local_bm25_search,
)
from memplex.retrieval.session_evidence import (
    _source_group,
    has_dialogue,
    rank_session_passages,
)

__all__ = [
    "_BM25_B",
    "_BM25_K1",
    "_IDENTIFIER_PARTS",
    "_TOKEN_RE",
    "SQLiteFTSIndex",
    "_character_ngrams",
    "_fts_field_weights",
    "_recency_tiebreak",
    "_source_group",
    "_tokenize_search_text",
    "has_dialogue",
    "local_bm25_search",
    "rank_session_passages",
]

_MAX_SQLITE_QUERY_TERMS = 64
_MAX_TRIGRAM_INDEX_CHARS = 1024
# unicode61 treats a continuous run as one token. Give both FTS tables
# matching boundaries without altering the source or the shared tokenizer.
_CJK_RUN = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u30fc\u3400-\u9fff\uac00-\ud7a3]+")
# bm25() ranks differing by less than this are treated as tied, so identical
# documents share one positional weight instead of decaying by row order.
_BM25_TIE_EPSILON = 1e-9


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


def _encoded_trigram_tokens(text: str) -> list[str]:
    """Encode fuzzy trigrams as FTS-safe ASCII tokens (bounded for huge docs)."""
    bounded = text[:_MAX_TRIGRAM_INDEX_CHARS]
    return ["tri" + gram.encode("utf-8").hex() for gram in sorted(_character_ngrams(bounded)) if gram]


def _bigrams(run: str) -> list[str]:
    return [run[i : i + 2] for i in range(len(run) - 1)]


def _fts_field(text: str) -> str:
    """Index short terms even in passages with no space-delimited words."""
    def segment(match: re.Match[str]) -> str:
        run = match[0]
        return " " + " ".join(_bigrams(run)) + " " + " ".join(run) + " "

    return _CJK_RUN.sub(segment, text)


def _fts_terms(text: str) -> tuple[list[str], list[str]]:
    runs = _CJK_RUN.findall(text)
    if not runs:
        words = _filter_query_terms(_tokenize_search_text(text))
        return words, _encoded_trigram_tokens(" ".join(words))
    # Put the more specific pairs first, before the 64-term MATCH limit.
    # Fuzzy trigrams must come from the original text, not concatenated pairs.
    words = _filter_query_terms(_tokenize_search_text(_CJK_RUN.sub(" ", text)))
    words.extend(term for run in runs for term in _bigrams(run))
    words.extend(char for run in runs for char in run)
    return words, _encoded_trigram_tokens(text)


def _sqlite_match_query(tokens: list[str]) -> str:
    """Build a safe OR query for SQLite FTS5 MATCH."""
    unique_tokens = list(dict.fromkeys(token for token in tokens if token))
    quoted = [
        '"' + token.replace('"', '""') + '"' for token in unique_tokens[:_MAX_SQLITE_QUERY_TERMS]
    ]
    return " OR ".join(quoted)


class SQLiteFTSIndex:
    """SQLite FTS5 sidecar index for LiteMemoryStore search."""

    def __init__(
        self,
        path: Path,
        functions: dict[str, Function],
        text_factory: Callable[[Function], str],
        *,
        facts: dict[str, Any] | None = None,
        preferences: dict[str, Any] | None = None,
        typed_text_factory: Callable[[Any], str] | None = None,
        generation_provider: Callable[[], tuple[Any, ...]] | None = None,
    ) -> None:
        self._path = path
        self._functions = functions
        self._text_factory = text_factory
        self._facts: dict[str, Any] = facts if facts is not None else {}
        self._preferences: dict[str, Any] = preferences if preferences is not None else {}
        self._typed_text_factory = typed_text_factory
        self._generation_provider = generation_provider
        self._signature: tuple | None = None
        self._typed_signature: tuple | None = None
        self._cached_generation: tuple[Any, ...] | None = None
        self._typed_cached_generation: tuple[Any, ...] | None = None
        self._cached_file_stat: tuple[int, int] | None = None
        self._typed_cached_file_stat: tuple[int, int] | None = None
        # Per-func signatures from the last index build. Empty until the
        # first build; used by _ensure_index to upsert/delete only changed
        # rows instead of rebuilding the whole FTS5 table on every write.
        self._indexed_sigs: dict = {}
        self._typed_indexed_sigs: dict = {}
        self._disabled = False

    def search(self, text: str, top_k: int) -> list[tuple[str, float]]:
        """Return ``(func_id, score)`` matches from FTS5 BM25 plus trigrams."""
        query_terms, trigram_terms = _fts_terms(text)
        if not query_terms and not trigram_terms:
            return []

        for attempt in range(2):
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
            except sqlite3.DatabaseError:
                conn.close()
                if attempt == 0:
                    self._reset_corrupt_sidecar()
                    continue
                raise
            finally:
                conn.close()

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
        return []

    def search_typed(self, text: str, top_k: int) -> list[tuple[str, float]]:
        """Return ``(node_id, score)`` matches across Fact/Preference nodes via FTS5."""
        if top_k <= 0 or self._typed_text_factory is None:
            return []
        if not self._facts and not self._preferences:
            return []
        query_terms, trigram_terms = _fts_terms(text)
        if not query_terms and not trigram_terms:
            return []

        for attempt in range(2):
            conn = self._ensure_typed_index()
            if conn is None:
                return []
            try:
                scores: dict[str, float] = {}
                limit = max(top_k * 4, top_k)
                self._score_match_query(
                    conn=conn,
                    table="memplex_typed_fts",
                    tokens=query_terms,
                    weight=2.0,
                    limit=limit,
                    scores=scores,
                    field_weights=_fts_field_weights(),
                )
                self._score_match_query(
                    conn=conn,
                    table="memplex_typed_trigram",
                    tokens=trigram_terms,
                    weight=0.75,
                    limit=limit,
                    scores=scores,
                )
            except sqlite3.DatabaseError:
                conn.close()
                if attempt == 0:
                    self._reset_corrupt_sidecar()
                    continue
                raise
            finally:
                conn.close()

            query_lower = text.lower()
            if query_lower:
                for node_id in list(scores):
                    node = self._facts.get(node_id) or self._preferences.get(node_id)
                    if node is None:
                        continue
                    if query_lower in self._typed_text_factory(node).lower():
                        scores[node_id] += 1.0

            def _sort_key(item: tuple[str, float]) -> tuple[float, str]:
                node = self._facts.get(item[0]) or self._preferences.get(item[0])
                return (item[1], _recency_tiebreak(getattr(node, "updated_at", None)))

            return sorted(scores.items(), key=_sort_key, reverse=True)[:top_k]
        return []

    def rebuild(self) -> None:
        """Force a full rebuild of the FTS5 sidecar.

        Clears the per-function signature cache and the whole-store
        signature so the incremental diff in ``_ensure_index`` re-indexes
        every function, then runs the rebuild immediately.  Used by the
        background worker's BUILD_INDEX handler.
        """
        self._indexed_sigs = {}
        self._signature = None
        self._cached_generation = None
        self._typed_indexed_sigs = {}
        self._typed_signature = None
        self._typed_cached_generation = None
        conn = self._ensure_index()
        if conn is not None:
            conn.close()
        if self._typed_text_factory is not None and (self._facts or self._preferences):
            tconn = self._ensure_typed_index()
            if tconn is not None:
                tconn.close()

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
        elif table == "memplex_typed_fts" and field_weights is not None:
            rows = conn.execute(
                "SELECT func_id, bm25(memplex_typed_fts, ?, ?, ?, ?) AS rank FROM memplex_typed_fts WHERE memplex_typed_fts MATCH ? ORDER BY rank LIMIT ?",
                (0.0, field_weights[0], field_weights[1], field_weights[2], match_query, limit),
            ).fetchall()
        elif table == "memplex_typed_fts":
            rows = conn.execute(
                "SELECT func_id, bm25(memplex_typed_fts) AS rank FROM memplex_typed_fts WHERE memplex_typed_fts MATCH ? ORDER BY rank LIMIT ?",
                (match_query, limit),
            ).fetchall()
        elif table == "memplex_typed_trigram":
            rows = conn.execute(
                "SELECT func_id, bm25(memplex_typed_trigram) AS rank FROM memplex_typed_trigram WHERE memplex_typed_trigram MATCH ? ORDER BY rank LIMIT ?",
                (match_query, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT func_id, bm25(memplex_trigram) AS rank FROM memplex_trigram WHERE memplex_trigram MATCH ? ORDER BY rank LIMIT ?",
                (match_query, limit),
            ).fetchall()
        prev_rank: float | None = None
        group_start = 0
        best_abs_rank = max((abs(float(r["rank"])) for r in rows), default=0.0)
        for idx, row in enumerate(rows):
            rank = float(row["rank"])
            # Tied bm25 ranks share the group's positional weight; without
            # this, identical documents are artificially ordered by rowid
            # (insertion order), which biases scores toward older entries.
            if prev_rank is None or abs(rank - prev_rank) > _BM25_TIE_EPSILON:
                prev_rank = rank
                group_start = idx
            pos_score = 1.0 / (group_start + 1)
            rel_mag = abs(rank) / best_abs_rank if best_abs_rank > 0.0 else pos_score
            scores[str(row["func_id"])] = scores.get(str(row["func_id"]), 0.0) + (
                weight * (0.5 * pos_score + 0.5 * rel_mag)
            )

    def _open_connection(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._path))
        conn.row_factory = sqlite3.Row
        return conn

    def _sidecar_file_stat(self) -> tuple[int, int] | None:
        try:
            st = self._path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _reset_corrupt_sidecar(self) -> None:
        for candidate in (
            self._path,
            self._path.with_name(self._path.name + "-wal"),
            self._path.with_name(self._path.name + "-shm"),
        ):
            candidate.unlink(missing_ok=True)
        self._indexed_sigs = {}
        self._signature = None
        self._cached_generation = None
        self._cached_file_stat = None
        self._typed_indexed_sigs = {}
        self._typed_signature = None
        self._typed_cached_generation = None
        self._typed_cached_file_stat = None

    def _generation_unchanged(
        self,
        cached: tuple[Any, ...] | None,
        sig: tuple | None,
        cached_stat: tuple[int, int] | None,
    ) -> bool:
        if (
            self._generation_provider is None
            or sig is None
            or cached is None
            or cached_stat is None
        ):
            return False
        return (
            self._sidecar_file_stat() == cached_stat
            and self._generation_provider() == cached
        )

    def _ensure_index(self, *, _retried: bool = False) -> sqlite3.Connection | None:
        """Open and refresh the SQLite FTS5 sidecar for the current snapshot."""
        if not self._disabled and self._generation_unchanged(
            self._cached_generation, self._signature, self._cached_file_stat
        ):
            try:
                return self._open_connection()
            except sqlite3.DatabaseError:
                self._reset_corrupt_sidecar()
        signature = self._search_signature()
        if self._disabled and self._signature == signature:
            return None

        conn = self._open_connection()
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
                self._sync_function_rows(conn)
                self._signature = signature
                self._disabled = False
            if self._generation_provider is not None:
                current_gen = self._generation_provider()
                current_stat = self._sidecar_file_stat()
                self._cached_generation = current_gen
                self._cached_file_stat = current_stat
                if (
                    self._typed_signature is not None
                    and self._typed_cached_generation == current_gen
                ):
                    self._typed_cached_file_stat = current_stat
            return conn
        except sqlite3.DatabaseError:
            conn.close()
            if not _retried:
                self._reset_corrupt_sidecar()
                return self._ensure_index(_retried=True)
            self._disabled = True
            raise
        except sqlite3.Error:
            conn.close()
            self._disabled = True
            raise

    def _sync_function_rows(self, conn: sqlite3.Connection) -> None:
        current_sigs = self._per_func_signatures()
        indexed = self._indexed_sigs
        cleared_stale_sidecar = not indexed
        if cleared_stale_sidecar:
            conn.execute("DELETE FROM memplex_fts")
            conn.execute("DELETE FROM memplex_trigram")
        to_upsert = [fid for fid, sig in current_sigs.items() if indexed.get(fid) != sig]
        to_remove = [fid for fid in indexed if fid not in current_sigs]
        fts_inserts: list[tuple[str, str, str, str]] = []
        tri_inserts: list[tuple[str, str]] = []
        for fid in to_upsert:
            func = self._functions.get(fid)
            if func is None:
                continue
            func_text = self._text_factory(func)
            if not cleared_stale_sidecar and fid in indexed:
                conn.execute("DELETE FROM memplex_fts WHERE func_id = ?", (fid,))
                conn.execute("DELETE FROM memplex_trigram WHERE func_id = ?", (fid,))
            fts_inserts.append((fid, _fts_field(func.name), _fts_field(func.domain or ""), _fts_field(func_text)))
            tri_inserts.append((fid, " ".join(_encoded_trigram_tokens(func_text))))
        if fts_inserts:
            conn.executemany(
                "INSERT INTO memplex_fts(func_id, name, domain, body) VALUES (?, ?, ?, ?)",
                fts_inserts,
            )
            conn.executemany(
                "INSERT INTO memplex_trigram(func_id, trigrams) VALUES (?, ?)",
                tri_inserts,
            )
        for fid in to_remove:
            conn.execute("DELETE FROM memplex_fts WHERE func_id = ?", (fid,))
            conn.execute("DELETE FROM memplex_trigram WHERE func_id = ?", (fid,))
        if cleared_stale_sidecar or to_upsert or to_remove:
            conn.commit()
        self._indexed_sigs = current_sigs

    def _ensure_typed_index(self, *, _retried: bool = False) -> sqlite3.Connection | None:
        """Open and refresh the FTS5 tables for Fact and Preference nodes."""
        if not self._disabled and self._generation_unchanged(
            self._typed_cached_generation, self._typed_signature, self._typed_cached_file_stat
        ):
            try:
                return self._open_connection()
            except sqlite3.DatabaseError:
                self._reset_corrupt_sidecar()
        signature = self._typed_search_signature()
        if self._disabled and self._typed_signature == signature:
            return None

        conn = self._open_connection()
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memplex_typed_fts USING fts5(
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
                CREATE VIRTUAL TABLE IF NOT EXISTS memplex_typed_trigram USING fts5(
                    func_id UNINDEXED,
                    trigrams,
                    tokenize='unicode61'
                )
                """
            )
            if self._typed_signature != signature:
                self._sync_typed_rows(conn)
                self._typed_signature = signature
                self._disabled = False
            if self._generation_provider is not None:
                current_gen = self._generation_provider()
                current_stat = self._sidecar_file_stat()
                self._typed_cached_generation = current_gen
                self._typed_cached_file_stat = current_stat
                if self._signature is not None and self._cached_generation == current_gen:
                    self._cached_file_stat = current_stat
            return conn
        except sqlite3.DatabaseError:
            conn.close()
            if not _retried:
                self._reset_corrupt_sidecar()
                return self._ensure_typed_index(_retried=True)
            self._disabled = True
            raise
        except sqlite3.Error:
            conn.close()
            self._disabled = True
            raise

    def _sync_typed_rows(self, conn: sqlite3.Connection) -> None:
        assert self._typed_text_factory is not None
        current_sigs = self._per_typed_signatures()
        indexed = self._typed_indexed_sigs
        cleared_stale = not indexed
        if cleared_stale:
            conn.execute("DELETE FROM memplex_typed_fts")
            conn.execute("DELETE FROM memplex_typed_trigram")
        to_upsert = [nid for nid, sig in current_sigs.items() if indexed.get(nid) != sig]
        to_remove = [nid for nid in indexed if nid not in current_sigs]
        fts_inserts: list[tuple[str, str, str, str]] = []
        tri_inserts: list[tuple[str, str]] = []
        for nid in to_upsert:
            node = self._facts.get(nid) or self._preferences.get(nid)
            if node is None:
                continue
            node_text = self._typed_text_factory(node)
            if not cleared_stale and nid in indexed:
                conn.execute("DELETE FROM memplex_typed_fts WHERE func_id = ?", (nid,))
                conn.execute("DELETE FROM memplex_typed_trigram WHERE func_id = ?", (nid,))
            fts_inserts.append((
                nid, _fts_field(getattr(node, "name", "") or ""),
                _fts_field(getattr(node, "domain", "") or ""), _fts_field(node_text),
            ))
            tri_inserts.append((nid, " ".join(_encoded_trigram_tokens(node_text))))
        if fts_inserts:
            conn.executemany(
                "INSERT INTO memplex_typed_fts(func_id, name, domain, body) VALUES (?, ?, ?, ?)",
                fts_inserts,
            )
            conn.executemany(
                "INSERT INTO memplex_typed_trigram(func_id, trigrams) VALUES (?, ?)",
                tri_inserts,
            )
        for nid in to_remove:
            conn.execute("DELETE FROM memplex_typed_fts WHERE func_id = ?", (nid,))
            conn.execute("DELETE FROM memplex_typed_trigram WHERE func_id = ?", (nid,))
        if cleared_stale or to_upsert or to_remove:
            conn.commit()
        self._typed_indexed_sigs = current_sigs

    def _per_typed_signatures(self) -> dict:
        assert self._typed_text_factory is not None
        sigs: dict = {}
        for collection in (self._facts, self._preferences):
            for node in collection.values():
                node_text = self._typed_text_factory(node)
                sigs[node.id] = (
                    getattr(node, "version", 1),
                    getattr(node, "updated_at", None) or "",
                    getattr(node, "content_hash", None) or "",
                    sha1(node_text.encode("utf-8")).hexdigest(),
                )
        return sigs

    def _typed_search_signature(self) -> tuple:
        return tuple(sorted(self._per_typed_signatures().items()))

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
