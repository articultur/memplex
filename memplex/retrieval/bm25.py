"""Local BM25 and n-gram ranking helpers shared across storage backends."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from typing import TypeVar

_TOKEN_RE = re.compile(r"[a-z0-9_./:-]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_IDENTIFIER_PARTS = re.compile(r"[_\-./:]+")
_BM25_K1 = 1.5
_BM25_B = 0.75
_Key = TypeVar("_Key")
_Document = TypeVar("_Document")

# High-frequency function words filtered from query terms when content terms
# exist, so conversational framing ("can you suggest some ... that would ...")
# does not dilute BM25/FTS5 scoring. Queries consisting solely of stopwords
# fall back to the unfiltered terms.
_SEARCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "am", "an", "and", "any", "are", "as", "at", "be", "been",
        "being", "but", "by", "can", "could", "did", "do", "does", "for", "from",
        "had", "has", "have", "he", "her", "here", "him", "his", "how", "i", "if",
        "in", "into", "is", "it", "its", "just", "may", "me", "might", "mine",
        "must", "my", "no", "not", "of", "on", "or", "our", "ours", "please",
        "shall", "she", "should", "so", "some", "tell", "than", "that", "the",
        "their", "them", "then", "there", "these", "they", "this", "those", "to",
        "too", "us", "very", "was", "we", "were", "what", "when", "where",
        "which", "who", "whom", "why", "will", "with", "would", "you", "your",
        "yours",
        "的", "了", "是", "在", "和", "有", "我", "你", "他", "她", "它", "们",
        "这", "那", "个", "就", "都", "也", "很", "不", "吗", "呢", "吧", "啊",
        "请问", "什么", "哪些", "怎么",
    }
)


def lexical_hash_weight(domains: Iterable[str]) -> float:
    """Discount repeated word evidence in a hybrid candidate pool.

    Trajectory steps share their goal and page title across many observations.
    In a pool of only procedures and error records, preserve the full
    character and stem signal to distinguish those steps.
    """
    return 1.0 if all(domain in {"procedure", "error-gotcha"} for domain in domains) else 0.25


def _filter_query_terms(terms: list[str]) -> list[str]:
    """Drop high-frequency stopwords from *terms*, preserving all if none remain."""
    if not terms:
        return terms
    filtered = [term for term in terms if term not in _SEARCH_STOPWORDS]
    return filtered or terms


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


def local_bm25_search(
    *,
    text: str,
    functions: Mapping[_Key, _Document],
    text_factory: Callable[[_Document], str],
    top_k: int,
    bm25_only: bool = False,
) -> list[tuple[_Document, str, float]]:
    """Rank documents with BM25 and optional phrase and trigram boosts."""
    query_terms = _filter_query_terms(_tokenize_search_text(text))
    query_term_counts = Counter(query_terms)
    query_ngrams = set() if bm25_only else _character_ngrams(" ".join(query_terms))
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

    raw_scores.sort(
        key=lambda x: (x[0], _recency_tiebreak(getattr(x[1], "updated_at", None))),
        reverse=True,
    )
    return [(func, func_text, score) for score, func, func_text in raw_scores[:top_k]]
