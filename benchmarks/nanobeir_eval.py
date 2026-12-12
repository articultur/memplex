"""Offline NanoBEIR ranking through the public Lite query path.

One independent, newly populated store per corpus. The optional DuckDB
reader accepts the three local NanoBEIR Parquet splits. See the retrieval
evaluation guide for the protocol and for comparisons with raw BM25.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.metrics import ndcg_at_k, recall_at_k
from benchmarks.protocol import digest, embedding_identity, file_digest, source_identity
from memplex.config import load_config
from memplex.models import Function, SourceDocument, SourceType
from memplex.retrieval.bm25 import local_bm25_search
from memplex.service import MemplexService

_STAMP = "2025-01-01T00:00:00"
_K = 10
_Rows = Iterable[tuple[str, str]]


@dataclass(frozen=True)
class Corpus:
    docs: dict[str, str]
    queries: dict[str, str]
    labels: dict[str, set[str]]


def _unique(rows: _Rows, *, allow_blank: bool = False) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, body in rows:
        if not isinstance(key, str) or not key or key in result or not isinstance(body, str):
            raise ValueError("invalid or duplicate document/query")
        if not allow_blank and not body.strip():
            raise ValueError("empty question")
        result[key] = body
    if not result:
        raise ValueError("empty split")
    return result


def corpus(documents: _Rows, questions: _Rows, pairs: _Rows) -> Corpus:
    # Some public abstracts have no text but do have relevance judgments.
    docs, queries = _unique(documents, allow_blank=True), _unique(questions)
    labels: dict[str, set[str]] = {key: set() for key in queries}
    for query, document in pairs:
        if query not in queries or document not in docs:
            raise ValueError("unknown ID in relevance labels")
        labels[query].add(document)
    if not all(labels.values()):
        raise ValueError("missing relevance labels")
    return Corpus(docs, queries, labels)


def _seed(service: MemplexService, docs: dict[str, str]) -> dict[str, str]:
    internal = {}
    with service.store.deferred_commit():
        for key, body in docs.items():
            # Some Wikipedia titles contain slashes or differ only in case.
            # Keep corpus labels distinct even when their text is identical.
            code = hashlib.sha256(key.encode()).hexdigest()
            uid = "d" + key if re.fullmatch("[a-zA-Z0-9_-]{1,127}", key) else "x" + code
            internal[uid] = key
            node = Function(
                id=uid, name=body, name_normalized=code, domain=None, memory_type="function",
                source_type=SourceType.WIKI, created_at=_STAMP, updated_at=_STAMP,
            )
            service.store.add(node, SourceDocument(type="nanobeir", content=body, source_type=SourceType.WIKI))
    if service.store.count_functions() != len(docs) or len(internal) != len(docs):
        raise ValueError("document count changed during ingestion")
    return internal


def _scores(ids: list[str], gold: set[str]) -> dict[str, float]:
    if len(ids) > _K or len(set(ids)) != len(ids):
        raise ValueError("invalid or duplicate ranked result")
    return {
        "top1": int(bool(ids and ids[0] in gold)), "hit": int(bool(gold.intersection(ids))),
        "recall": recall_at_k(ids, list(gold), _K), "ndcg": ndcg_at_k(ids, list(gold), _K),
    }


def _summary(rows: list[dict], arm: str) -> dict[str, float]:
    return {key: round(statistics.mean(row[arm][key] for row in rows), 6) for key in rows[0][arm]}


def evaluate(data: Corpus, *, require_backend: str | None = None, bm25: bool = False) -> dict[str, Any]:
    rows = []
    with tempfile.TemporaryDirectory(prefix="memplex-nanobeir-") as folder:
        config = load_config()
        config.storage.backend = "lite"
        config.storage.path = folder
        config.llm.query_enhancement = False
        service = MemplexService(config=config)
        service.start()
        try:
            identity = embedding_identity(service._embedding_service)
            if require_backend and identity["backend"] != require_backend:
                raise ValueError(f"expected backend {require_backend}, got {identity['backend']}")
            start = time.perf_counter()
            names = _seed(service, data.docs)
            seed_s = time.perf_counter() - start
            for qid, question in data.queries.items():
                start = time.perf_counter()
                response = service.query(question, top_k=_K, max_tokens=0, orchestrated=False)
                ms = round(1000 * (time.perf_counter() - start), 3)
                ids = [names[item.func_id] for item in response.results]
                gold = data.labels[qid]
                row = {"qid": qid, "ms": ms, "ids": ids, "service": _scores(ids, gold)}
                if bm25:
                    raw = local_bm25_search(text=question, functions=names, text_factory=data.docs.__getitem__,
                                            top_k=_K, bm25_only=True)
                    row["bm25"] = _scores([key for key, _, _ in raw], gold)
                rows.append(row)
        finally:
            service.stop()
    warm = sorted(row["ms"] for row in rows[1:])
    empty = {key for key, body in data.docs.items() if not body.strip()}
    return {
        "docs": len(data.docs), "n": len(rows), "backend": identity["backend"], "embedding": identity,
        "empty_docs": len(empty), "empty_relevant_docs": len(empty.intersection(set().union(*data.labels.values()))),
        "seed_s": round(seed_s, 3), "first_ms": rows[0]["ms"],
        "warm_p95_ms": warm[math.ceil(.95 * len(warm)) - 1] if warm else None,
        "queries": rows, "service": _summary(rows, "service"),
        **({"bm25": _summary(rows, "bm25")} if bm25 else {}),
    }


def _run(root: Path, args: argparse.Namespace) -> dict:
    import duckdb

    files = {}
    for split in ("corpus", "queries", "qrels"):
        parts = sorted((root / split).glob("*.parquet"))
        if not parts:
            raise ValueError(f"missing {split} in {root.name}")
        files[split] = parts
    inputs = {str(p.relative_to(root)): file_digest(p) for parts in files.values() for p in parts}
    with duckdb.connect(config={"threads": "1"}) as db:
        def read(split: str) -> _Rows:
            cols = ("query-id", "corpus-id") if split == "qrels" else ("_id", "text")
            for path in files[split]:
                relation = db.read_parquet(str(path))
                if tuple(relation.columns) != cols:
                    raise ValueError(f"invalid NanoBEIR schema in {split}")
                yield from relation.fetchall()

        data = corpus(read("corpus"), read("queries"), read("qrels"))
    result = evaluate(data, require_backend=args.require_backend, bm25=args.bm25)
    return {"dataset": root.name, "files": inputs, "duckdb": duckdb.__version__, **result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bm25", action="store_true")
    parser.add_argument("--require-backend", choices=("local_onnx", "hashed_lexical"))
    args = parser.parse_args()
    if args.output.exists() or len({root.name for root in args.datasets}) != len(args.datasets):
        parser.error("use a fresh output file and distinct dataset names")
    source = source_identity()
    results = [_run(root, args) for root in args.datasets]
    if source != source_identity() or len({digest(r["embedding"]) for r in results}) != 1:
        raise ValueError("source or embedding changed during benchmark")
    macro = {arm: _summary(results, arm) for arm in ("service", "bm25") if arm in results[0]}
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({"protocol": "nanobeir-v1", "source": source, "top_k": _K, "macro": macro,
                   "datasets": results}, out, ensure_ascii=False, indent=2)
    print(json.dumps(macro))


if __name__ == "__main__":
    main()
