"""Provenance for local experiments and fail-closed LongMemEval-V2 resumes."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

from benchmarks.lme_v2_corpus import trajectory_index_mode
from benchmarks.lme_v2_scoring import METRIC_VERSION

_ROOT = Path(__file__).resolve().parents[1]
_RANKING_SETTINGS = frozenset({
    "MEMPLEX_FTS_FIELD_WEIGHTS", "MEMPLEX_LOCAL_ONNX_THREADS", "MEMPLEX_SPARSE_LEG",
    "MEMPLEX_PG_PREFERENCE_FUSION", "MEMPLEX_PG_TYPED_DENSE", "MEMPLEX_PARAGRAPH_FUSION",
    "MEMPLEX_PREMISE_RESOLUTION", "MEMPLEX_PREMISE_RESOLVE", "MEMPLEX_RAW_PARAGRAPH_LAYER",
    "MEMPLEX_TRUST_PENALTY", "MEMPLEX_TRUST_QUOTA", "MEMPLEX_TRUST_TIER2_CAP",
    "MEMPLEX_LLM_QUERY_ENHANCEMENT", "MEMPLEX_LLM_FACTUAL_CAPTURE",
})


def digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_identity() -> dict:
    """Include uncommitted benchmark and library edits in the run identity."""
    paths = [
        *_ROOT.glob("memplex/**/*.py"), *_ROOT.glob("memplex/storage/migrations/*.sql"),
        *_ROOT.glob("memplex/core/dictionaries/*.yaml"), *_ROOT.glob("benchmarks/**/*.py"),
        *_ROOT.glob("scripts/**/*.py"), _ROOT / "pyproject.toml", _ROOT / "uv.lock",
    ]
    files = {p.relative_to(_ROOT).as_posix(): file_digest(p) for p in paths if p.is_file()}
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_ROOT, text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {"revision": revision, "sha256": digest(files)}


def embedding_identity(service: Any) -> dict:
    """Record the selected implementation and content, excluding local paths and credentials."""
    encoder = getattr(service, "_embedder", None)
    name = str(getattr(service, "model", ""))
    if name.startswith(("local-onnx:", "fastembed:")):
        name = name.split(":", 1)[0]
    elif not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", name):
        name = "custom"
    info = {
        "backend": service.backend_kind,
        "dimension": service.dimension,
        "model": name,
    }
    path = getattr(encoder, "model_path", None)
    if info["backend"] == "local_onnx" and path:
        from memplex.retrieval.onnx_bootstrap import local_onnx_identity

        info.update(local_onnx_identity(encoder, service.dimension))
        # Runtime and batch shape can change quantized results even in
        # the same embedding space. Do not import optional drivers here.
        info["execution"] = {
            "threads": getattr(encoder, "intra_op_threads", None),
            "batch_size": getattr(service, "batch_size", None),
            **{name: getattr(sys.modules.get(name), "__version__", None)
               for name in ("onnxruntime", "tokenizers")},
        }
    return info


def experiment(
    *, mode: str, questions: list[dict], corpus: Path, haystack: dict[str, list[str]],
    top_k: int, max_images: int, orchestrated: bool, answerer: str, judge: str,
    embedding: dict | None = None, media: dict | None = None,
) -> dict:
    """Bind records to a fixed sample, corpus projection, scorer, models and budget."""
    ids = [q["id"] for q in questions]
    if not ids or len(set(ids)) != len(ids) or any(not haystack.get(key) for key in ids):
        raise ValueError("expected nonempty unique questions and complete haystacks")
    if max_images < 0 or top_k < 1:
        raise ValueError("invalid retrieval or image budget")
    spec = {
        "source": source_identity(), "metric": METRIC_VERSION, "mode": mode, "n": len(ids),
        "trajectory_index": trajectory_index_mode(),
        "questions_sha256": digest(questions), "trajectories_sha256": file_digest(corpus),
        "haystack_sha256": digest({key: haystack[key] for key in ids}),
        "top_k": top_k, "max_images": max_images, "excerpt_chars": 1500, "context_chars": 20000,
        "orchestrated": orchestrated, "answerer": answerer, "judge": judge, "embedding": embedding,
        "media": media,
        "runtime": {"python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version},
        "settings_sha256": digest({
            k: v for k, v in os.environ.items()
            if (k in _RANKING_SETTINGS or k.startswith((
                "LME2_A11Y_", "MEMPLEX_RETRIEVAL_", "MEMPLEX_RERANKER_", "MEMPLEX_EMBEDDING_",
            )))
            and not any(part in k for part in ("SECRET", "KEY", "PASSWORD", "TOKEN", "URL"))
        }),
    }
    return {"id": digest(spec), **spec}


def read_records(path: Path, protocol: dict, allowed: set[str]) -> dict[str, dict]:
    """Legacy, foreign and duplicate rows are never silently included or discarded."""
    rows: dict[str, dict] = {}
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("protocol_id") != protocol["id"]:
                raise ValueError(f"incompatible benchmark record {path}:{number}. Use a fresh output or cache path.")
            key = row.get("id")
            if not isinstance(key, str) or key not in allowed or key in rows:
                raise ValueError(f"unknown or duplicate question in {path}:{number}")
            rows[key] = row
    return rows
