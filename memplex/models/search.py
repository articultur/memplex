"""Search types: QueryScope, SearchResult, SearchFilters, QueryResult."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from memplex.models.source import SourceType


class QueryScope(Enum):
    IMMEDIATE = "immediate"
    SYNTHESIS = "synthesis"
    RELATION = "relation"
    ALL = "all"


@dataclass
class SearchResult:
    func_id: str
    name: str
    domain: str
    relevance_score: float
    summary: str
    source_type: SourceType = SourceType.WIKI
    # Producers pass ISO strings (Lite/Postgres stores) or datetimes
    # (multi_path fusion); the field is a pass-through for display/JSON.
    created_at: str | datetime | None = None
    updated_at: str | datetime | None = None
    origin: str = ""
    vector_cache: Any = None
    token_estimate: int = 0
    graph_context: dict | None = None
    # ADR-013 provenance tier (4 user_direct .. 1 agent_inferred); the
    # lite fusion applies a configurable penalty to low-trust tiers so
    # external content cannot out-rank the user's own history.
    trust_tier: int = 3
    # A transcript date has its own committed source. Model-facing readers
    # revalidate that reference alongside the passage before rendering it.
    report_date_reference: str | None = None
    source_reported_at: str | None = None
    # Native multimodal screenshot/image artifact references resolved from the
    # underlying memory node's namespace or inline trajectory annotations.
    visual_refs: list[str] = field(default_factory=list)


@dataclass
class SearchFilters:
    domain: list[str] | None = None
    source_type: list[SourceType] | None = None
    confidence_min: float | None = None
    updated_after: datetime | None = None
    updated_before: datetime | None = None
    needs_review: bool | None = None
    owner: str | None = None


@dataclass
class QueryResult:
    results: list[SearchResult]
    scope: QueryScope
    latency_ms: int
    tokens_used: int = 0
    max_tokens: int = 0
    truncated: bool = False
    explanation: dict[str, Any] | None = None
    evidence_guidance: str = ""
