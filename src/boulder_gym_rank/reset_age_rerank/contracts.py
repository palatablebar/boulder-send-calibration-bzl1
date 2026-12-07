from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResetAgeRerankConfig:
    """Freshness decay parameters tied to an upstream policy config_hash."""

    half_life_days: float = 14.0
    freshness_weight: float = 0.45
    config_hash: str = "default-cfg"


@dataclass(frozen=True)
class RouteScheduleMeta:
    """Candidate route reset schedule metadata with half-open validity bounds."""

    route_id: str
    base_score: float
    set_at_utc: str
    strip_at_utc: str
    status: str = "active"


@dataclass(frozen=True)
class ResetAgeRerankItem:
    """Active route with freshness-weighted score inside [set_at, strip_at)."""

    route_id: str
    base_score: float
    age_days: float
    decay_multiplier: float
    freshness_bonus: float
    adjusted_score: float
    window_status: str


@dataclass(frozen=True)
class FilteredStripRecord:
    """Intercepted route rejected because it lies outside [set_at, strip_at) or is non-active."""

    route_id: str
    set_at_utc: str
    strip_at_utc: str
    query_time_utc: str
    reason_code: str


@dataclass(frozen=True)
class ResetAgeRerankResult:
    """Reranking output separating active freshness-boosted routes from stripped records."""

    active_items: tuple[ResetAgeRerankItem, ...]
    filtered_records: tuple[FilteredStripRecord, ...]
    half_life_days: float
    freshness_weight: float
    config_hash: str
    cache_hit: bool
