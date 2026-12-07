from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

CANONICAL_WALL_ANGLES: tuple[str, ...] = ("slab", "vertical", "overhang", "roof")


@dataclass(frozen=True)
class AngleQuotaSpec:
    """Exact Decimal target shares and sliding-window non-consecutive constraints."""

    angle_ratios: dict[str, Decimal | str | float]
    target_k: int = 8
    window_size: int = 3
    max_consecutive_same_angle: int = 1


@dataclass(frozen=True)
class AngleQuotaAllocation:
    """Conserved integer slot allocation across wall angle categories."""

    target_k: int
    quotas_by_angle: dict[str, int]
    exact_remainders: dict[str, str]
    total_allocated: int
    conserved: bool


@dataclass(frozen=True)
class WallAngleDivMixCandidate:
    """Scored route candidate entering wall-angle diversification."""

    route_id: str
    wall_angle_type: str
    rerank_score: float
    send_probability: float = 0.5
    v_grade: int = 3


@dataclass(frozen=True)
class DiversifiedRouteEntry:
    """Ordered output entry after quota-bounded sliding-window diversification."""

    route_id: str
    wall_angle_type: str
    final_position: int
    rerank_score: float
    send_probability: float
    v_grade: int
    constraint_relaxed: bool
    mix_reason: str


@dataclass(frozen=True)
class WallAngleMixResult:
    """Final diversified route list with quota conservation and streak diagnostics."""

    entries: tuple[DiversifiedRouteEntry, ...]
    allocation: AngleQuotaAllocation
    max_consecutive_observed: int
    window_violations_after: int
    relaxed_count: int
    angle_distribution: dict[str, int] = field(default_factory=dict)
