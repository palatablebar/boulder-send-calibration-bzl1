from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_WALL_ANGLES: tuple[str, ...] = ("slab", "vertical", "overhang", "roof")
MIN_WINGSPAN_CM: float = 115.0
MAX_WINGSPAN_CM: float = 235.0
DEFAULT_WINGSPAN_CM: float = 172.0
MIN_V_GRADE: int = 0
MAX_V_GRADE: int = 14
DEFAULT_TOP_K: int = 8
MAX_TOP_K: int = 40

SENTINEL_VALUES: frozenset[str] = frozenset(
    {"", "-", "--", "n/a", "na", "null", "none", "unknown", "nan", "inf", "-inf"}
)


@dataclass(frozen=True)
class ClimberRequest:
    """Raw incoming recommendation request from a climbing gym member."""

    member_id: Any
    wingspan_cm: Any = DEFAULT_WINGSPAN_CM
    ape_index_cm: Any = 0.0
    max_v_grade: Any = 3
    flash_v_grade: Any = 2
    session_fatigue_ratio: Any = 0.0
    preferred_angles: tuple[str, ...] = ()
    recent_sends: tuple[str, ...] = ()
    excluded_route_ids: tuple[str, ...] = ()
    query_time_utc: Any = ""
    top_k: Any = DEFAULT_TOP_K


@dataclass(frozen=True)
class IsolatedClimberAnomaly:
    """Audit record for an invalid or out-of-bounds climber field or record."""

    member_id: str
    field_name: str
    raw_value: str
    reason_code: str
    severity: str
    detail: str


@dataclass(frozen=True)
class SanitizedClimberContext:
    """Validated climber state ready for feature normalization and send scoring."""

    member_id: str
    wingspan_cm: float
    ape_index_cm: float
    reach_ratio: float
    max_v_grade: int
    flash_v_grade: int
    target_min_v: int
    target_max_v: int
    stamina_factor: float
    preferred_angles: tuple[str, ...]
    recent_send_ids: frozenset[str]
    excluded_route_ids: frozenset[str]
    query_time_utc: str
    top_k: int
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClimberPrepResult:
    """Batch outcome containing sanitized contexts and quarantined anomalies."""

    contexts: tuple[SanitizedClimberContext, ...] = ()
    isolated_anomalies: tuple[IsolatedClimberAnomaly, ...] = ()
    quarantined_member_ids: tuple[str, ...] = ()
    processed_count: int = 0
    accepted_count: int = 0
    quarantined_count: int = 0
    warning_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
