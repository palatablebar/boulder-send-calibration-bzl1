from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RankerCalibrationConfig:
    """Calibrated scoring weights and temperature tied to a policy config_hash."""

    temperature: float = 1.25
    reach_weight: float = 0.35
    grade_penalty_weight: float = 0.60
    incut_weight: float = 0.25
    spacing_weight: float = 0.15
    tilt_weight: float = 0.10
    logit_bias: float = 0.10
    recent_send_penalty: float = 0.55
    angle_pref_bonus: float = 0.20
    config_hash: str = "default-cfg"


@dataclass(frozen=True)
class RankCandidateInput:
    """Per-route candidate payload carrying frozen-stat normalized features and mask flag."""

    route_id: str
    wall_angle_type: str
    raw_logit: float
    z_spacing: float
    z_tilt: float
    z_grade_delta: float
    z_crux_density: float
    z_incut: float
    reach_compatibility: float = 1.0
    grade_gap: float = 0.0
    is_preferred_angle: bool = False
    is_recent_send: bool = False
    is_valid: bool = True


@dataclass(frozen=True)
class ScoredRouteCandidate:
    """Ranked candidate output with numerically stable probability and energy score."""

    route_id: str
    wall_angle_type: str
    raw_logit: float
    calibrated_logit: float
    send_probability: float
    list_softmax_weight: float
    energy_score: float
    is_valid: bool
    rank_reason: str
    z_spacing: float = 0.0
    z_tilt: float = 0.0
    factor_contributions: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SendRankBatchResult:
    """Batch ranking result containing calibrated candidates and probability diagnostics."""

    scored_candidates: tuple[ScoredRouteCandidate, ...]
    log_sum_exp: float
    probability_sum: float
    valid_count: int
    masked_count: int
    config_hash: str
    cache_hit: bool
