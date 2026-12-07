from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StalePolicyVersionError(RuntimeError):
    """Raised when a policy publish or rollback targets an outdated version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Stale policy submission: expected version {expected_version}, "
            f"active version is {actual_version}."
        )


@dataclass(frozen=True)
class BoulderPolicySpec:
    """Validated wall-angle quota, decay, and scoring calibration policy."""

    angle_ratios: dict[str, str]
    window_size: int = 3
    max_consecutive_same_angle: int = 1
    half_life_days: float = 14.0
    freshness_weight: float = 0.45
    temperature: float = 1.25
    reach_weight: float = 0.35
    grade_penalty_weight: float = 0.60
    incut_weight: float = 0.25
    spacing_weight: float = 0.15
    tilt_weight: float = 0.10
    logit_bias: float = 0.10
    published_by: str = "setter_admin"
    note: str = ""

    def to_canonical_dict(self) -> dict[str, Any]:
        """Serialize policy parameters into a deterministic dictionary for hashing."""
        return {
            "angle_ratios": {k: str(v) for k, v in sorted(self.angle_ratios.items())},
            "window_size": int(self.window_size),
            "max_consecutive_same_angle": int(self.max_consecutive_same_angle),
            "half_life_days": round(float(self.half_life_days), 8),
            "freshness_weight": round(float(self.freshness_weight), 8),
            "temperature": round(float(self.temperature), 8),
            "reach_weight": round(float(self.reach_weight), 8),
            "grade_penalty_weight": round(float(self.grade_penalty_weight), 8),
            "incut_weight": round(float(self.incut_weight), 8),
            "spacing_weight": round(float(self.spacing_weight), 8),
            "tilt_weight": round(float(self.tilt_weight), 8),
            "logit_bias": round(float(self.logit_bias), 8),
        }


@dataclass(frozen=True)
class PolicyRevisionRecord:
    """Persisted policy revision record stored inside SQLite WAL."""

    version: int
    config_hash: str
    spec: BoulderPolicySpec
    is_active: bool
    published_by: str
    note: str
    created_at_utc: str


@dataclass(frozen=True)
class PolicyMutationResult:
    """Result of policy bootstrap, publish, or rollback with invalidation targets."""

    action: str
    active_revision: PolicyRevisionRecord
    previous_version: int
    invalidated_targets: tuple[str, ...]
    evicted_cache_entries: dict[str, int]
