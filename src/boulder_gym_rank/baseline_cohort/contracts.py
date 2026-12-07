"""Member baseline cohort sharing contracts.

The recommendation pipeline always fits its feature-standardization reference on the
intermediate V-grade band (``MID_GRADE_MIN..MID_GRADE_MAX``).  Members whose recorded
sample count is below ``personal_min_samples`` must not trigger a noisy per-person fit:
they are routed to a shared cohort baseline so that z-scores stay stable and the frozen
statistics / score caches are reusable across members.  Members with enough samples get a
personal baseline shrunk toward the shared mid-grade anchor.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Intermediate difficulty band used as the standing feature-fit anchor (V3..V5).
MID_GRADE_MIN: int = 3
MID_GRADE_MAX: int = 5
MID_GRADE_ANCHOR_GRADE: int = (MID_GRADE_MIN + MID_GRADE_MAX) // 2  # 4

#: A member needs at least this many recorded sends to be eligible for a personal baseline.
PERSONAL_MIN_SAMPLES: int = 20

#: Minimum number of catalog routes inside a grade band before a band cohort may be fitted.
MIN_BAND_ROUTES: int = 2

#: Empirical-Bayes shrinkage prior strength (in pseudo-samples) toward the mid anchor.
DEFAULT_PRIOR_STRENGTH: float = 12.0

#: Cohort strategies.
STRATEGY_MID_ANCHOR = "mid_anchor"
STRATEGY_GRADE_BAND = "grade_band"

#: Baseline kinds.
KIND_SHARED_MID_ANCHOR = "SHARED_MID_ANCHOR"
KIND_SHARED_GRADE_COHORT = "SHARED_GRADE_COHORT"
KIND_PERSONAL_SHRUNK = "PERSONAL_SHRUNK"

#: Decision reason codes surfaced on the recommendation slip and cohort registry.
REASON_SHARED_MID_ANCHOR = "BASELINE_SHARED_MID_GRADE_ANCHOR_LOW_SAMPLES"
REASON_SHARED_GRADE_COHORT = "BASELINE_SHARED_GRADE_COHORT_LOW_SAMPLES"
REASON_COHORT_FALLBACK_MID = "BASELINE_COHORT_ROUTE_TOO_SPARSE_FALLBACK_MID"
REASON_PERSONAL_SUFFICIENT = "BASELINE_PERSONAL_SAMPLE_SUFFICIENT"
REASON_PERSONAL_NO_HISTORY = "BASELINE_PERSONAL_NO_HISTORY_ANCHORED"


@dataclass(frozen=True)
class GradeBand:
    """Discrete V-grade bucket used for cohort assignment."""

    band_key: str
    label_zh: str
    grade_min: int
    grade_max: int
    is_mid_anchor_band: bool

    def contains(self, grade: int) -> bool:
        return self.grade_min <= int(grade) <= self.grade_max


# Ordered from low to high grade.
GRADE_BANDS: tuple[GradeBand, ...] = (
    GradeBand("beginner", "初级 V0-V2", 0, 2, False),
    GradeBand(
        "intermediate",
        "中级 V3-V5",
        MID_GRADE_MIN,
        MID_GRADE_MAX,
        True,
    ),
    GradeBand("advanced", "高级 V6-V9", 6, 9, False),
    GradeBand("expert", "专家 V10-V14", 10, 14, False),
)


def grade_band_for(grade: int) -> GradeBand:
    """Map a validated V-grade (0..14) to its cohort grade band."""
    value = int(grade)
    for band in GRADE_BANDS:
        if band.contains(value):
            return band
    # Defensive clamp for values outside the validated contract range.
    if value < 0:
        return GRADE_BANDS[0]
    return GRADE_BANDS[-1]


@dataclass(frozen=True)
class BaselineAssignment:
    """The deterministic baseline-sharing decision for one recommendation member."""

    member_id: str
    max_v_grade: int
    sample_count: int
    personal_min_samples: int
    grade_band: str
    grade_band_label: str
    baseline_kind: str
    baseline_id: str
    cohort_key: str
    reason_code: str
    detail: str
    stats_hash: str = ""
    shared_member_count: int = 0

    def to_dict(self) -> dict[str, object]:
        """Serialize the assignment for JSON recommendation output."""
        return {
            "member_id": self.member_id,
            "max_v_grade": self.max_v_grade,
            "sample_count": self.sample_count,
            "personal_min_samples": self.personal_min_samples,
            "grade_band": self.grade_band,
            "grade_band_label": self.grade_band_label,
            "baseline_kind": self.baseline_kind,
            "baseline_id": self.baseline_id,
            "cohort_key": self.cohort_key,
            "reason_code": self.reason_code,
            "detail": self.detail,
            "stats_hash": self.stats_hash,
            "shared_member_count": self.shared_member_count,
        }
