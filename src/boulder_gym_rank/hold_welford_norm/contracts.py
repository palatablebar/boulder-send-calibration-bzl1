from __future__ import annotations

from dataclasses import dataclass

FEATURE_NAMES: tuple[str, ...] = (
    "hold_spacing_cm",
    "wall_tilt_deg",
    "grade_delta",
    "crux_density",
    "hold_incut_score",
)
DEFAULT_EPSILON: float = 1e-8
DEFAULT_Z_CLIP: float = 6.0


@dataclass(frozen=True)
class RouteFeatureVector:
    """Numeric feature payload extracted for a candidate boulder problem."""

    route_id: str
    hold_spacing_cm: float
    wall_tilt_deg: float
    grade_delta: float
    crux_density: float
    hold_incut_score: float
    is_valid: bool = True

    def as_tuple(self) -> tuple[float, ...]:
        """Return feature values in canonical FEATURE_NAMES order."""
        return (
            float(self.hold_spacing_cm),
            float(self.wall_tilt_deg),
            float(self.grade_delta),
            float(self.crux_density),
            float(self.hold_incut_score),
        )


@dataclass(frozen=True)
class WelfordFeatureStats:
    """Immutable snapshot of fitted single-pass Welford feature moments."""

    feature_names: tuple[str, ...]
    count: int
    means: tuple[float, ...]
    m2s: tuple[float, ...]
    variances: tuple[float, ...]
    stds: tuple[float, ...]
    eps: float
    frozen: bool
    stats_hash: str


@dataclass(frozen=True)
class NormalizedRouteFeatures:
    """Standardized z-score feature vector for one candidate boulder problem."""

    route_id: str
    z_vector: tuple[float, ...]
    raw_vector: tuple[float, ...]
    clipped_flags: tuple[bool, ...]
    is_valid: bool
    stats_hash: str

    def as_dict(self) -> dict[str, float]:
        """Map canonical feature names to normalized z-score values."""
        return dict(zip(FEATURE_NAMES, self.z_vector))


@dataclass(frozen=True)
class WelfordBatchReport:
    """Batch normalization output together with frozen statistics diagnostics."""

    stats: WelfordFeatureStats
    normalized_items: tuple[NormalizedRouteFeatures, ...]
    zero_variance_features: tuple[str, ...]
    valid_count: int
    invalid_count: int
