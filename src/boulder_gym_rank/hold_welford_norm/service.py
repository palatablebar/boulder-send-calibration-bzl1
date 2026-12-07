from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable

from boulder_gym_rank.hold_welford_norm.contracts import (
    DEFAULT_EPSILON,
    DEFAULT_Z_CLIP,
    FEATURE_NAMES,
    NormalizedRouteFeatures,
    RouteFeatureVector,
    WelfordBatchReport,
    WelfordFeatureStats,
)


def freeze_moment_snapshot(
    feature_names: tuple[str, ...],
    count: int,
    means: Iterable[float],
    variances: Iterable[float],
    eps: float = DEFAULT_EPSILON,
) -> WelfordFeatureStats:
    """Build a frozen, hashed Welford snapshot from (possibly shrunk) moments."""
    means_t = tuple(float(m) for m in means)
    variances_t = tuple(max(0.0, float(v)) for v in variances)
    if len(means_t) != len(variances_t):
        raise ValueError("means and variances must have identical length.")
    stds = tuple(math.sqrt(var + eps) for var in variances_t)
    m2s = tuple(var * max(1, int(count)) for var in variances_t)
    payload = {
        "feature_names": list(feature_names),
        "count": int(count),
        "means": [round(m, 12) for m in means_t],
        "variances": [round(v, 12) for v in variances_t],
        "eps": float(eps),
    }
    stats_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return WelfordFeatureStats(
        feature_names=feature_names,
        count=int(count),
        means=means_t,
        m2s=m2s,
        variances=variances_t,
        stds=stds,
        eps=float(eps),
        frozen=True,
        stats_hash=stats_hash,
    )


class WelfordOnlineAccumulator:
    """Single-pass Welford moment accumulator resistant to catastrophic cancellation."""

    def __init__(
        self,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        eps: float = DEFAULT_EPSILON,
    ) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be strictly positive.")
        self.feature_names = feature_names
        self.dim = len(feature_names)
        self.eps = float(eps)
        self.count: int = 0
        self.means: list[float] = [0.0] * self.dim
        self.m2s: list[float] = [0.0] * self.dim
        self.frozen: bool = False

    def update(self, vector: tuple[float, ...] | list[float], is_valid: bool = True) -> bool:
        """Incorporate one valid observation using Welford recurrence."""
        if self.frozen:
            raise RuntimeError("Cannot update Welford accumulator after statistics are frozen.")
        if not is_valid:
            return False
        if len(vector) != self.dim:
            raise ValueError(f"Expected {self.dim} features, received {len(vector)}.")
        values = [float(v) for v in vector]
        if not all(math.isfinite(v) for v in values):
            return False

        self.count += 1
        n = self.count
        for idx, val in enumerate(values):
            delta = val - self.means[idx]
            new_mean = self.means[idx] + delta / n
            delta2 = val - new_mean
            self.means[idx] = new_mean
            # Clamp M2 non-negative to guard against floating-point rounding near zero.
            self.m2s[idx] = max(0.0, self.m2s[idx] + delta * delta2)
        return True

    def freeze(self) -> WelfordFeatureStats:
        """Freeze current running moments into an immutable, hashed statistics snapshot."""
        self.frozen = True
        return self.snapshot()

    def snapshot(self) -> WelfordFeatureStats:
        """Compute population variances and stabilized standard deviations without division by zero."""
        if self.count == 0:
            variances = tuple(0.0 for _ in range(self.dim))
        else:
            variances = tuple(max(0.0, m2 / self.count) for m2 in self.m2s)
        stds = tuple(math.sqrt(var + self.eps) for var in variances)
        payload = {
            "feature_names": list(self.feature_names),
            "count": self.count,
            "means": [round(m, 12) for m in self.means],
            "variances": [round(v, 12) for v in variances],
            "eps": self.eps,
        }
        stats_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return WelfordFeatureStats(
            feature_names=self.feature_names,
            count=self.count,
            means=tuple(self.means),
            m2s=tuple(self.m2s),
            variances=variances,
            stds=stds,
            eps=self.eps,
            frozen=self.frozen,
            stats_hash=stats_hash,
        )


class HoldWelfordNormService:
    """Fit, freeze, and apply Welford standardization to hold spacing and wall tilt features."""

    def __init__(
        self,
        eps: float = DEFAULT_EPSILON,
        z_clip: float = DEFAULT_Z_CLIP,
    ) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be positive.")
        if z_clip <= 0.0:
            raise ValueError("z_clip must be positive.")
        self.eps = float(eps)
        self.z_clip = float(z_clip)
        self._frozen_stats: WelfordFeatureStats | None = None

    @property
    def frozen_stats(self) -> WelfordFeatureStats | None:
        """Return currently loaded frozen Welford feature statistics."""
        return self._frozen_stats

    def fit_freeze(self, items: Iterable[RouteFeatureVector]) -> WelfordFeatureStats:
        """Compute single-pass Welford statistics over valid items and freeze them."""
        acc = WelfordOnlineAccumulator(feature_names=FEATURE_NAMES, eps=self.eps)
        for item in items:
            acc.update(item.as_tuple(), is_valid=item.is_valid)
        stats = acc.freeze()
        self._frozen_stats = stats
        return stats

    def load_frozen_stats(self, stats: WelfordFeatureStats) -> None:
        """Load externally persisted frozen statistics for batch-invariant inference."""
        if not stats.frozen:
            raise ValueError("Loaded WelfordFeatureStats must be marked frozen=True.")
        self._frozen_stats = stats

    def transform_single(
        self,
        item: RouteFeatureVector,
        stats: WelfordFeatureStats | None = None,
    ) -> NormalizedRouteFeatures:
        """Standardize a single route feature vector using strictly frozen statistics."""
        active_stats = stats or self._frozen_stats
        if active_stats is None:
            raise RuntimeError("Welford statistics have not been fitted or loaded.")
        raw = item.as_tuple()
        if not item.is_valid or not all(math.isfinite(v) for v in raw):
            zeros = tuple(0.0 for _ in raw)
            flags = tuple(False for _ in raw)
            return NormalizedRouteFeatures(
                route_id=item.route_id,
                z_vector=zeros,
                raw_vector=raw,
                clipped_flags=flags,
                is_valid=False,
                stats_hash=active_stats.stats_hash,
            )

        z_vals: list[float] = []
        clipped: list[bool] = []
        for idx, value in enumerate(raw):
            mean = active_stats.means[idx]
            var = active_stats.variances[idx]
            # Constant feature column (var == 0) yields exact 0.0 z-score without division instability.
            if var <= 0.0 or active_stats.count <= 1:
                z = 0.0
            else:
                denom = math.sqrt(var + active_stats.eps)
                z = (value - mean) / denom
            if z > self.z_clip:
                z = self.z_clip
                clipped.append(True)
            elif z < -self.z_clip:
                z = -self.z_clip
                clipped.append(True)
            else:
                clipped.append(False)
            z_vals.append(z)

        return NormalizedRouteFeatures(
            route_id=item.route_id,
            z_vector=tuple(z_vals),
            raw_vector=raw,
            clipped_flags=tuple(clipped),
            is_valid=True,
            stats_hash=active_stats.stats_hash,
        )

    def transform_batch(
        self,
        items: Iterable[RouteFeatureVector],
        stats: WelfordFeatureStats | None = None,
    ) -> WelfordBatchReport:
        """Transform a batch element-wise using frozen statistics without cross-sample leakage."""
        item_list = list(items)
        active_stats = stats or self._frozen_stats
        if active_stats is None:
            active_stats = self.fit_freeze(item_list)

        normalized = tuple(self.transform_single(item, stats=active_stats) for item in item_list)
        zero_var_names = tuple(
            name
            for name, var in zip(active_stats.feature_names, active_stats.variances)
            if var <= 1e-12
        )
        valid_count = sum(1 for entry in normalized if entry.is_valid)
        invalid_count = len(normalized) - valid_count
        return WelfordBatchReport(
            stats=active_stats,
            normalized_items=normalized,
            zero_variance_features=zero_var_names,
            valid_count=valid_count,
            invalid_count=invalid_count,
        )

    @staticmethod
    def build_feature_vector(
        route: dict[str, Any],
        climber_max_v_grade: int,
        is_valid: bool = True,
    ) -> RouteFeatureVector:
        """Construct a RouteFeatureVector from raw route metadata and climber grade level."""
        v_grade = int(route.get("v_grade", 3))
        crux_moves = max(1, int(route.get("crux_move_count", 6)))
        spacing = float(route.get("hold_spacing_cm", 65.0))
        tilt = float(route.get("wall_tilt_deg", 10.0))
        incut = float(route.get("hold_incut_score", 0.5))
        grade_delta = float(v_grade - climber_max_v_grade)
        crux_density = round(crux_moves / max(20.0, spacing) * 100.0, 6)
        return RouteFeatureVector(
            route_id=str(route["route_id"]),
            hold_spacing_cm=spacing,
            wall_tilt_deg=tilt,
            grade_delta=grade_delta,
            crux_density=crux_density,
            hold_incut_score=incut,
            is_valid=is_valid,
        )
