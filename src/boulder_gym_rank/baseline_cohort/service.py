"""Decide which members share a fitted feature baseline.

Decision rule (deterministic and auditable):

1. The standing feature reference is the **mid-grade anchor** fitted only on V3..V5
   catalog routes (see :meth:`BaselineCohortService.build_anchor_stats`).
2. A member with ``sample_count >= personal_min_samples`` (default 20 recorded sends)
   is eligible for a personal baseline.  Its moments are shrunk toward the mid anchor
   with an empirical-Bayes strength so sparse-history noise cannot swing estimates.
3. Every member below the threshold joins a shared cohort.  Under the default
   ``mid_anchor`` strategy all such members share the identical mid-anchor frozen
   snapshot (same ``baseline_id`` / ``stats_hash``), which makes z-scores stable and
   lets ranking caches be reused across members.  Under ``grade_band`` strategy,
   sparse members are grouped by V-grade band and share a band-fitted snapshot, with
   automatic fallback to the mid anchor when a band has too few routes.

Every decision is persisted to ``member_baseline_assignments`` so the cohort
membership (which members share a baseline) is queryable after the fact.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from boulder_gym_rank.hold_welford_norm.contracts import FEATURE_NAMES, WelfordFeatureStats
from boulder_gym_rank.hold_welford_norm.service import (
    HoldWelfordNormService,
    freeze_moment_snapshot,
)
from boulder_gym_rank.baseline_cohort.contracts import (
    DEFAULT_PRIOR_STRENGTH,
    GRADE_BANDS,
    KIND_PERSONAL_SHRUNK,
    KIND_SHARED_GRADE_COHORT,
    KIND_SHARED_MID_ANCHOR,
    MIN_BAND_ROUTES,
    MID_GRADE_ANCHOR_GRADE,
    MID_GRADE_MAX,
    MID_GRADE_MIN,
    PERSONAL_MIN_SAMPLES,
    REASON_COHORT_FALLBACK_MID,
    REASON_PERSONAL_NO_HISTORY,
    REASON_PERSONAL_SUFFICIENT,
    REASON_SHARED_GRADE_COHORT,
    REASON_SHARED_MID_ANCHOR,
    STRATEGY_GRADE_BAND,
    STRATEGY_MID_ANCHOR,
    BaselineAssignment,
    GradeBand,
    grade_band_for,
)

_SAMPLE_COUNT_KEYS: tuple[str, ...] = (
    "send_sample_count",
    "sample_count",
    "total_sends",
    "send_history_count",
    "climb_sample_count",
    "historical_send_count",
)


class BaselineCohortService:
    """Resolve, fit, shrink, and registry member baseline-sharing decisions."""

    def __init__(
        self,
        welford_norm: HoldWelfordNormService,
        vault: Any | None = None,
        *,
        mid_grade_min: int = MID_GRADE_MIN,
        mid_grade_max: int = MID_GRADE_MAX,
        personal_min_samples: int = PERSONAL_MIN_SAMPLES,
        min_band_routes: int = MIN_BAND_ROUTES,
        prior_strength: float = DEFAULT_PRIOR_STRENGTH,
        strategy: str = STRATEGY_MID_ANCHOR,
    ) -> None:
        if mid_grade_min > mid_grade_max:
            raise ValueError("mid_grade_min must be <= mid_grade_max.")
        if personal_min_samples < 1:
            raise ValueError("personal_min_samples must be >= 1.")
        if prior_strength <= 0.0:
            raise ValueError("prior_strength must be strictly positive.")
        if strategy not in (STRATEGY_MID_ANCHOR, STRATEGY_GRADE_BAND):
            raise ValueError(f"Unknown cohort strategy: {strategy!r}")
        self._welford = welford_norm
        self._vault = vault
        self.mid_grade_min = int(mid_grade_min)
        self.mid_grade_max = int(mid_grade_max)
        self.personal_min_samples = int(personal_min_samples)
        self.min_band_routes = int(min_band_routes)
        self.prior_strength = float(prior_strength)
        self.strategy = strategy

    # ------------------------------------------------------------------
    # Input extraction
    # ------------------------------------------------------------------

    @staticmethod
    def sample_count_from_payload(payload: dict[str, Any], ctx: Any | None = None) -> int:
        """Extract the member's recorded send-sample count.

        Explicit counters win; otherwise a ``send_history`` list length is used; finally
        the deduplicated sanitized ``recent_send_ids`` (or raw ``recent_sends``).
        """
        if isinstance(payload, dict):
            for key in _SAMPLE_COUNT_KEYS:
                raw = payload.get(key)
                if raw is None or isinstance(raw, bool):
                    continue
                try:
                    value = int(raw)
                except (TypeError, ValueError):
                    continue
                if value >= 0:
                    return value
            history = payload.get("send_history") or payload.get("send_routes")
            if isinstance(history, (list, tuple)):
                return len(history)
            recent = payload.get("recent_sends")
            if isinstance(recent, (list, tuple)):
                cleaned = {
                    str(item).strip()
                    for item in recent
                    if item is not None and str(item).strip().lower() not in (
                        "",
                        "-",
                        "--",
                        "n/a",
                        "na",
                        "null",
                        "none",
                        "unknown",
                    )
                }
                return len(cleaned)
        if ctx is not None:
            return len(getattr(ctx, "recent_send_ids", frozenset()))
        return 0

    @staticmethod
    def personal_route_ids_from_payload(payload: dict[str, Any]) -> list[str]:
        """Collect route ids from optional personal send history (ids or route dicts)."""
        if not isinstance(payload, dict):
            return []
        history = payload.get("send_history") or payload.get("send_routes") or ()
        ids: list[str] = []
        seen: set[str] = set()
        for item in history:
            if isinstance(item, dict):
                rid = item.get("route_id")
            else:
                rid = item
            if rid is None:
                continue
            token = str(rid).strip()
            if token and token not in seen:
                seen.add(token)
                ids.append(token)
        return ids

    # ------------------------------------------------------------------
    # Decision
    # ------------------------------------------------------------------

    def resolve_assignment(
        self,
        *,
        member_id: str,
        max_v_grade: int,
        sample_count: int,
        persist: bool = True,
    ) -> BaselineAssignment:
        """Return the deterministic sharing decision without fitting statistics."""
        member = str(member_id)
        grade = int(max_v_grade)
        samples = max(0, int(sample_count))
        band: GradeBand = grade_band_for(grade)

        if samples >= self.personal_min_samples:
            assignment = BaselineAssignment(
                member_id=member,
                max_v_grade=grade,
                sample_count=samples,
                personal_min_samples=self.personal_min_samples,
                grade_band=band.band_key,
                grade_band_label=band.label_zh,
                baseline_kind=KIND_PERSONAL_SHRUNK,
                baseline_id=f"personal:{member}",
                cohort_key=f"personal:{member}",
                reason_code=REASON_PERSONAL_SUFFICIENT,
                detail=(
                    f"样本数 {samples} >= 个人基准阈值 {self.personal_min_samples}，"
                    "启用向中级锚点收缩的个人基准。"
                ),
            )
        elif self.strategy == STRATEGY_GRADE_BAND and not band.is_mid_anchor_band:
            assignment = BaselineAssignment(
                member_id=member,
                max_v_grade=grade,
                sample_count=samples,
                personal_min_samples=self.personal_min_samples,
                grade_band=band.band_key,
                grade_band_label=band.label_zh,
                baseline_kind=KIND_SHARED_GRADE_COHORT,
                baseline_id=f"band-cohort:{band.band_key}",
                cohort_key=f"cohort:{band.band_key}",
                reason_code=REASON_SHARED_GRADE_COHORT,
                detail=(
                    f"样本数 {samples} < {self.personal_min_samples}，"
                    f"与同属 {band.label_zh} 区间的会员共用年级队列基准。"
                ),
            )
        else:
            assignment = BaselineAssignment(
                member_id=member,
                max_v_grade=grade,
                sample_count=samples,
                personal_min_samples=self.personal_min_samples,
                grade_band=band.band_key,
                grade_band_label=band.label_zh,
                baseline_kind=KIND_SHARED_MID_ANCHOR,
                baseline_id=(
                    f"mid-anchor:V{self.mid_grade_min}-V{self.mid_grade_max}"
                ),
                cohort_key="cohort:mid-grade-anchor",
                reason_code=REASON_SHARED_MID_ANCHOR,
                detail=(
                    f"样本数 {samples} < {self.personal_min_samples}，"
                    f"共用始终按中级 V{self.mid_grade_min}-V{self.mid_grade_max} "
                    "线路拟合的特征锚点基准。"
                ),
            )

        if persist and self._vault is not None:
            self._vault.upsert_baseline_assignment(assignment.to_dict())
        return assignment

    # ------------------------------------------------------------------
    # Statistics fitting / shrinkage
    # ------------------------------------------------------------------

    def build_anchor_stats(self, catalog_routes: Sequence[dict[str, Any]]) -> WelfordFeatureStats:
        """Fit the standing mid-grade feature baseline (R1: always mid-grade)."""
        mid_routes = [
            r
            for r in catalog_routes
            if self.mid_grade_min <= int(r.get("v_grade", 3)) <= self.mid_grade_max
        ]
        population = mid_routes if mid_routes else list(catalog_routes)
        vectors = [
            self._welford.build_feature_vector(
                route=route,
                climber_max_v_grade=MID_GRADE_ANCHOR_GRADE,
                is_valid=bool(route.get("is_valid", True)),
            )
            for route in population
        ]
        return self._welford.fit_freeze(vectors)

    def build_band_stats(
        self,
        catalog_routes: Sequence[dict[str, Any]],
        band: GradeBand,
        climber_grade: int | None = None,
    ) -> WelfordFeatureStats:
        """Fit a frozen Welford snapshot over one grade band's routes."""
        band_routes = [
            r for r in catalog_routes if band.contains(int(r.get("v_grade", 3)))
        ]
        anchor_grade = climber_grade or (band.grade_min + band.grade_max) // 2
        vectors = [
            self._welford.build_feature_vector(
                route=route,
                climber_max_v_grade=anchor_grade,
                is_valid=bool(route.get("is_valid", True)),
            )
            for route in band_routes
        ]
        return self._welford.fit_freeze(vectors)

    def shrink_toward_anchor(
        self,
        personal_stats: WelfordFeatureStats,
        anchor_stats: WelfordFeatureStats,
        sample_count: int,
    ) -> WelfordFeatureStats:
        """Shrink personal moments toward the stable mid anchor.

        The personal weight is ``n / (n + prior_strength)``; the snapshot count is set
        to the declared sample count so the zero-variance guard behaves as expected.
        """
        n = max(1, int(sample_count))
        personal_weight = n / (n + self.prior_strength)
        anchor_weight = 1.0 - personal_weight
        means = tuple(
            personal_weight * p + anchor_weight * a
            for p, a in zip(personal_stats.means, anchor_stats.means)
        )
        variances = tuple(
            max(0.0, personal_weight * pv + anchor_weight * av)
            for pv, av in zip(personal_stats.variances, anchor_stats.variances)
        )
        return freeze_moment_snapshot(
            FEATURE_NAMES,
            count=max(2, n),
            means=means,
            variances=variances,
            eps=anchor_stats.eps,
        )

    def materialize_stats(
        self,
        assignment: BaselineAssignment,
        catalog_routes: Sequence[dict[str, Any]],
        anchor_stats: WelfordFeatureStats,
        personal_route_ids: Iterable[str] = (),
        *,
        persist: bool = True,
    ) -> tuple[BaselineAssignment, WelfordFeatureStats]:
        """Resolve the concrete frozen stats for a decision and finalize its identity."""
        reason_code = assignment.reason_code
        stats = anchor_stats

        if assignment.baseline_kind == KIND_SHARED_GRADE_COHORT:
            band = grade_band_for(assignment.max_v_grade)
            band_routes = [
                r for r in catalog_routes if band.contains(int(r.get("v_grade", 3)))
            ]
            if len(band_routes) >= self.min_band_routes:
                stats = self.build_band_stats(catalog_routes, band)
            else:
                reason_code = REASON_COHORT_FALLBACK_MID
                stats = anchor_stats

        elif assignment.baseline_kind == KIND_PERSONAL_SHRUNK:
            route_by_id = {str(r.get("route_id")): r for r in catalog_routes}
            observed: list[dict[str, Any]] = []
            seen: set[str] = set()
            for rid in personal_route_ids:
                token = str(rid).strip()
                if token and token in route_by_id and token not in seen:
                    seen.add(token)
                    observed.append(route_by_id[token])
            if observed:
                personal_vectors = [
                    self._welford.build_feature_vector(
                        route=route,
                        climber_max_v_grade=assignment.max_v_grade,
                        is_valid=bool(route.get("is_valid", True)),
                    )
                    for route in observed
                ]
                personal_stats = self._welford.fit_freeze(personal_vectors)
                stats = self.shrink_toward_anchor(
                    personal_stats, anchor_stats, assignment.sample_count
                )
            else:
                reason_code = REASON_PERSONAL_NO_HISTORY
                stats = anchor_stats

        final_baseline_id = f"{assignment.baseline_id}:{stats.stats_hash}"
        finalized = BaselineAssignment(
            member_id=assignment.member_id,
            max_v_grade=assignment.max_v_grade,
            sample_count=assignment.sample_count,
            personal_min_samples=assignment.personal_min_samples,
            grade_band=assignment.grade_band,
            grade_band_label=assignment.grade_band_label,
            baseline_kind=assignment.baseline_kind,
            baseline_id=final_baseline_id,
            cohort_key=assignment.cohort_key,
            reason_code=reason_code,
            detail=assignment.detail,
            stats_hash=stats.stats_hash,
            shared_member_count=self._count_cohort_members(assignment.cohort_key, assignment.member_id),
        )
        if persist and self._vault is not None:
            self._vault.upsert_baseline_assignment(finalized.to_dict())
        return finalized, stats

    def assign_baseline(
        self,
        *,
        member_id: str,
        max_v_grade: int,
        sample_count: int,
        catalog_routes: Sequence[dict[str, Any]],
        anchor_stats: WelfordFeatureStats | None = None,
        personal_route_ids: Iterable[str] = (),
    ) -> tuple[BaselineAssignment, WelfordFeatureStats]:
        """Full decision + stats resolution used by the recommendation engine."""
        assignment = self.resolve_assignment(
            member_id=member_id,
            max_v_grade=max_v_grade,
            sample_count=sample_count,
            persist=True,
        )
        anchor = anchor_stats or self.build_anchor_stats(catalog_routes)
        return self.materialize_stats(
            assignment,
            catalog_routes,
            anchor,
            personal_route_ids=personal_route_ids,
            persist=True,
        )

    # ------------------------------------------------------------------
    # Registry / observability
    # ------------------------------------------------------------------

    def _count_cohort_members(self, cohort_key: str, member_id: str) -> int:
        if self._vault is None:
            return 1
        rows = self._vault.list_baseline_assignments()
        return sum(1 for row in rows if str(row.get("cohort_key")) == cohort_key)

    def cohort_views(self) -> list[dict[str, Any]]:
        """Group persisted assignments into shared-cohort views for the recommendation desk."""
        if self._vault is None:
            return []
        rows = self._vault.list_baseline_assignments()
        groups: dict[str, dict[str, Any]] = {}
        for row in rows:
            key = str(row["cohort_key"])
            group = groups.setdefault(
                key,
                {
                    "cohort_key": key,
                    "baseline_kind": str(row["baseline_kind"]),
                    "baseline_id": str(row["baseline_id"]),
                    "stats_hash": str(row.get("stats_hash", "")),
                    "grade_band": str(row["grade_band"]),
                    "reason_codes": [],
                    "member_ids": [],
                    "member_count": 0,
                },
            )
            group["member_ids"].append(str(row["member_id"]))
            group["member_count"] += 1
            reason = str(row["reason_code"])
            if reason not in group["reason_codes"]:
                group["reason_codes"].append(reason)
            # Latest assignment wins for the concrete baseline identity.
            group["baseline_id"] = str(row["baseline_id"])
            group["stats_hash"] = str(row.get("stats_hash", ""))
        return sorted(groups.values(), key=lambda g: g["cohort_key"])

    def decision_policy(self) -> dict[str, Any]:
        """Return the active sharing policy for diagnostics/API consumers."""
        return {
            "strategy": self.strategy,
            "mid_grade_band": f"V{self.mid_grade_min}-V{self.mid_grade_max}",
            "mid_anchor_grade": MID_GRADE_ANCHOR_GRADE,
            "personal_min_samples": self.personal_min_samples,
            "min_band_routes": self.min_band_routes,
            "prior_strength": self.prior_strength,
            "grade_bands": [
                {
                    "band_key": band.band_key,
                    "label": band.label_zh,
                    "grade_min": band.grade_min,
                    "grade_max": band.grade_max,
                    "is_mid_anchor_band": band.is_mid_anchor_band,
                }
                for band in GRADE_BANDS
            ],
        }
