from __future__ import annotations

from collections import Counter
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from typing import Iterable

from boulder_gym_rank.wall_angle_div_mix.contracts import (
    CANONICAL_WALL_ANGLES,
    AngleQuotaAllocation,
    AngleQuotaSpec,
    DiversifiedRouteEntry,
    WallAngleDivMixCandidate,
    WallAngleMixResult,
)


def _to_decimal(raw_val: Decimal | str | float | int) -> Decimal:
    if isinstance(raw_val, Decimal):
        return raw_val
    try:
        return Decimal(str(raw_val))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid Decimal ratio value: {raw_val!r}") from exc


def allocate_angle_quotas_decimal(
    angle_ratios: dict[str, Decimal | str | float],
    target_k: int,
    available_counts: dict[str, int] | None = None,
) -> AngleQuotaAllocation:
    """Allocate integer slot quotas using Decimal arithmetic and the Largest Remainder Method.

    Ensures sum(quotas_by_angle.values()) == effective_target_k without float rounding drift.
    """
    if target_k < 0:
        raise ValueError("target_k must be non-negative.")
    if not angle_ratios:
        raise ValueError("angle_ratios must not be empty.")

    dec_weights: dict[str, Decimal] = {}
    for angle, raw in angle_ratios.items():
        val = _to_decimal(raw)
        if val < Decimal("0"):
            raise ValueError(f"Negative quota weight for {angle!r}: {val}")
        dec_weights[str(angle).strip().lower()] = val

    total_weight = sum(dec_weights.values(), Decimal("0"))
    if total_weight <= Decimal("0"):
        raise ValueError("Sum of angle_ratios must be strictly positive.")

    norm_weights = {angle: weight / total_weight for angle, weight in dec_weights.items()}

    if available_counts is not None:
        max_possible = sum(max(0, available_counts.get(ang, 0)) for ang in norm_weights)
        effective_k = min(target_k, max_possible)
    else:
        effective_k = target_k

    if effective_k == 0:
        zeros = {ang: 0 for ang in norm_weights}
        return AngleQuotaAllocation(
            target_k=0,
            quotas_by_angle=zeros,
            exact_remainders={ang: "0" for ang in norm_weights},
            total_allocated=0,
            conserved=True,
        )

    k_dec = Decimal(effective_k)
    floors: dict[str, int] = {}
    remainders: dict[str, Decimal] = {}

    for angle, weight in norm_weights.items():
        exact = weight * k_dec
        cap = available_counts.get(angle, effective_k) if available_counts is not None else effective_k
        floor_val = int(exact.to_integral_value(rounding=ROUND_DOWN))
        if floor_val > cap:
            floor_val = cap
        floors[angle] = floor_val
        remainders[angle] = exact - Decimal(floor_val)

    remaining_slots = effective_k - sum(floors.values())
    order = sorted(
        norm_weights.keys(),
        key=lambda ang: (-remainders[ang], -norm_weights[ang], ang),
    )

    guard = 0
    while remaining_slots > 0 and guard < effective_k * len(order) + 4:
        progressed = False
        for angle in order:
            if remaining_slots <= 0:
                break
            cap = available_counts.get(angle, effective_k) if available_counts is not None else effective_k
            if floors[angle] < cap:
                floors[angle] += 1
                remaining_slots -= 1
                progressed = True
        if not progressed:
            break
        guard += 1

    total_allocated = sum(floors.values())
    return AngleQuotaAllocation(
        target_k=effective_k,
        quotas_by_angle=floors,
        exact_remainders={ang: str(remainders[ang].quantize(Decimal("0.0001"))) for ang in norm_weights},
        total_allocated=total_allocated,
        conserved=(total_allocated == effective_k),
    )


class WallAngleDivMixService:
    """Diversify ranked boulder routes using conserved angle quotas and sliding-window rules."""

    def diversify(
        self,
        candidates: Iterable[WallAngleDivMixCandidate],
        spec: AngleQuotaSpec,
    ) -> WallAngleMixResult:
        """Greedily pick routes balancing relevance, angle quotas, and non-consecutive walls."""
        pool = sorted(
            list(candidates),
            key=lambda c: (-float(c.rerank_score), -float(c.send_probability), c.route_id),
        )
        if not pool or spec.target_k <= 0:
            empty_alloc = allocate_angle_quotas_decimal(spec.angle_ratios, 0, {})
            return WallAngleMixResult(
                entries=(),
                allocation=empty_alloc,
                max_consecutive_observed=0,
                window_violations_after=0,
                relaxed_count=0,
                angle_distribution={},
            )

        avail_counts: Counter[str] = Counter(c.wall_angle_type for c in pool)
        ratios = dict(spec.angle_ratios)
        for ang in avail_counts:
            if ang not in ratios:
                ratios[ang] = Decimal("0")

        allocation = allocate_angle_quotas_decimal(
            ratios,
            target_k=spec.target_k,
            available_counts=dict(avail_counts),
        )
        remaining_quota = dict(allocation.quotas_by_angle)
        selected: list[DiversifiedRouteEntry] = []
        used_ids: set[str] = set()
        target_total = min(spec.target_k, len(pool))
        win_len = max(1, int(spec.window_size))
        max_streak = max(1, int(spec.max_consecutive_same_angle))

        for pos in range(1, target_total + 1):
            recent_angles = [e.wall_angle_type for e in selected[-win_len:]]
            trailing_same = self._trailing_streak(selected)

            picked, relaxed, reason = self._pick_next_candidate(
                pool=pool,
                used_ids=used_ids,
                remaining_quota=remaining_quota,
                recent_angles=recent_angles,
                trailing_same=trailing_same,
                max_streak=max_streak,
                win_len=win_len,
            )
            if picked is None:
                break

            used_ids.add(picked.route_id)
            if remaining_quota.get(picked.wall_angle_type, 0) > 0:
                remaining_quota[picked.wall_angle_type] -= 1

            selected.append(
                DiversifiedRouteEntry(
                    route_id=picked.route_id,
                    wall_angle_type=picked.wall_angle_type,
                    final_position=pos,
                    rerank_score=float(picked.rerank_score),
                    send_probability=float(picked.send_probability),
                    v_grade=int(picked.v_grade),
                    constraint_relaxed=relaxed,
                    mix_reason=reason,
                )
            )

        dist = dict(Counter(e.wall_angle_type for e in selected))
        max_obs = self._compute_max_streak(selected)
        win_viols = self._count_window_violations(selected, win_len, max_streak)
        relaxed_cnt = sum(1 for e in selected if e.constraint_relaxed)

        return WallAngleMixResult(
            entries=tuple(selected),
            allocation=allocation,
            max_consecutive_observed=max_obs,
            window_violations_after=win_viols,
            relaxed_count=relaxed_cnt,
            angle_distribution=dist,
        )

    @staticmethod
    def _trailing_streak(selected: list[DiversifiedRouteEntry]) -> tuple[str | None, int]:
        if not selected:
            return None, 0
        last_ang = selected[-1].wall_angle_type
        streak = 0
        for item in reversed(selected):
            if item.wall_angle_type == last_ang:
                streak += 1
            else:
                break
        return last_ang, streak

    @staticmethod
    def _pick_next_candidate(
        pool: list[WallAngleDivMixCandidate],
        used_ids: set[str],
        remaining_quota: dict[str, int],
        recent_angles: list[str],
        trailing_same: tuple[str | None, int],
        max_streak: int,
        win_len: int,
    ) -> tuple[WallAngleDivMixCandidate | None, bool, str]:
        last_ang, streak_len = trailing_same
        window_counts = Counter(recent_angles)

        def streak_ok(ang: str) -> bool:
            if last_ang == ang and streak_len >= max_streak:
                return False
            if win_len >= 2 and window_counts.get(ang, 0) >= max(1, max_streak):
                return False
            return True

        # Tier 1: Respect both quota remaining > 0 and sliding-window diversity.
        for cand in pool:
            if cand.route_id in used_ids:
                continue
            if remaining_quota.get(cand.wall_angle_type, 0) > 0 and streak_ok(cand.wall_angle_type):
                return cand, False, "QUOTA_AND_WINDOW_OK"

        # Tier 2: Relax quota preference while still honoring sliding-window non-consecutive rule.
        for cand in pool:
            if cand.route_id in used_ids:
                continue
            if streak_ok(cand.wall_angle_type):
                return cand, False, "WINDOW_OK_QUOTA_SHIFTED"

        # Tier 3: Respect quota even if sliding-window must relax (e.g. homogeneous tail).
        for cand in pool:
            if cand.route_id in used_ids:
                continue
            if remaining_quota.get(cand.wall_angle_type, 0) > 0:
                return cand, True, "SLIDING_WINDOW_RELAXED"

        # Tier 4: Final fallback to highest remaining candidate so top-K stays full.
        for cand in pool:
            if cand.route_id not in used_ids:
                return cand, True, "POOL_FALLBACK_RELAXED"

        return None, False, "EXHAUSTED"

    @staticmethod
    def _compute_max_streak(selected: list[DiversifiedRouteEntry]) -> int:
        best = 0
        cur = 0
        prev = None
        for entry in selected:
            if entry.wall_angle_type == prev:
                cur += 1
            else:
                prev = entry.wall_angle_type
                cur = 1
            if cur > best:
                best = cur
        return best

    @staticmethod
    def _count_window_violations(
        selected: list[DiversifiedRouteEntry],
        win_len: int,
        max_streak: int,
    ) -> int:
        violations = 0
        for idx in range(len(selected)):
            window = selected[max(0, idx - win_len) : idx + 1]
            counts = Counter(e.wall_angle_type for e in window)
            if counts.get(selected[idx].wall_angle_type, 0) > max_streak:
                violations += 1
        return violations
