from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable

from boulder_gym_rank.climb_ndcg_eval.contracts import (
    ALL_ZERO_GAINS,
    EMPTY_CANDIDATES,
    EMPTY_RELEVANT,
    EVAL_OK,
    TOTAL_WALL_ANGLE_CATEGORIES,
    EvalSessionCase,
    OfflineEvalSummary,
    SessionEvalMetric,
)


class ClimbNdcgEvalService:
    """Evaluate offline NDCG@K, MRR, and wall-angle diversity with safe degenerate guards."""

    def __init__(self, total_angle_categories: int = TOTAL_WALL_ANGLE_CATEGORIES) -> None:
        if total_angle_categories < 1:
            raise ValueError("total_angle_categories must be >= 1.")
        self.total_angle_categories = int(total_angle_categories)

    def evaluate_session(self, case: EvalSessionCase | dict[str, Any]) -> SessionEvalMetric:
        """Compute NDCG@K, MRR, and diversity metrics for one session without ZeroDivisionError."""
        session = self._coerce_case(case)
        k = max(1, int(session.k))
        ranked_ids = list(session.ranked_route_ids[:k])
        ranked_angles = list(session.ranked_angle_types[:k])

        coverage, entropy, max_streak = self._compute_diversity_metrics(ranked_angles)

        if not ranked_ids:
            return SessionEvalMetric(
                session_id=session.session_id,
                status_code=EMPTY_CANDIDATES,
                ndcg_at_k=0.0,
                mrr=0.0,
                angle_coverage_ratio=0.0,
                angle_entropy=0.0,
                max_consecutive_angle=0,
                zero_div_guarded=True,
            )

        clean_rel = {
            str(rid): max(0.0, float(gain))
            for rid, gain in session.relevant_sends.items()
            if math.isfinite(float(gain))
        }
        if not clean_rel:
            return SessionEvalMetric(
                session_id=session.session_id,
                status_code=EMPTY_RELEVANT,
                ndcg_at_k=0.0,
                mrr=0.0,
                angle_coverage_ratio=coverage,
                angle_entropy=entropy,
                max_consecutive_angle=max_streak,
                zero_div_guarded=True,
            )

        ideal_gains = sorted((g for g in clean_rel.values() if g > 0.0), reverse=True)[:k]
        idcg = self._dcg(ideal_gains)
        if idcg <= 0.0:
            return SessionEvalMetric(
                session_id=session.session_id,
                status_code=ALL_ZERO_GAINS,
                ndcg_at_k=0.0,
                mrr=0.0,
                angle_coverage_ratio=coverage,
                angle_entropy=entropy,
                max_consecutive_angle=max_streak,
                zero_div_guarded=True,
            )

        # Deduplicate ranked_ids while preserving position so duplicate IDs cannot inflate DCG.
        seen_ids: set[str] = set()
        gains_at_rank: list[float] = []
        first_hit_rank: int | None = None
        for idx, rid in enumerate(ranked_ids, start=1):
            if rid in seen_ids:
                gains_at_rank.append(0.0)
                continue
            seen_ids.add(rid)
            gain = clean_rel.get(rid, 0.0)
            gains_at_rank.append(gain)
            if gain > 0.0 and first_hit_rank is None:
                first_hit_rank = idx

        dcg = self._dcg(gains_at_rank)
        ndcg = min(1.0, max(0.0, dcg / idcg))
        mrr = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

        return SessionEvalMetric(
            session_id=session.session_id,
            status_code=EVAL_OK,
            ndcg_at_k=round(ndcg, 8),
            mrr=round(mrr, 8),
            angle_coverage_ratio=coverage,
            angle_entropy=entropy,
            max_consecutive_angle=max_streak,
            zero_div_guarded=False,
        )

    def evaluate_batch(
        self,
        sessions: Iterable[EvalSessionCase | dict[str, Any]],
    ) -> OfflineEvalSummary:
        """Evaluate multiple sessions and report separate counts for empty/zero-gain cases."""
        metrics = [self.evaluate_session(item) for item in sessions]
        total = len(metrics)
        if total == 0:
            return OfflineEvalSummary(
                total_sessions=0,
                evaluable_sessions=0,
                empty_relevant_count=0,
                empty_candidates_count=0,
                all_zero_gain_count=0,
                mean_ndcg_at_k=0.0,
                mean_mrr=0.0,
                mean_angle_coverage=0.0,
                mean_angle_entropy=0.0,
                per_session=(),
            )

        empty_rel = sum(1 for m in metrics if m.status_code == EMPTY_RELEVANT)
        empty_cand = sum(1 for m in metrics if m.status_code == EMPTY_CANDIDATES)
        all_zero = sum(1 for m in metrics if m.status_code == ALL_ZERO_GAINS)
        evaluable = [m for m in metrics if m.status_code == EVAL_OK]
        non_empty_lists = [m for m in metrics if m.status_code != EMPTY_CANDIDATES]

        if evaluable:
            mean_ndcg = sum(m.ndcg_at_k for m in evaluable) / len(evaluable)
            mean_mrr = sum(m.mrr for m in evaluable) / len(evaluable)
        else:
            mean_ndcg = 0.0
            mean_mrr = 0.0

        if non_empty_lists:
            mean_cov = sum(m.angle_coverage_ratio for m in non_empty_lists) / len(non_empty_lists)
            mean_ent = sum(m.angle_entropy for m in non_empty_lists) / len(non_empty_lists)
        else:
            mean_cov = 0.0
            mean_ent = 0.0

        return OfflineEvalSummary(
            total_sessions=total,
            evaluable_sessions=len(evaluable),
            empty_relevant_count=empty_rel,
            empty_candidates_count=empty_cand,
            all_zero_gain_count=all_zero,
            mean_ndcg_at_k=round(mean_ndcg, 8),
            mean_mrr=round(mean_mrr, 8),
            mean_angle_coverage=round(mean_cov, 8),
            mean_angle_entropy=round(mean_ent, 8),
            per_session=tuple(metrics),
        )

    @staticmethod
    def _dcg(gains: list[float]) -> float:
        total = 0.0
        for rank, gain in enumerate(gains, start=1):
            if gain > 0.0:
                total += ((2.0 ** gain) - 1.0) / math.log2(rank + 1.0)
        return total

    def _compute_diversity_metrics(self, angles: list[str]) -> tuple[float, float, int]:
        if not angles:
            return 0.0, 0.0, 0
        counts = Counter(str(a).strip().lower() for a in angles if str(a).strip())
        if not counts:
            return 0.0, 0.0, 0
        coverage = min(1.0, len(counts) / self.total_angle_categories)
        total = sum(counts.values())
        entropy = 0.0
        for cnt in counts.values():
            p = cnt / total
            if p > 0.0:
                entropy -= p * math.log2(p)

        best_streak = 0
        cur = 0
        prev = None
        for ang in angles:
            norm = str(ang).strip().lower()
            if norm == prev:
                cur += 1
            else:
                prev = norm
                cur = 1
            if cur > best_streak:
                best_streak = cur

        return round(coverage, 8), round(entropy, 8), best_streak

    @staticmethod
    def _coerce_case(case: EvalSessionCase | dict[str, Any]) -> EvalSessionCase:
        if isinstance(case, EvalSessionCase):
            return case
        if not isinstance(case, dict):
            raise TypeError(f"Expected EvalSessionCase or dict, got {type(case).__name__}")
        return EvalSessionCase(
            session_id=str(case.get("session_id", "EVAL-UNKNOWN")),
            ranked_route_ids=tuple(str(r) for r in (case.get("ranked_route_ids") or ())),
            ranked_angle_types=tuple(str(a) for a in (case.get("ranked_angle_types") or ())),
            relevant_sends={str(k): float(v) for k, v in (case.get("relevant_sends") or {}).items()},
            k=int(case.get("k", 8)),
        )
