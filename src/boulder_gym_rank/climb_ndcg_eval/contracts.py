from __future__ import annotations

from dataclasses import dataclass

EVAL_OK: str = "EVAL_OK"
EMPTY_CANDIDATES: str = "EMPTY_CANDIDATES"
EMPTY_RELEVANT: str = "EMPTY_RELEVANT"
ALL_ZERO_GAINS: str = "ALL_ZERO_GAINS"
TOTAL_WALL_ANGLE_CATEGORIES: int = 4


@dataclass(frozen=True)
class EvalSessionCase:
    """Single offline evaluation session comparing ranked boulder routes to ground-truth sends."""

    session_id: str
    ranked_route_ids: tuple[str, ...]
    ranked_angle_types: tuple[str, ...]
    relevant_sends: dict[str, float]
    k: int = 8


@dataclass(frozen=True)
class SessionEvalMetric:
    """Per-session accuracy and wall-angle diversity metrics with explicit status codes."""

    session_id: str
    status_code: str
    ndcg_at_k: float
    mrr: float
    angle_coverage_ratio: float
    angle_entropy: float
    max_consecutive_angle: int
    zero_div_guarded: bool


@dataclass(frozen=True)
class OfflineEvalSummary:
    """Aggregated offline benchmark summary separating evaluable and degenerate sessions."""

    total_sessions: int
    evaluable_sessions: int
    empty_relevant_count: int
    empty_candidates_count: int
    all_zero_gain_count: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_angle_coverage: float
    mean_angle_entropy: float
    per_session: tuple[SessionEvalMetric, ...]
