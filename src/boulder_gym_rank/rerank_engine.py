from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from boulder_gym_rank.boulder_rank_log import (
    AtomicExportReceipt,
    BoulderRankLogService,
    StripInterceptRecord,
)
from boulder_gym_rank.climb_ndcg_eval import ClimbNdcgEvalService, OfflineEvalSummary
from boulder_gym_rank.climber_ctx_prep import ClimberContextPrepService, SanitizedClimberContext
from boulder_gym_rank.hold_welford_norm import HoldWelfordNormService, WelfordFeatureStats
from boulder_gym_rank.reset_age_rerank import (
    ResetAgeRerankConfig,
    ResetAgeRerankService,
    RouteScheduleMeta,
)
from boulder_gym_rank.route_policy_vault import (
    BoulderPolicySpec,
    PolicyMutationResult,
    PolicyRevisionRecord,
    RoutePolicyVaultService,
)
from boulder_gym_rank.send_prob_ranker import (
    RankCandidateInput,
    RankerCalibrationConfig,
    SendProbabilityRankerService,
)
from boulder_gym_rank.sqlite_vault import SqliteWalVault
from boulder_gym_rank.wall_angle_div_mix import (
    AngleQuotaSpec,
    WallAngleDivMixCandidate,
    WallAngleDivMixService,
)


def _default_policy_path() -> Path:
    env_path = os.environ.get("BOULDER_POLICY_PATH")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[2] / "configs" / "boulder_policy.json"


def _default_seed_path() -> Path:
    env_path = os.environ.get("BOULDER_SEED_PATH")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[2] / "configs" / "gym_routes_seed.json"


class BoulderRerankEngine:
    """Coordinate climber preprocessing, Welford normalization, ranking, mixing, and audit logging."""

    def __init__(
        self,
        db_path: str | Path = "/tmp/boulder_gym_rank.sqlite",
        policy_path: str | Path | None = None,
        seed_routes_path: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.vault = SqliteWalVault(self.db_path)
        self.climber_prep = ClimberContextPrepService()
        self.welford_norm = HoldWelfordNormService()
        self.send_ranker = SendProbabilityRankerService()
        self.angle_mixer = WallAngleDivMixService()
        self.reset_reranker = ResetAgeRerankService()
        self.rank_logger = BoulderRankLogService(self.vault)
        self.policy_vault = RoutePolicyVaultService(
            vault=self.vault,
            send_ranker=self.send_ranker,
            reset_reranker=self.reset_reranker,
            rank_logger=self.rank_logger,
        )
        self.eval_service = ClimbNdcgEvalService()
        self._frozen_catalog_stats: WelfordFeatureStats | None = None

        self._bootstrap_storage(
            policy_path=Path(policy_path) if policy_path else _default_policy_path(),
            seed_routes_path=Path(seed_routes_path) if seed_routes_path else _default_seed_path(),
        )

    def _bootstrap_storage(self, policy_path: Path, seed_routes_path: Path) -> None:
        if policy_path.is_file():
            raw_policy = json.loads(policy_path.read_text(encoding="utf-8"))
            initial_spec = RoutePolicyVaultService.spec_from_dict(raw_policy)
        else:
            initial_spec = BoulderPolicySpec(
                angle_ratios={"slab": "0.25", "vertical": "0.35", "overhang": "0.25", "roof": "0.15"}
            )
        self.policy_vault.ensure_initialized(initial_spec)

        if not self.vault.load_routes() and seed_routes_path.is_file():
            seed_doc = json.loads(seed_routes_path.read_text(encoding="utf-8"))
            routes = list(seed_doc.get("routes") or [])
            if routes:
                self.vault.upsert_routes(routes)

    def load_catalog_routes(self) -> list[dict[str, Any]]:
        """Load all persisted gym routes from SQLite WAL."""
        return self.vault.load_routes()

    def upsert_catalog_routes(self, routes: list[dict[str, Any]]) -> int:
        """Upsert gym route records and refresh frozen Welford statistics."""
        count = self.vault.upsert_routes(routes)
        self._frozen_catalog_stats = None
        return count

    def get_active_policy(self) -> PolicyRevisionRecord:
        """Return currently active policy revision from SQLite WAL."""
        return self.policy_vault.get_active_policy()

    def publish_policy(
        self,
        policy_payload: dict[str, Any],
        expected_version: int,
    ) -> PolicyMutationResult:
        """Publish a new policy revision under optimistic locking and invalidate caches."""
        spec = RoutePolicyVaultService.spec_from_dict(policy_payload)
        return self.policy_vault.publish_policy(spec, expected_version=expected_version)

    def rollback_policy(self, target_version: int, expected_version: int) -> PolicyMutationResult:
        """Roll back to an earlier policy revision and broadcast config_hash invalidation."""
        return self.policy_vault.rollback_policy(
            target_version=target_version,
            expected_version=expected_version,
        )

    def recommend_single(
        self,
        climber_payload: dict[str, Any],
        routes_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run the full 8-stage pipeline for one climber request and persist an audit record."""
        prep_res = self.climber_prep.prepare_batch([climber_payload])
        if not prep_res.contexts:
            return {
                "accepted": False,
                "quarantined_member_ids": list(prep_res.quarantined_member_ids),
                "isolated_anomalies": [asdict(a) for a in prep_res.isolated_anomalies],
                "recommendations": [],
            }

        ctx = prep_res.contexts[0]
        return self._run_for_context(
            ctx=ctx,
            isolated_count=len(prep_res.isolated_anomalies),
            anomalies=[asdict(a) for a in prep_res.isolated_anomalies],
            routes_override=routes_override,
        )

    def recommend_batch(
        self,
        climber_payloads: list[dict[str, Any]],
        routes_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run climber preprocessing, isolation, and route ranking across a batch of requests."""
        prep_res = self.climber_prep.prepare_batch(climber_payloads)
        results: list[dict[str, Any]] = []
        for ctx in prep_res.contexts:
            results.append(
                self._run_for_context(
                    ctx=ctx,
                    isolated_count=len(prep_res.isolated_anomalies),
                    anomalies=[],
                    routes_override=routes_override,
                )
            )
        return {
            "processed_count": prep_res.processed_count,
            "accepted_count": prep_res.accepted_count,
            "quarantined_count": prep_res.quarantined_count,
            "quarantined_member_ids": list(prep_res.quarantined_member_ids),
            "isolated_anomalies": [asdict(a) for a in prep_res.isolated_anomalies],
            "results": results,
        }

    def _run_for_context(
        self,
        ctx: SanitizedClimberContext,
        isolated_count: int,
        anomalies: list[dict[str, Any]],
        routes_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        active_rev = self.policy_vault.get_active_policy()
        policy = active_rev.spec
        cfg_hash = active_rev.config_hash

        raw_routes = list(routes_override) if routes_override is not None else self.vault.load_routes()
        filtered_excluded = [
            r for r in raw_routes if str(r.get("route_id", "")) not in ctx.excluded_route_ids
        ]
        route_by_id = {str(r["route_id"]): r for r in filtered_excluded}

        # Stage 1: Reset window [set_at, strip_at) validity filter & freshness decay weights
        schedule_metas = [
            RouteScheduleMeta(
                route_id=str(r["route_id"]),
                base_score=float(r.get("base_quality_score", 1.0)),
                set_at_utc=str(r["set_at"]),
                strip_at_utc=str(r["strip_at"]),
                status=str(r.get("status", "active")),
            )
            for r in filtered_excluded
        ]
        reset_cfg = ResetAgeRerankConfig(
            half_life_days=policy.half_life_days,
            freshness_weight=policy.freshness_weight,
            config_hash=cfg_hash,
        )
        reset_res = self.reset_reranker.rerank(
            schedule_metas,
            query_time_utc=ctx.query_time_utc,
            cfg=reset_cfg,
        )
        reset_by_id = {item.route_id: item for item in reset_res.active_items}
        active_routes = [route_by_id[item.route_id] for item in reset_res.active_items]

        # Stage 2: Welford robust standardization using frozen statistics
        feature_vectors = [
            self.welford_norm.build_feature_vector(
                route=r,
                climber_max_v_grade=ctx.max_v_grade,
                is_valid=bool(r.get("is_valid", True)),
            )
            for r in active_routes
        ]
        frozen_stats = self._get_or_fit_stats(feature_vectors)
        welford_report = self.welford_norm.transform_batch(feature_vectors, stats=frozen_stats)
        norm_by_id = {item.route_id: item for item in welford_report.normalized_items}

        # Stage 3: Shifted Softmax / LogSumExp batch-invariant send probability scoring
        rank_inputs: list[RankCandidateInput] = []
        for route in active_routes:
            rid = str(route["route_id"])
            norm_item = norm_by_id[rid]
            z_sp, z_tl, z_gd, z_cd, z_inc = norm_item.z_vector
            spacing = float(route.get("hold_spacing_cm", 65.0))
            reach_compat = min(1.3, max(0.7, (ctx.reach_ratio * 68.0) / max(30.0, spacing)))
            v_grade = int(route.get("v_grade", 3))
            grade_gap = float(v_grade - ctx.max_v_grade)
            angle = str(route.get("wall_angle_type", "vertical")).strip().lower()
            rank_inputs.append(
                RankCandidateInput(
                    route_id=rid,
                    wall_angle_type=angle,
                    raw_logit=float(route.get("base_quality_score", 1.0)),
                    z_spacing=z_sp,
                    z_tilt=z_tl,
                    z_grade_delta=z_gd,
                    z_crux_density=z_cd,
                    z_incut=z_inc,
                    reach_compatibility=reach_compat * ctx.stamina_factor,
                    grade_gap=grade_gap,
                    is_preferred_angle=(angle in ctx.preferred_angles),
                    is_recent_send=(rid in ctx.recent_send_ids),
                    is_valid=norm_item.is_valid,
                )
            )

        rank_cfg = RankerCalibrationConfig(
            temperature=policy.temperature,
            reach_weight=policy.reach_weight,
            grade_penalty_weight=policy.grade_penalty_weight,
            incut_weight=policy.incut_weight,
            logit_bias=policy.logit_bias,
            config_hash=cfg_hash,
        )
        rank_res = self.send_ranker.rank_candidates(rank_inputs, cfg=rank_cfg)

        # Combine calibrated send probability with reset freshness multiplier
        mix_candidates: list[WallAngleDivMixCandidate] = []
        for scored in rank_res.scored_candidates:
            if not scored.is_valid:
                continue
            reset_item = reset_by_id[scored.route_id]
            combined_score = scored.send_probability * (1.0 + reset_item.freshness_bonus)
            mix_candidates.append(
                WallAngleDivMixCandidate(
                    route_id=scored.route_id,
                    wall_angle_type=scored.wall_angle_type,
                    rerank_score=combined_score,
                    send_probability=scored.send_probability,
                    v_grade=int(route_by_id[scored.route_id].get("v_grade", 3)),
                )
            )

        # Stage 4: Decimal largest-remainder quota conservation + sliding-window angle mixing
        quota_spec = AngleQuotaSpec(
            angle_ratios=policy.angle_ratios,
            target_k=ctx.top_k,
            window_size=policy.window_size,
            max_consecutive_same_angle=policy.max_consecutive_same_angle,
        )
        mix_res = self.angle_mixer.diversify(mix_candidates, quota_spec)

        # Stage 5: Audit log & strip interception recording
        intercepts = [
            StripInterceptRecord(
                route_id=rec.route_id,
                reason_code=rec.reason_code,
                set_at_utc=rec.set_at_utc,
                strip_at_utc=rec.strip_at_utc,
                query_time_utc=rec.query_time_utc,
            )
            for rec in reset_res.filtered_records
        ]
        final_ids = [entry.route_id for entry in mix_res.entries]
        audit_entry = self.rank_logger.record_ranking_run(
            member_id=ctx.member_id,
            policy_version=active_rev.version,
            config_hash=cfg_hash,
            candidate_count=len(raw_routes),
            active_count=len(active_routes),
            final_route_ids=final_ids,
            angle_counts=mix_res.angle_distribution,
            intercepts=intercepts,
            isolated_climber_count=isolated_count,
        )

        return {
            "accepted": True,
            "audit_id": audit_entry.audit_id,
            "member_id": ctx.member_id,
            "policy_version": active_rev.version,
            "config_hash": cfg_hash,
            "query_time_utc": ctx.query_time_utc,
            "welford_stats_hash": frozen_stats.stats_hash,
            "zero_variance_features": list(welford_report.zero_variance_features),
            "log_sum_exp": round(rank_res.log_sum_exp, 8),
            "probability_sum": round(rank_res.probability_sum, 8),
            "quota_allocation": asdict(mix_res.allocation),
            "max_consecutive_observed": mix_res.max_consecutive_observed,
            "angle_distribution": mix_res.angle_distribution,
            "filtered_strip_routes": [asdict(r) for r in reset_res.filtered_records],
            "isolated_anomalies": anomalies,
            "recommendations": [asdict(e) for e in mix_res.entries],
        }

    def _get_or_fit_stats(self, fallback_vectors: list[Any]) -> WelfordFeatureStats:
        if self._frozen_catalog_stats is not None:
            return self._frozen_catalog_stats
        catalog = self.vault.load_routes()
        if catalog:
            vecs = [
                self.welford_norm.build_feature_vector(route=r, climber_max_v_grade=4, is_valid=True)
                for r in catalog
            ]
            self._frozen_catalog_stats = self.welford_norm.fit_freeze(vecs)
            return self._frozen_catalog_stats
        return self.welford_norm.fit_freeze(fallback_vectors)

    def export_audit_ledger(self, output_path: str | Path) -> AtomicExportReceipt:
        """Atomically write ranking audit logs and intercepts via os.replace."""
        return self.rank_logger.export_atomic_json(output_path)

    def evaluate_offline_sessions(self, sessions: list[dict[str, Any]]) -> OfflineEvalSummary:
        """Run offline NDCG@K / MRR / angle coverage evaluation over session logs."""
        return self.eval_service.evaluate_batch(sessions)
