from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from boulder_gym_rank.baseline_cohort import (
    BaselineCohortService,
    BaselineAssignment,
    MID_GRADE_MAX,
    MID_GRADE_MIN,
)
from boulder_gym_rank.boulder_rank_log import (
    AtomicExportReceipt,
    BoulderRankLogService,
    StripInterceptRecord,
)
from boulder_gym_rank.climb_ndcg_eval import ClimbNdcgEvalService, OfflineEvalSummary
from boulder_gym_rank.climber_ctx_prep import ClimberContextPrepService, SanitizedClimberContext
from boulder_gym_rank.hold_welford_norm import FEATURE_NAMES, HoldWelfordNormService, WelfordFeatureStats
from boulder_gym_rank.recommendation_run import (
    MEMBER_STATUS_ACCEPTED,
    MEMBER_STATUS_ERROR,
    MEMBER_STATUS_QUARANTINED,
    MEMBER_STATUS_RETRY_DEDUPLICATED,
    MEMBER_STATUS_RETRY_QUARANTINED,
    MEMBER_STATUS_RETRIED_ACCEPTED,
    RETRY_OUTCOME_ACCEPTED,
    RETRY_OUTCOME_QUARANTINED,
    RecommendationRunService,
)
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


def build_recommendation_evidence(
    *,
    route: dict[str, Any],
    norm_item: Any,
    scored: Any,
    assignment: BaselineAssignment,
    policy: BoulderPolicySpec,
) -> dict[str, Any]:
    """Assemble the per-route traceable basis block shown on the recommendation slip."""
    z_by_name = dict(zip(FEATURE_NAMES, norm_item.z_vector))
    contributions = dict(scored.factor_contributions or {})
    spacing_raw = route.get("hold_spacing_cm")
    tilt_raw = route.get("wall_tilt_deg")

    basis_lines = [
        f"特征基准=中级 V{MID_GRADE_MIN}-V{MID_GRADE_MAX} 拟合锚点 "
        f"{assignment.baseline_id}（stats_hash={norm_item.stats_hash}）",
        (
            f"支点间距={spacing_raw}cm，标准化 z_spacing={z_by_name['hold_spacing_cm']:+.3f}，"
            f"权重 spacing_weight={policy.spacing_weight:.2f}，"
            f"估分贡献 {contributions.get('spacing_z_term', 0.0):+.4f}"
        ),
        (
            f"岩壁仰角={tilt_raw}°，标准化 z_tilt={z_by_name['wall_tilt_deg']:+.3f}，"
            f"权重 tilt_weight={policy.tilt_weight:.2f}，"
            f"估分贡献 {contributions.get('tilt_z_term', 0.0):+.4f}"
        ),
        f"校准完攀概率={scored.send_probability:.4f}，排序依据校准 logit={scored.calibrated_logit:.4f}",
    ]
    return {
        "baseline_id": assignment.baseline_id,
        "baseline_kind": assignment.baseline_kind,
        "cohort_key": assignment.cohort_key,
        "baseline_reason_code": assignment.reason_code,
        "stats_hash": norm_item.stats_hash,
        "feature_fit_population": f"mid_grade_routes_V{MID_GRADE_MIN}-V{MID_GRADE_MAX}",
        "raw_features": {
            "hold_spacing_cm": spacing_raw,
            "wall_tilt_deg": tilt_raw,
            "v_grade": route.get("v_grade"),
            "hold_incut_score": route.get("hold_incut_score"),
            "crux_move_count": route.get("crux_move_count"),
        },
        "standardized_features": {
            "z_spacing": z_by_name["hold_spacing_cm"],
            "z_tilt": z_by_name["wall_tilt_deg"],
            "z_grade_delta": z_by_name["grade_delta"],
            "z_crux_density": z_by_name["crux_density"],
            "z_incut": z_by_name["hold_incut_score"],
        },
        "applied_weights": {
            "spacing_weight": float(policy.spacing_weight),
            "tilt_weight": float(policy.tilt_weight),
            "reach_weight": float(policy.reach_weight),
            "grade_penalty_weight": float(policy.grade_penalty_weight),
            "incut_weight": float(policy.incut_weight),
            "temperature": float(policy.temperature),
        },
        "score_contributions": contributions,
        "calibrated_logit": float(scored.calibrated_logit),
        "send_probability": float(scored.send_probability),
        "rank_reason": scored.rank_reason,
        "basis_text": "；".join(basis_lines) + "。",
    }


class BoulderRerankEngine:
    """Coordinate climber preprocessing, baseline cohorts, Welford normalization, ranking,
    mixing, feature-cache invalidation, and idempotent batch/retry audit ledger."""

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
        self.baseline_cohort = BaselineCohortService(self.welford_norm, vault=self.vault)
        self.recommendation_runs = RecommendationRunService(self.vault)
        self._mid_anchor_stats: WelfordFeatureStats | None = None
        self._catalog_feature_state: dict[str, Any] = {}

        self._bootstrap_storage(
            policy_path=Path(policy_path) if policy_path else _default_policy_path(),
            seed_routes_path=Path(seed_routes_path) if seed_routes_path else _default_seed_path(),
        )
        state = self.vault.get_catalog_feature_state()
        self._catalog_feature_state = state
        # Boot caches are empty; align the ranker namespace with persisted catalog version.
        self.send_ranker.sync_feature_namespace(state["feature_version"], state["features_hash"])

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

    def catalog_feature_state(self) -> dict[str, Any]:
        """Return catalog feature version/hash plus ranker cache diagnostics."""
        state = self.vault.get_catalog_feature_state()
        return {
            **state,
            "ranker_feature_version": self.send_ranker.feature_version,
            "ranker_features_hash": self.send_ranker.features_hash,
            "ranker_cache_size": self.send_ranker.cache_size,
            "feature_invalidation_events": list(
                self.send_ranker.feature_invalidation_history
            ),
        }

    def upsert_catalog_routes(self, routes: list[dict[str, Any]]) -> int:
        """Upsert gym route records and immediately invalidate every stale score cache.

        The mid-grade anchor statistics are dropped and the ranker cache is evicted under
        the new catalog feature version, so old estimates can never be reused after a
        route feature update.
        """
        count = self.vault.upsert_routes(routes)
        state = self.vault.get_catalog_feature_state()
        self._catalog_feature_state = state
        self._mid_anchor_stats = None
        evicted = self.send_ranker.invalidate_for_feature_update(
            state["feature_version"], state["features_hash"]
        )
        self._last_feature_invalidation_evicted = evicted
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

    # ------------------------------------------------------------------
    # Baseline cohort observability
    # ------------------------------------------------------------------

    def resolve_baseline(self, climber_payload: dict[str, Any]) -> dict[str, Any]:
        """Run climber prep and return the baseline-sharing decision for one member."""
        prep_res = self.climber_prep.prepare_batch([climber_payload])
        if not prep_res.contexts:
            return {
                "accepted": False,
                "quarantined_member_ids": list(prep_res.quarantined_member_ids),
                "isolated_anomalies": [asdict(a) for a in prep_res.isolated_anomalies],
            }
        ctx = prep_res.contexts[0]
        sample_count = BaselineCohortService.sample_count_from_payload(climber_payload, ctx)
        assignment = self.baseline_cohort.resolve_assignment(
            member_id=ctx.member_id,
            max_v_grade=ctx.max_v_grade,
            sample_count=sample_count,
        )
        return {
            "accepted": True,
            "assignment": assignment.to_dict(),
            "policy": self.baseline_cohort.decision_policy(),
            "cohorts": self.baseline_cohort.cohort_views(),
        }

    def list_baseline_cohorts(self) -> dict[str, Any]:
        """Return the baseline-sharing policy and all persisted cohort memberships."""
        return {
            "policy": self.baseline_cohort.decision_policy(),
            "cohorts": self.baseline_cohort.cohort_views(),
            "assignments": self.vault.list_baseline_assignments(),
        }

    # ------------------------------------------------------------------
    # Recommendation entry points
    # ------------------------------------------------------------------

    def recommend_single(
        self,
        climber_payload: dict[str, Any],
        routes_override: list[dict[str, Any]] | None = None,
        *,
        recommendation_id: str | None = None,
        idempotency_key: str | None = None,
        run_kind: str = "SINGLE",
    ) -> dict[str, Any]:
        """Run the full pipeline for one climber request and persist an audit record."""
        prep_res = self.climber_prep.prepare_batch([climber_payload])
        if not prep_res.contexts:
            return {
                "accepted": False,
                "recommendation_id": recommendation_id,
                "quarantined_member_ids": list(prep_res.quarantined_member_ids),
                "isolated_anomalies": [asdict(a) for a in prep_res.isolated_anomalies],
                "recommendations": [],
            }

        ctx = prep_res.contexts[0]
        sample_count = BaselineCohortService.sample_count_from_payload(climber_payload, ctx)
        personal_route_ids = BaselineCohortService.personal_route_ids_from_payload(climber_payload)
        # A single request tied to a recommendation reuses the batch slot's accounting key,
        # so a batch -> single switch can never book the same member twice.
        effective_key = idempotency_key
        if effective_key is None and recommendation_id:
            effective_key = f"{recommendation_id}:{ctx.member_id}"
        return self._run_for_context(
            ctx=ctx,
            isolated_count=len(prep_res.isolated_anomalies),
            anomalies=[asdict(a) for a in prep_res.isolated_anomalies],
            routes_override=routes_override,
            recommendation_id=recommendation_id,
            run_kind=run_kind,
            idempotency_key=effective_key,
            sample_count=sample_count,
            personal_route_ids=personal_route_ids,
        )

    def recommend_batch(
        self,
        climber_payloads: list[dict[str, Any]],
        routes_override: list[dict[str, Any]] | None = None,
        *,
        recommendation_id: str | None = None,
    ) -> dict[str, Any]:
        """Run climber preprocessing, isolation, and route ranking across a batch.

        The batch owns a stable ``recommendation_id``.  Every accepted member is
        accounted under the idempotency key ``<recommendation_id>:<member_id>`` so a
        later single-person retry never writes a duplicate ledger row.  Original
        anomalies are appended to the batch record and remain queryable after retries.
        """
        payloads = list(climber_payloads)
        rec_id = recommendation_id or f"REC-{uuid.uuid4().hex[:16].upper()}"
        batch_record, created = self.recommendation_runs.start_batch(
            rec_id, payloads, processed_count=len(payloads)
        )
        if not created:
            # Idempotent re-submission of the same logical recommendation: return the
            # persisted batch view instead of re-running and appending duplicate anomalies.
            existing_view = self.recommendation_runs.get_batch(rec_id)
            return {
                "recommendation_id": rec_id,
                "batch_status": existing_view.batch.status if existing_view else batch_record.status,
                "replayed": True,
                "processed_count": batch_record.processed_count,
                "accepted_count": batch_record.accepted_count,
                "quarantined_count": batch_record.quarantined_count,
                "quarantined_member_ids": [
                    str(m.member_id)
                    for m in (existing_view.members if existing_view else ())
                    if m.status == MEMBER_STATUS_QUARANTINED
                ],
                "isolated_anomalies": [
                    {
                        "member_id": a.member_id,
                        "row_index": a.row_index,
                        "field_name": a.field_name,
                        "raw_value": a.raw_value,
                        "reason_code": a.reason_code,
                        "severity": a.severity,
                        "detail": a.detail,
                    }
                    for a in (existing_view.anomalies if existing_view else ())
                ],
                "errors": [],
                "results": [],
                "recommendation_view": existing_view.to_dict() if existing_view else {},
                "anomaly_query": f"GET /api/recommendations/{rec_id}",
            }

        prep_res = self.climber_prep.prepare_batch(payloads)
        row_index_by_member = self._row_index_map(payloads)

        anomaly_dicts = [asdict(a) for a in prep_res.isolated_anomalies]
        for item in anomaly_dicts:
            member_id = str(item.get("member_id", ""))
            item["row_index"] = self._row_index_for_member(member_id, row_index_by_member)
        self.recommendation_runs.append_anomalies(rec_id, anomaly_dicts)

        quarantine_reason: dict[str, str] = {}
        for anomaly in prep_res.isolated_anomalies:
            if anomaly.severity == "QUARANTINE":
                quarantine_reason.setdefault(anomaly.member_id, anomaly.reason_code)
        for quarantined_id in prep_res.quarantined_member_ids:
            self.recommendation_runs.record_member(
                rec_id,
                row_index=self._row_index_for_member(str(quarantined_id), row_index_by_member),
                member_id=str(quarantined_id),
                status=MEMBER_STATUS_QUARANTINED,
                reason_code=quarantine_reason.get(str(quarantined_id), "QUARANTINED"),
            )

        payload_by_member: dict[str, dict[str, Any]] = {}
        for raw in payloads:
            if isinstance(raw, dict):
                token = str(raw.get("member_id") or "").strip()
                if token and token not in payload_by_member:
                    payload_by_member[token] = raw

        results: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        for ctx in prep_res.contexts:
            raw_payload = payload_by_member.get(ctx.member_id, {})
            sample_count = BaselineCohortService.sample_count_from_payload(raw_payload, ctx)
            personal_route_ids = BaselineCohortService.personal_route_ids_from_payload(raw_payload)
            member_row_index = row_index_by_member.get(ctx.member_id, -1)
            try:
                outcome = self._run_for_context(
                    ctx=ctx,
                    isolated_count=len(prep_res.isolated_anomalies),
                    anomalies=[],
                    routes_override=routes_override,
                    recommendation_id=rec_id,
                    run_kind="BATCH",
                    idempotency_key=f"{rec_id}:{ctx.member_id}",
                    sample_count=sample_count,
                    personal_route_ids=personal_route_ids,
                )
            except Exception as exc:  # isolate one member so the rest of the batch completes
                error_record = {
                    "member_id": ctx.member_id,
                    "reason_code": "RECOMMENDATION_MEMBER_ERROR",
                    "detail": repr(exc),
                }
                errors.append(error_record)
                results.append({"accepted": False, "member_id": ctx.member_id, "error": error_record})
                self.recommendation_runs.record_member(
                    rec_id,
                    row_index=member_row_index,
                    member_id=ctx.member_id,
                    status=MEMBER_STATUS_ERROR,
                    reason_code="RECOMMENDATION_MEMBER_ERROR",
                )
                self.recommendation_runs.append_anomalies(
                    rec_id,
                    [
                        {
                            "member_id": ctx.member_id,
                            "row_index": member_row_index,
                            "field_name": "pipeline",
                            "raw_value": "",
                            "reason_code": "RECOMMENDATION_MEMBER_ERROR",
                            "severity": "ERROR",
                            "detail": repr(exc),
                        }
                    ],
                )
                continue

            results.append(outcome)
            self.recommendation_runs.record_member(
                rec_id,
                row_index=member_row_index,
                member_id=ctx.member_id,
                status=MEMBER_STATUS_ACCEPTED,
                audit_id=str(outcome.get("audit_id", "")),
            )

        batch_record = self.recommendation_runs.complete_batch(
            rec_id,
            accepted_count=len(prep_res.contexts),
            quarantined_count=len(prep_res.quarantined_member_ids),
            error_count=len(errors),
        )
        return {
            "recommendation_id": rec_id,
            "batch_status": batch_record.status,
            "processed_count": prep_res.processed_count,
            "accepted_count": prep_res.accepted_count,
            "quarantined_count": prep_res.quarantined_count,
            "quarantined_member_ids": list(prep_res.quarantined_member_ids),
            "isolated_anomalies": anomaly_dicts,
            "errors": errors,
            "results": results,
            "anomaly_query": f"GET /api/recommendations/{rec_id}",
        }

    def recommend_retry(
        self,
        recommendation_id: str,
        climber_payload: dict[str, Any],
        routes_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Retry one member of an existing batch as a single-person recommendation.

        The same ``recommendation_id`` and ``<rec>:<member>`` idempotency key are used,
        so an already-accounted member produces no duplicate ledger row; the original
        batch anomalies stay untouched and are returned for traceability.
        """
        rec_id = str(recommendation_id)
        view = self.recommendation_runs.get_batch(rec_id)
        if view is None:
            raise LookupError(f"Unknown recommendation_id: {rec_id}")

        payload = climber_payload if isinstance(climber_payload, dict) else {}
        prep_res = self.climber_prep.prepare_batch([climber_payload])
        original_anomalies = [asdict(a) for a in view.anomalies]

        if not prep_res.contexts:
            retry_anomalies = [asdict(a) for a in prep_res.isolated_anomalies]
            target_member = (
                retry_anomalies[-1]["member_id"]
                if retry_anomalies
                else str(payload.get("member_id") or "UNKNOWN")
            )
            reason_code = (
                retry_anomalies[-1]["reason_code"]
                if retry_anomalies
                else "RETRY_CLIMBER_QUARANTINED"
            )
            self.recommendation_runs.record_retry(
                rec_id,
                target_member,
                outcome=RETRY_OUTCOME_QUARANTINED,
                reason_code=reason_code,
                request_payload=climber_payload,
                member_status=MEMBER_STATUS_RETRY_QUARANTINED,
            )
            return {
                "accepted": False,
                "recommendation_id": rec_id,
                "retry": {
                    "outcome": RETRY_OUTCOME_QUARANTINED,
                    "reason_code": reason_code,
                    "ledger_deduplicated": False,
                },
                "quarantined_member_ids": list(prep_res.quarantined_member_ids),
                "isolated_anomalies": retry_anomalies,
                "original_batch_anomalies": original_anomalies,
            }

        ctx = prep_res.contexts[0]
        slot = self.recommendation_runs.find_member_slot(rec_id, ctx.member_id)
        prior_attempts = int(slot["retry_count"]) if slot else 0
        sample_count = BaselineCohortService.sample_count_from_payload(payload, ctx)
        personal_route_ids = BaselineCohortService.personal_route_ids_from_payload(payload)

        outcome = self._run_for_context(
            ctx=ctx,
            isolated_count=len(prep_res.isolated_anomalies),
            anomalies=[asdict(a) for a in prep_res.isolated_anomalies],
            routes_override=routes_override,
            recommendation_id=rec_id,
            run_kind="RETRY",
            idempotency_key=f"{rec_id}:{ctx.member_id}",
            sample_count=sample_count,
            personal_route_ids=personal_route_ids,
        )
        deduplicated = bool(outcome.get("ledger_deduplicated"))
        member_status = (
            MEMBER_STATUS_RETRY_DEDUPLICATED if deduplicated else MEMBER_STATUS_RETRIED_ACCEPTED
        )
        attempt = self.recommendation_runs.record_retry(
            rec_id,
            ctx.member_id,
            outcome=RETRY_OUTCOME_ACCEPTED,
            audit_id=str(outcome.get("audit_id", "")),
            ledger_deduplicated=deduplicated,
            request_payload=climber_payload,
            member_status=member_status,
        )
        outcome["retry"] = {
            "retry_attempt": attempt,
            "prior_retry_count": prior_attempts,
            "outcome": RETRY_OUTCOME_ACCEPTED,
            "ledger_deduplicated": deduplicated,
            "accounting_key": f"{rec_id}:{ctx.member_id}",
            "original_batch_status": view.batch.status,
            "original_anomaly_count": len(original_anomalies),
        }
        outcome["original_batch_anomalies"] = original_anomalies
        return outcome

    def get_recommendation_batch(self, recommendation_id: str) -> dict[str, Any]:
        """Return the queryable batch view: members, original anomalies, retries, ledger."""
        view = self.recommendation_runs.get_batch(str(recommendation_id))
        if view is None:
            raise LookupError(f"Unknown recommendation_id: {recommendation_id}")
        return view.to_dict()

    def get_recommendation(self, recommendation_id: str) -> dict[str, Any]:
        """Alias for :meth:`get_recommendation_batch`."""
        return self.get_recommendation_batch(recommendation_id)

    def retry_member(
        self,
        recommendation_id: str,
        climber_payload: dict[str, Any],
        routes_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Alias for :meth:`recommend_retry` (batch → single-person retry)."""
        return self.recommend_retry(recommendation_id, climber_payload, routes_override)

    def list_recommendation_batches(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent recommendation batch headers."""
        return self.recommendation_runs.list_batches(limit=limit)

    def list_recommendations(self, limit: int = 50) -> list[dict[str, Any]]:
        """Alias for :meth:`list_recommendation_batches`."""
        return self.list_recommendation_batches(limit=limit)

    @staticmethod
    def _row_index_map(payloads: list[Any]) -> dict[str, int]:
        mapping: dict[str, int] = {}
        for idx, raw in enumerate(payloads):
            token = ClimberContextPrepService.row_member_token(raw, idx)
            mapping.setdefault(token, idx)
        return mapping

    @staticmethod
    def _row_index_for_member(member_id: str, row_index_by_member: dict[str, int]) -> int:
        if member_id in row_index_by_member:
            return row_index_by_member[member_id]
        if member_id.startswith("ROW-"):
            try:
                return int(member_id.split("-", 1)[1])
            except ValueError:
                return -1
        return -1

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def _run_for_context(
        self,
        ctx: SanitizedClimberContext,
        isolated_count: int,
        anomalies: list[dict[str, Any]],
        routes_override: list[dict[str, Any]] | None = None,
        *,
        recommendation_id: str | None = None,
        run_kind: str = "SINGLE",
        idempotency_key: str | None = None,
        sample_count: int | None = None,
        personal_route_ids: list[str] | tuple[str, ...] | None = None,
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

        # Stage 2: Baseline decision (mid-grade anchor by default / shared cohort / shrunk personal)
        if routes_override is None and self._mid_anchor_stats is not None:
            anchor_stats = self._mid_anchor_stats
        else:
            anchor_stats = self.baseline_cohort.build_anchor_stats(raw_routes)
            if routes_override is None:
                self._mid_anchor_stats = anchor_stats

        resolved_sample_count = (
            int(sample_count) if sample_count is not None else len(ctx.recent_send_ids)
        )
        history_ids = list(dict.fromkeys(
            [*(personal_route_ids or []), *sorted(ctx.recent_send_ids)]
        ))
        assignment, baseline_stats = self.baseline_cohort.assign_baseline(
            member_id=ctx.member_id,
            max_v_grade=ctx.max_v_grade,
            sample_count=resolved_sample_count,
            catalog_routes=raw_routes,
            anchor_stats=anchor_stats,
            personal_route_ids=history_ids,
        )

        # Stage 3: Welford robust standardization using the resolved frozen baseline
        feature_vectors = [
            self.welford_norm.build_feature_vector(
                route=r,
                climber_max_v_grade=ctx.max_v_grade,
                is_valid=bool(r.get("is_valid", True)),
            )
            for r in active_routes
        ]
        welford_report = self.welford_norm.transform_batch(feature_vectors, stats=baseline_stats)
        norm_by_id = {item.route_id: item for item in welford_report.normalized_items}

        # Stage 4: Shifted Softmax / LogSumExp batch-invariant send probability scoring.
        # The standardized spacing/tilt z-values are additive logit factors (see evidence).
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
            spacing_weight=policy.spacing_weight,
            tilt_weight=policy.tilt_weight,
            logit_bias=policy.logit_bias,
            config_hash=cfg_hash,
        )
        rank_res = self.send_ranker.rank_candidates(rank_inputs, cfg=rank_cfg)
        scored_by_id = {scored.route_id: scored for scored in rank_res.scored_candidates}

        # Stage 5: Combine calibrated send probability with reset freshness multiplier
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

        # Stage 6: Decimal largest-remainder quota conservation + sliding-window angle mixing
        quota_spec = AngleQuotaSpec(
            angle_ratios=policy.angle_ratios,
            target_k=ctx.top_k,
            window_size=policy.window_size,
            max_consecutive_same_angle=policy.max_consecutive_same_angle,
        )
        mix_res = self.angle_mixer.diversify(mix_candidates, quota_spec)

        # Stage 7: Audit log & strip interception recording (idempotent per recommendation slot)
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
            recommendation_id=recommendation_id,
            run_kind=run_kind,
            idempotency_key=idempotency_key,
        )

        # Stage 8: Enrich every slip row with the traceable standardized-feature basis.
        recommendations: list[dict[str, Any]] = []
        for entry in mix_res.entries:
            row = asdict(entry)
            scored = scored_by_id.get(entry.route_id)
            norm_item = norm_by_id.get(entry.route_id)
            if scored is not None and norm_item is not None:
                row["evidence"] = build_recommendation_evidence(
                    route=route_by_id[entry.route_id],
                    norm_item=norm_item,
                    scored=scored,
                    assignment=assignment,
                    policy=policy,
                )
            recommendations.append(row)

        return {
            "accepted": True,
            "audit_id": audit_entry.audit_id,
            "ledger_deduplicated": audit_entry.deduplicated,
            "recommendation_id": recommendation_id,
            "run_kind": run_kind,
            "member_id": ctx.member_id,
            "policy_version": active_rev.version,
            "config_hash": cfg_hash,
            "query_time_utc": ctx.query_time_utc,
            "baseline": assignment.to_dict(),
            "welford_stats_hash": baseline_stats.stats_hash,
            "catalog_feature_version": self._catalog_feature_state.get("feature_version", 0),
            "catalog_features_hash": self._catalog_feature_state.get("features_hash", "unversioned"),
            "rank_cache_hit": rank_res.cache_hit,
            "zero_variance_features": list(welford_report.zero_variance_features),
            "log_sum_exp": round(rank_res.log_sum_exp, 8),
            "probability_sum": round(rank_res.probability_sum, 8),
            "quota_allocation": asdict(mix_res.allocation),
            "max_consecutive_observed": mix_res.max_consecutive_observed,
            "angle_distribution": mix_res.angle_distribution,
            "filtered_strip_routes": [asdict(r) for r in reset_res.filtered_records],
            "isolated_anomalies": anomalies,
            "recommendations": recommendations,
        }

    def export_audit_ledger(self, output_path: str | Path) -> AtomicExportReceipt:
        """Atomically write ranking audit logs and intercepts via os.replace."""
        return self.rank_logger.export_atomic_json(output_path)

    def evaluate_offline_sessions(self, sessions: list[dict[str, Any]]) -> OfflineEvalSummary:
        """Run offline NDCG@K / MRR / angle coverage evaluation over session logs."""
        return self.eval_service.evaluate_batch(sessions)
