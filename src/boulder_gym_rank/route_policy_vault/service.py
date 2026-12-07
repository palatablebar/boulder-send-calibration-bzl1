from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, InvalidOperation
from typing import Any

from boulder_gym_rank.boulder_rank_log.service import BoulderRankLogService
from boulder_gym_rank.reset_age_rerank.contracts import ResetAgeRerankConfig
from boulder_gym_rank.reset_age_rerank.service import ResetAgeRerankService
from boulder_gym_rank.route_policy_vault.contracts import (
    BoulderPolicySpec,
    PolicyMutationResult,
    PolicyRevisionRecord,
    StalePolicyVersionError,
)
from boulder_gym_rank.send_prob_ranker.contracts import RankerCalibrationConfig
from boulder_gym_rank.send_prob_ranker.service import SendProbabilityRankerService
from boulder_gym_rank.sqlite_vault import OptimisticLockConflictError, SqliteWalVault


def compute_policy_config_hash(spec: BoulderPolicySpec) -> str:
    """Compute a deterministic SHA-256 config_hash from canonical policy parameters."""
    canonical = json.dumps(spec.to_canonical_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _validate_policy_spec(spec: BoulderPolicySpec) -> BoulderPolicySpec:
    if not spec.angle_ratios:
        raise ValueError("angle_ratios must not be empty.")
    total = Decimal("0")
    cleaned_ratios: dict[str, str] = {}
    for angle, raw in spec.angle_ratios.items():
        try:
            dec = Decimal(str(raw))
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Invalid Decimal ratio for {angle!r}: {raw!r}") from exc
        if dec < Decimal("0"):
            raise ValueError(f"Negative ratio for {angle!r}: {dec}")
        cleaned_ratios[str(angle).strip().lower()] = str(dec)
        total += dec
    if total <= Decimal("0"):
        raise ValueError("Sum of angle_ratios must be positive.")
    if spec.window_size < 1 or spec.max_consecutive_same_angle < 1:
        raise ValueError("window_size and max_consecutive_same_angle must be >= 1.")
    if spec.half_life_days <= 0.0:
        raise ValueError("half_life_days must be > 0.")
    if spec.temperature <= 0.0:
        raise ValueError("temperature must be > 0.")
    for weight_name in ("spacing_weight", "tilt_weight"):
        if not math.isfinite(float(getattr(spec, weight_name))):
            raise ValueError(f"{weight_name} must be finite.")

    return BoulderPolicySpec(
        angle_ratios=cleaned_ratios,
        window_size=int(spec.window_size),
        max_consecutive_same_angle=int(spec.max_consecutive_same_angle),
        half_life_days=float(spec.half_life_days),
        freshness_weight=float(spec.freshness_weight),
        temperature=float(spec.temperature),
        reach_weight=float(spec.reach_weight),
        grade_penalty_weight=float(spec.grade_penalty_weight),
        incut_weight=float(spec.incut_weight),
        spacing_weight=float(spec.spacing_weight),
        tilt_weight=float(spec.tilt_weight),
        logit_bias=float(spec.logit_bias),
        published_by=str(spec.published_by or "setter_admin"),
        note=str(spec.note or ""),
    )


class RoutePolicyVaultService:
    """Manage versioned gym ranking policies in SQLite WAL and broadcast cache invalidations."""

    def __init__(
        self,
        vault: SqliteWalVault,
        send_ranker: SendProbabilityRankerService | None = None,
        reset_reranker: ResetAgeRerankService | None = None,
        rank_logger: BoulderRankLogService | None = None,
    ) -> None:
        self._vault = vault
        self._send_ranker = send_ranker
        self._reset_reranker = reset_reranker
        self._rank_logger = rank_logger

    def attach_subscribers(
        self,
        send_ranker: SendProbabilityRankerService | None = None,
        reset_reranker: ResetAgeRerankService | None = None,
        rank_logger: BoulderRankLogService | None = None,
    ) -> None:
        """Attach downstream service instances that receive config_hash invalidation broadcasts."""
        if send_ranker is not None:
            self._send_ranker = send_ranker
        if reset_reranker is not None:
            self._reset_reranker = reset_reranker
        if rank_logger is not None:
            self._rank_logger = rank_logger

    def ensure_initialized(self, initial_spec: BoulderPolicySpec) -> PolicyRevisionRecord:
        """Return existing active policy or bootstrap version 1 inside WAL transaction."""
        existing = self._vault.get_active_policy_row()
        if existing is not None:
            rev = self._row_to_record(existing)
            self._broadcast_invalidation(rev)
            return rev

        validated = _validate_policy_spec(initial_spec)
        cfg_hash = compute_policy_config_hash(validated)
        try:
            row = self._vault.commit_new_policy(
                expected_version=0,
                config_hash=cfg_hash,
                policy_json=json.dumps(validated.to_canonical_dict(), sort_keys=True),
                published_by=validated.published_by,
                note=validated.note or "Initial bootstrap policy",
            )
            rev = self._row_to_record(row)
        except OptimisticLockConflictError:
            active = self._vault.get_active_policy_row()
            if active is None:
                raise
            rev = self._row_to_record(active)
        self._broadcast_invalidation(rev)
        return rev

    def get_active_policy(self) -> PolicyRevisionRecord:
        """Fetch currently active policy revision."""
        row = self._vault.get_active_policy_row()
        if row is None:
            raise LookupError("No active policy revision exists in vault.")
        return self._row_to_record(row)

    def list_revisions(self) -> list[PolicyRevisionRecord]:
        """List all persisted policy revisions in version order."""
        return [self._row_to_record(row) for row in self._vault.list_policy_rows()]

    def publish_policy(
        self,
        spec: BoulderPolicySpec,
        expected_version: int,
    ) -> PolicyMutationResult:
        """Publish a new policy revision using BEGIN IMMEDIATE optimistic lock and invalidate caches."""
        validated = _validate_policy_spec(spec)
        cfg_hash = compute_policy_config_hash(validated)
        policy_json = json.dumps(validated.to_canonical_dict(), sort_keys=True)

        try:
            row = self._vault.commit_new_policy(
                expected_version=int(expected_version),
                config_hash=cfg_hash,
                policy_json=policy_json,
                published_by=validated.published_by,
                note=validated.note,
            )
        except OptimisticLockConflictError as exc:
            raise StalePolicyVersionError(exc.expected_version, exc.actual_version) from exc

        revision = self._row_to_record(row)
        targets, evicted = self._broadcast_invalidation(revision)
        return PolicyMutationResult(
            action="PUBLISH",
            active_revision=revision,
            previous_version=int(expected_version),
            invalidated_targets=targets,
            evicted_cache_entries=evicted,
        )

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
    ) -> PolicyMutationResult:
        """Roll back active policy pointer to a prior revision and broadcast invalidation."""
        try:
            row = self._vault.rollback_active_policy(
                target_version=int(target_version),
                expected_version=int(expected_version),
            )
        except OptimisticLockConflictError as exc:
            raise StalePolicyVersionError(exc.expected_version, exc.actual_version) from exc

        revision = self._row_to_record(row)
        targets, evicted = self._broadcast_invalidation(revision)
        return PolicyMutationResult(
            action="ROLLBACK",
            active_revision=revision,
            previous_version=int(expected_version),
            invalidated_targets=targets,
            evicted_cache_entries=evicted,
        )

    def _broadcast_invalidation(
        self,
        revision: PolicyRevisionRecord,
    ) -> tuple[tuple[str, ...], dict[str, int]]:
        targets: list[str] = []
        evicted: dict[str, int] = {}
        spec = revision.spec
        cfg_hash = revision.config_hash

        if self._send_ranker is not None:
            new_ranker_cfg = RankerCalibrationConfig(
                temperature=spec.temperature,
                reach_weight=spec.reach_weight,
                grade_penalty_weight=spec.grade_penalty_weight,
                incut_weight=spec.incut_weight,
                spacing_weight=spec.spacing_weight,
                tilt_weight=spec.tilt_weight,
                logit_bias=spec.logit_bias,
                config_hash=cfg_hash,
            )
            evicted["send_prob_ranker"] = self._send_ranker.invalidate_for_config_hash(
                cfg_hash,
                updated_config=new_ranker_cfg,
            )
            targets.append("send_prob_ranker")

        if self._reset_reranker is not None:
            new_reset_cfg = ResetAgeRerankConfig(
                half_life_days=spec.half_life_days,
                freshness_weight=spec.freshness_weight,
                config_hash=cfg_hash,
            )
            evicted["reset_age_rerank"] = self._reset_reranker.invalidate_for_config_hash(
                cfg_hash,
                updated_config=new_reset_cfg,
            )
            targets.append("reset_age_rerank")

        if self._rank_logger is not None:
            evicted["boulder_rank_log"] = self._rank_logger.invalidate_for_config_hash(cfg_hash)
            targets.append("boulder_rank_log")

        return tuple(targets), evicted

    @staticmethod
    def spec_from_dict(payload: dict[str, Any]) -> BoulderPolicySpec:
        """Construct a BoulderPolicySpec from a raw JSON/dict object."""
        return BoulderPolicySpec(
            angle_ratios={str(k): str(v) for k, v in (payload.get("angle_ratios") or {}).items()},
            window_size=int(payload.get("window_size", 3)),
            max_consecutive_same_angle=int(payload.get("max_consecutive_same_angle", 1)),
            half_life_days=float(payload.get("half_life_days", 14.0)),
            freshness_weight=float(payload.get("freshness_weight", 0.45)),
            temperature=float(payload.get("temperature", 1.25)),
            reach_weight=float(payload.get("reach_weight", 0.35)),
            grade_penalty_weight=float(payload.get("grade_penalty_weight", 0.60)),
            incut_weight=float(payload.get("incut_weight", 0.25)),
            spacing_weight=float(payload.get("spacing_weight", 0.15)),
            tilt_weight=float(payload.get("tilt_weight", 0.10)),
            logit_bias=float(payload.get("logit_bias", 0.10)),
            published_by=str(payload.get("published_by", "setter_admin")),
            note=str(payload.get("note", "")),
        )

    @classmethod
    def _row_to_record(cls, row: dict[str, Any]) -> PolicyRevisionRecord:
        raw_dict = json.loads(row["policy_json"])
        raw_dict["published_by"] = row.get("published_by", "setter_admin")
        raw_dict["note"] = row.get("note", "")
        spec = cls.spec_from_dict(raw_dict)
        return PolicyRevisionRecord(
            version=int(row["version"]),
            config_hash=str(row["config_hash"]),
            spec=spec,
            is_active=bool(row["is_active"]),
            published_by=str(row["published_by"]),
            note=str(row.get("note", "")),
            created_at_utc=str(row["created_at"]),
        )
