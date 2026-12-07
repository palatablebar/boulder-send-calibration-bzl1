from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable

from boulder_gym_rank.send_prob_ranker.contracts import (
    RankCandidateInput,
    RankerCalibrationConfig,
    ScoredRouteCandidate,
    SendRankBatchResult,
)


def stable_sigmoid(logit: float) -> float:
    """Compute 1 / (1 + exp(-logit)) without overflow for extreme positive or negative inputs."""
    if not math.isfinite(logit):
        if math.isnan(logit):
            return 0.0
        return 1.0 if logit > 0 else 0.0
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def shifted_logsumexp(logits: Iterable[float], valid_mask: Iterable[bool] | None = None) -> float:
    """Compute log(sum(exp(x_i))) over valid items by shifting by max(valid_logits)."""
    vals = list(logits)
    masks = list(valid_mask) if valid_mask is not None else [True] * len(vals)
    active = [float(x) for x, ok in zip(vals, masks) if ok and math.isfinite(float(x))]
    if not active:
        return 0.0
    anchor = max(active)
    summed = sum(math.exp(x - anchor) for x in active)
    return anchor + math.log(summed)


def shifted_softmax(
    logits: Iterable[float],
    valid_mask: Iterable[bool] | None = None,
) -> list[float]:
    """Compute masked shifted Softmax probabilities where invalid entries receive exact 0.0."""
    vals = [float(v) for v in logits]
    masks = list(valid_mask) if valid_mask is not None else [True] * len(vals)
    if len(vals) != len(masks):
        raise ValueError("logits and valid_mask must have identical lengths.")
    active_vals = [x for x, ok in zip(vals, masks) if ok and math.isfinite(x)]
    if not active_vals:
        return [0.0] * len(vals)
    anchor = max(active_vals)
    exps = [
        math.exp(x - anchor) if (ok and math.isfinite(x)) else 0.0
        for x, ok in zip(vals, masks)
    ]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        return [0.0] * len(vals)
    return [val / denom if ok else 0.0 for val, ok in zip(exps, masks)]


class SendProbabilityRankerService:
    """Calibrate climber send probabilities and listwise weights with batch invariance."""

    def __init__(self, config: RankerCalibrationConfig | None = None) -> None:
        self._config = config or RankerCalibrationConfig()
        self._cache: dict[str, SendRankBatchResult] = {}
        self._invalidation_events: list[str] = []
        self._feature_version: int = 0
        self._features_hash: str = "unversioned"
        self._feature_invalidation_events: list[dict[str, Any]] = []

    @property
    def config(self) -> RankerCalibrationConfig:
        """Return active calibration configuration."""
        return self._config

    @property
    def cache_size(self) -> int:
        """Return number of cached ranking plans under the current config_hash."""
        return len(self._cache)

    @property
    def invalidation_history(self) -> tuple[str, ...]:
        """Return sequence of config_hash values processed via invalidation broadcasts."""
        return tuple(self._invalidation_events)

    @property
    def feature_version(self) -> int:
        """Return the catalog feature version currently namespacing the score cache."""
        return self._feature_version

    @property
    def features_hash(self) -> str:
        """Return the catalog feature fingerprint currently namespacing the score cache."""
        return self._features_hash

    @property
    def feature_invalidation_history(self) -> tuple[dict[str, Any], ...]:
        """Return ordered route-feature invalidation events."""
        return tuple(self._feature_invalidation_events)

    def invalidate_for_feature_update(
        self,
        feature_version: int,
        features_hash: str,
    ) -> int:
        """Evict all cached score plans immediately after route features change.

        The cache namespace is also keyed by ``feature_version``/``features_hash`` and
        every normalized z-value, so a stale entry can never be served after an update.
        """
        evicted = len(self._cache)
        self._cache.clear()
        self.sync_feature_namespace(feature_version, features_hash)
        self._feature_invalidation_events.append(
            {
                "feature_version": self._feature_version,
                "features_hash": self._features_hash,
                "evicted": evicted,
            }
        )
        return evicted

    def sync_feature_namespace(self, feature_version: int, features_hash: str) -> None:
        """Align the cache namespace with the persisted catalog version without evicting."""
        self._feature_version = int(feature_version)
        self._features_hash = str(features_hash)

    def invalidate_for_config_hash(
        self,
        new_config_hash: str,
        updated_config: RankerCalibrationConfig | None = None,
    ) -> int:
        """Evict cached scoring plans when upstream policy config_hash changes."""
        evicted = len(self._cache)
        self._cache.clear()
        if updated_config is not None:
            self._config = updated_config
        else:
            self._config = RankerCalibrationConfig(
                temperature=self._config.temperature,
                reach_weight=self._config.reach_weight,
                grade_penalty_weight=self._config.grade_penalty_weight,
                incut_weight=self._config.incut_weight,
                spacing_weight=self._config.spacing_weight,
                tilt_weight=self._config.tilt_weight,
                logit_bias=self._config.logit_bias,
                recent_send_penalty=self._config.recent_send_penalty,
                angle_pref_bonus=self._config.angle_pref_bonus,
                config_hash=new_config_hash,
            )
        self._invalidation_events.append(new_config_hash)
        return evicted

    def score_candidate_with_breakdown(
        self,
        candidate: RankCandidateInput,
        cfg: RankerCalibrationConfig | None = None,
    ) -> tuple[float, float, float, str, dict[str, float]]:
        """Score one route and return the auditable additive factor breakdown."""
        active = cfg or self._config
        zero_breakdown = {
            "base_raw_logit": 0.0,
            "logit_bias": 0.0,
            "reach_term": 0.0,
            "spacing_z_term": 0.0,
            "tilt_z_term": 0.0,
            "incut_term": 0.0,
            "crux_density_term": 0.0,
            "angle_preference_bonus": 0.0,
            "recent_send_penalty": 0.0,
            "grade_penalty": 0.0,
            "raw_combined_logit": 0.0,
            "temperature": float(max(1e-4, float(active.temperature))),
            "calibrated_logit": 0.0,
        }
        if not candidate.is_valid or not math.isfinite(float(candidate.raw_logit)):
            return 0.0, 0.0, 0.0, "MASKED_INVALID_CANDIDATE", zero_breakdown

        temp = max(1e-4, float(active.temperature))
        grade_pen = active.grade_penalty_weight * abs(float(candidate.grade_gap))
        reach_term = active.reach_weight * (float(candidate.reach_compatibility) - 1.0)
        incut_term = active.incut_weight * float(candidate.z_incut)
        # Standardized hold spacing and wall tilt enter the completion logit directly,
        # so they move both calibrated send probability and the ranked ordering.
        spacing_term = active.spacing_weight * float(candidate.z_spacing)
        tilt_term = active.tilt_weight * float(candidate.z_tilt)
        pref_term = active.angle_pref_bonus if candidate.is_preferred_angle else 0.0
        repeat_pen = active.recent_send_penalty if candidate.is_recent_send else 0.0
        crux_adj = -0.10 * max(0.0, float(candidate.z_crux_density))
        bias_term = float(active.logit_bias)

        raw_combined = (
            float(candidate.raw_logit)
            + bias_term
            + reach_term
            + spacing_term
            + tilt_term
            + incut_term
            + pref_term
            + crux_adj
            - grade_pen
            - repeat_pen
        )
        calibrated_logit = raw_combined / temp
        send_prob = stable_sigmoid(calibrated_logit)
        # Softplus-like stabilized free energy proxy: log(1 + exp(calibrated_logit))
        if calibrated_logit > 40.0:
            energy_score = calibrated_logit
        elif calibrated_logit < -40.0:
            energy_score = math.exp(calibrated_logit)
        else:
            energy_score = math.log1p(math.exp(calibrated_logit))

        reason = "RECENT_SEND_PENALIZED" if candidate.is_recent_send else "CALIBRATED_ACTIVE"
        breakdown = {
            "base_raw_logit": float(candidate.raw_logit),
            "logit_bias": bias_term,
            "reach_term": reach_term,
            "spacing_z_term": spacing_term,
            "tilt_z_term": tilt_term,
            "incut_term": incut_term,
            "crux_density_term": crux_adj,
            "angle_preference_bonus": pref_term,
            "recent_send_penalty": -repeat_pen,
            "grade_penalty": -grade_pen,
            "raw_combined_logit": raw_combined,
            "temperature": temp,
            "calibrated_logit": calibrated_logit,
        }
        return calibrated_logit, send_prob, energy_score, reason, breakdown

    def score_single_logit(
        self,
        candidate: RankCandidateInput,
        cfg: RankerCalibrationConfig | None = None,
    ) -> tuple[float, float, float, str]:
        """Score a single route deterministically without inspecting any sibling batch items."""
        cal_logit, send_prob, energy_score, reason, _ = (
            self.score_candidate_with_breakdown(candidate, cfg=cfg)
        )
        return cal_logit, send_prob, energy_score, reason

    def rank_candidates(
        self,
        candidates: Iterable[RankCandidateInput],
        cfg: RankerCalibrationConfig | None = None,
        use_cache: bool = True,
    ) -> SendRankBatchResult:
        """Calibrate and sort candidates by send probability while preserving masked batch invariance."""
        active_cfg = cfg or self._config
        items = list(candidates)
        cache_key = self._build_cache_key(
            active_cfg,
            items,
            feature_version=self._feature_version,
            features_hash=self._features_hash,
        )
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return SendRankBatchResult(
                scored_candidates=cached.scored_candidates,
                log_sum_exp=cached.log_sum_exp,
                probability_sum=cached.probability_sum,
                valid_count=cached.valid_count,
                masked_count=cached.masked_count,
                config_hash=cached.config_hash,
                cache_hit=True,
            )

        calibrated_logits: list[float] = []
        send_probs: list[float] = []
        energies: list[float] = []
        reasons: list[str] = []
        valid_mask: list[bool] = []
        breakdowns: list[dict[str, float]] = []

        for item in items:
            cal_logit, s_prob, energy, reason, breakdown = (
                self.score_candidate_with_breakdown(item, cfg=active_cfg)
            )
            is_ok = bool(item.is_valid and math.isfinite(float(item.raw_logit)))
            calibrated_logits.append(cal_logit)
            send_probs.append(s_prob)
            energies.append(energy)
            reasons.append(reason)
            valid_mask.append(is_ok)
            breakdowns.append(breakdown)

        lse = shifted_logsumexp(calibrated_logits, valid_mask=valid_mask)
        softmax_weights = shifted_softmax(calibrated_logits, valid_mask=valid_mask)

        scored: list[ScoredRouteCandidate] = []
        for idx, item in enumerate(items):
            scored.append(
                ScoredRouteCandidate(
                    route_id=item.route_id,
                    wall_angle_type=item.wall_angle_type,
                    raw_logit=float(item.raw_logit) if math.isfinite(float(item.raw_logit)) else 0.0,
                    calibrated_logit=calibrated_logits[idx],
                    send_probability=send_probs[idx],
                    list_softmax_weight=softmax_weights[idx],
                    energy_score=energies[idx],
                    is_valid=valid_mask[idx],
                    rank_reason=reasons[idx],
                    z_spacing=float(item.z_spacing),
                    z_tilt=float(item.z_tilt),
                    factor_contributions=dict(breakdowns[idx]),
                )
            )

        scored.sort(
            key=lambda c: (
                0 if c.is_valid else 1,
                -c.calibrated_logit,
                -c.send_probability,
                c.route_id,
            )
        )
        valid_count = sum(1 for ok in valid_mask if ok)
        masked_count = len(items) - valid_count
        prob_sum = sum(c.list_softmax_weight for c in scored if c.is_valid)

        result = SendRankBatchResult(
            scored_candidates=tuple(scored),
            log_sum_exp=lse,
            probability_sum=prob_sum,
            valid_count=valid_count,
            masked_count=masked_count,
            config_hash=active_cfg.config_hash,
            cache_hit=False,
        )
        if use_cache:
            self._cache[cache_key] = result
        return result

    @staticmethod
    def _build_cache_key(
        cfg: RankerCalibrationConfig,
        items: list[RankCandidateInput],
        feature_version: int = 0,
        features_hash: str = "unversioned",
    ) -> str:
        canonical = [
            (
                item.route_id,
                item.wall_angle_type,
                round(float(item.raw_logit), 8) if math.isfinite(float(item.raw_logit)) else "nan",
                round(float(item.z_spacing), 8),
                round(float(item.z_tilt), 8),
                round(float(item.z_grade_delta), 8),
                round(float(item.z_crux_density), 8),
                round(float(item.z_incut), 8),
                round(float(item.grade_gap), 6),
                round(float(item.reach_compatibility), 6),
                item.is_preferred_angle,
                item.is_recent_send,
                item.is_valid,
            )
            for item in sorted(items, key=lambda c: c.route_id)
        ]
        weight_canonical = {
            "temperature": round(float(cfg.temperature), 8),
            "reach_weight": round(float(cfg.reach_weight), 8),
            "grade_penalty_weight": round(float(cfg.grade_penalty_weight), 8),
            "incut_weight": round(float(cfg.incut_weight), 8),
            "spacing_weight": round(float(cfg.spacing_weight), 8),
            "tilt_weight": round(float(cfg.tilt_weight), 8),
            "logit_bias": round(float(cfg.logit_bias), 8),
            "recent_send_penalty": round(float(cfg.recent_send_penalty), 8),
            "angle_pref_bonus": round(float(cfg.angle_pref_bonus), 8),
        }
        raw = json.dumps(
            {
                "config_hash": cfg.config_hash,
                "feature_version": int(feature_version),
                "features_hash": features_hash,
                "weights": weight_canonical,
                "items": canonical,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
