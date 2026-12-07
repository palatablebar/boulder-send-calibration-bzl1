from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Iterable

from boulder_gym_rank.reset_age_rerank.contracts import (
    FilteredStripRecord,
    ResetAgeRerankConfig,
    ResetAgeRerankItem,
    ResetAgeRerankResult,
    RouteScheduleMeta,
)


def parse_utc_timestamp(raw_ts: str) -> datetime:
    """Parse an ISO-8601 timestamp (Z or explicit offset) into an aware UTC datetime."""
    text = str(raw_ts).strip()
    if not text:
        raise ValueError("Empty timestamp string.")
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class ResetAgeRerankService:
    """Filter boulder routes on half-open [set_at, strip_at) and apply half-life freshness decay."""

    def __init__(self, config: ResetAgeRerankConfig | None = None) -> None:
        self._config = config or ResetAgeRerankConfig()
        self._cache: dict[str, ResetAgeRerankResult] = {}
        self._invalidation_events: list[str] = []

    @property
    def config(self) -> ResetAgeRerankConfig:
        """Return active reset-age rerank configuration."""
        return self._config

    @property
    def cache_size(self) -> int:
        """Return count of cached rerank outputs."""
        return len(self._cache)

    @property
    def invalidation_history(self) -> tuple[str, ...]:
        """Return ordered history of config_hash invalidation broadcasts."""
        return tuple(self._invalidation_events)

    def invalidate_for_config_hash(
        self,
        new_config_hash: str,
        updated_config: ResetAgeRerankConfig | None = None,
    ) -> int:
        """Invalidate cached freshness schedules when upstream policy config_hash changes."""
        evicted = len(self._cache)
        self._cache.clear()
        if updated_config is not None:
            self._config = updated_config
        else:
            self._config = ResetAgeRerankConfig(
                half_life_days=self._config.half_life_days,
                freshness_weight=self._config.freshness_weight,
                config_hash=new_config_hash,
            )
        self._invalidation_events.append(new_config_hash)
        return evicted

    def rerank(
        self,
        routes: Iterable[RouteScheduleMeta],
        query_time_utc: str,
        cfg: ResetAgeRerankConfig | None = None,
        use_cache: bool = True,
    ) -> ResetAgeRerankResult:
        """Apply [set_at, strip_at) filtering and exponential half-life freshness weighting."""
        active_cfg = cfg or self._config
        if active_cfg.half_life_days <= 0.0:
            raise ValueError("half_life_days must be strictly positive.")
        query_dt = parse_utc_timestamp(query_time_utc)
        route_list = list(routes)

        cache_key = self._make_cache_key(active_cfg.config_hash, query_dt.isoformat(), route_list)
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return ResetAgeRerankResult(
                active_items=cached.active_items,
                filtered_records=cached.filtered_records,
                half_life_days=cached.half_life_days,
                freshness_weight=cached.freshness_weight,
                config_hash=cached.config_hash,
                cache_hit=True,
            )

        active_items: list[ResetAgeRerankItem] = []
        filtered: list[FilteredStripRecord] = []

        for meta in route_list:
            status_norm = str(meta.status).strip().lower()
            if status_norm != "active":
                filtered.append(
                    FilteredStripRecord(
                        route_id=meta.route_id,
                        set_at_utc=meta.set_at_utc,
                        strip_at_utc=meta.strip_at_utc,
                        query_time_utc=query_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        reason_code=f"NON_ACTIVE_STATUS_{status_norm.upper()}",
                    )
                )
                continue

            try:
                set_dt = parse_utc_timestamp(meta.set_at_utc)
                strip_dt = parse_utc_timestamp(meta.strip_at_utc)
            except ValueError:
                filtered.append(
                    FilteredStripRecord(
                        route_id=meta.route_id,
                        set_at_utc=meta.set_at_utc,
                        strip_at_utc=meta.strip_at_utc,
                        query_time_utc=query_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        reason_code="MALFORMED_RESET_WINDOW",
                    )
                )
                continue

            if strip_dt <= set_dt:
                filtered.append(
                    FilteredStripRecord(
                        route_id=meta.route_id,
                        set_at_utc=meta.set_at_utc,
                        strip_at_utc=meta.strip_at_utc,
                        query_time_utc=query_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        reason_code="INVALID_RESET_WINDOW",
                    )
                )
                continue

            if query_dt < set_dt:
                filtered.append(
                    FilteredStripRecord(
                        route_id=meta.route_id,
                        set_at_utc=meta.set_at_utc,
                        strip_at_utc=meta.strip_at_utc,
                        query_time_utc=query_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        reason_code="ROUTE_NOT_SET_YET",
                    )
                )
                continue

            # Half-open upper boundary: t == strip_at is excluded immediately on strip day.
            if query_dt >= strip_dt:
                reason = (
                    "ROUTE_STRIPPED_AT_BOUNDARY"
                    if query_dt == strip_dt
                    else "ROUTE_PAST_STRIP_WINDOW"
                )
                filtered.append(
                    FilteredStripRecord(
                        route_id=meta.route_id,
                        set_at_utc=meta.set_at_utc,
                        strip_at_utc=meta.strip_at_utc,
                        query_time_utc=query_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        reason_code=reason,
                    )
                )
                continue

            age_days = max(0.0, (query_dt - set_dt).total_seconds() / 86400.0)
            decay = 0.5 ** (age_days / float(active_cfg.half_life_days))
            freshness_bonus = float(active_cfg.freshness_weight) * decay
            adjusted = float(meta.base_score) * (1.0 + freshness_bonus)
            win_status = "FRESH_SET_START" if age_days == 0.0 else "ACTIVE_WINDOW"

            active_items.append(
                ResetAgeRerankItem(
                    route_id=meta.route_id,
                    base_score=float(meta.base_score),
                    age_days=round(age_days, 6),
                    decay_multiplier=round(decay, 8),
                    freshness_bonus=round(freshness_bonus, 8),
                    adjusted_score=adjusted,
                    window_status=win_status,
                )
            )

        active_items.sort(key=lambda item: (-item.adjusted_score, item.route_id))

        result = ResetAgeRerankResult(
            active_items=tuple(active_items),
            filtered_records=tuple(filtered),
            half_life_days=float(active_cfg.half_life_days),
            freshness_weight=float(active_cfg.freshness_weight),
            config_hash=active_cfg.config_hash,
            cache_hit=False,
        )
        if use_cache:
            self._cache[cache_key] = result
        return result

    @staticmethod
    def _make_cache_key(
        config_hash: str,
        query_iso: str,
        routes: list[RouteScheduleMeta],
    ) -> str:
        serialized = [
            (r.route_id, round(float(r.base_score), 8), r.set_at_utc, r.strip_at_utc, r.status)
            for r in sorted(routes, key=lambda x: x.route_id)
        ]
        raw = json.dumps(
            {"config_hash": config_hash, "query": query_iso, "routes": serialized},
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
