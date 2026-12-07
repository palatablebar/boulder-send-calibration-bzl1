from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any, Iterable

from boulder_gym_rank.climber_ctx_prep.contracts import (
    DEFAULT_TOP_K,
    DEFAULT_WINGSPAN_CM,
    MAX_TOP_K,
    MAX_V_GRADE,
    MAX_WINGSPAN_CM,
    MIN_V_GRADE,
    MIN_WINGSPAN_CM,
    SENTINEL_VALUES,
    VALID_WALL_ANGLES,
    ClimberPrepResult,
    ClimberRequest,
    IsolatedClimberAnomaly,
    SanitizedClimberContext,
)

_V_GRADE_PATTERN = re.compile(r"^\s*v\s*(-?\d+)\s*[+-]?\s*$", re.IGNORECASE)
_V_RANGE_PATTERN = re.compile(r"^\s*v?\s*(\d+)\s*[-/]\s*v?\s*(\d+)\s*$", re.IGNORECASE)


def _is_sentinel(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return True
    if isinstance(value, str):
        return value.strip().lower() in SENTINEL_VALUES
    return False


def _parse_float(value: Any) -> float | None:
    if _is_sentinel(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if cleaned.endswith("cm"):
            cleaned = cleaned[:-2].strip()
        try:
            num = float(cleaned)
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    return None


def _parse_v_grade(value: Any) -> tuple[int | None, str | None]:
    if _is_sentinel(value):
        return None, "SENTINEL_V_GRADE"
    if isinstance(value, bool):
        return None, "INVALID_V_GRADE_TYPE"
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return None, "NON_FINITE_V_GRADE"
        grade = int(round(float(value)))
        return grade, None
    if isinstance(value, str):
        raw = value.strip()
        if raw.upper() == "VB":
            return 0, None
        m_single = _V_GRADE_PATTERN.match(raw)
        if m_single:
            return int(m_single.group(1)), None
        m_range = _V_RANGE_PATTERN.match(raw)
        if m_range:
            low, high = int(m_range.group(1)), int(m_range.group(2))
            return (low + high) // 2, None
        try:
            return int(round(float(raw))), None
        except ValueError:
            return None, "MALFORMED_V_GRADE"
    return None, "UNSUPPORTED_V_GRADE"


def _normalize_utc_iso(raw_ts: Any) -> str | None:
    if _is_sentinel(raw_ts):
        return None
    text = str(raw_ts).strip()
    if not text:
        return None
    candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


class ClimberContextPrepService:
    """Validate, sanitize, and isolate anomalies in incoming climber ranking requests."""

    def __init__(
        self,
        default_query_time_utc: str = "2026-12-06T08:00:00Z",
        strict_wingspan_quarantine: bool = False,
    ) -> None:
        normalized_default = _normalize_utc_iso(default_query_time_utc)
        if normalized_default is None:
            raise ValueError(f"Invalid default_query_time_utc: {default_query_time_utc!r}")
        self.default_query_time_utc = normalized_default
        self.strict_wingspan_quarantine = strict_wingspan_quarantine

    def prepare_batch(
        self,
        requests: Iterable[ClimberRequest | dict[str, Any]],
    ) -> ClimberPrepResult:
        """Process a batch of climber requests, isolating invalid records or corrupted fields."""
        contexts: list[SanitizedClimberContext] = []
        anomalies: list[IsolatedClimberAnomaly] = []
        quarantined_ids: list[str] = []
        processed = 0

        for idx, raw_item in enumerate(requests):
            processed += 1
            req = self._coerce_request(raw_item)
            ctx, item_anomalies, is_quarantined = self.prepare_one(req, row_index=idx)
            anomalies.extend(item_anomalies)
            if is_quarantined or ctx is None:
                q_id = (
                    ctx.member_id
                    if ctx is not None
                    else (item_anomalies[-1].member_id if item_anomalies else f"ROW-{idx}")
                )
                quarantined_ids.append(q_id)
            else:
                contexts.append(ctx)

        return ClimberPrepResult(
            contexts=tuple(contexts),
            isolated_anomalies=tuple(anomalies),
            quarantined_member_ids=tuple(quarantined_ids),
            processed_count=processed,
            accepted_count=len(contexts),
            quarantined_count=len(quarantined_ids),
            warning_count=sum(len(c.warnings) for c in contexts),
            metadata={"default_query_time_utc": self.default_query_time_utc},
        )

    def prepare_one(
        self,
        request: ClimberRequest | dict[str, Any],
        row_index: int = 0,
    ) -> tuple[SanitizedClimberContext | None, list[IsolatedClimberAnomaly], bool]:
        """Sanitize a single climber request and emit structured anomaly diagnostics."""
        req = self._coerce_request(request)
        anomalies: list[IsolatedClimberAnomaly] = []
        warnings: list[str] = []

        member_id = "" if _is_sentinel(req.member_id) else str(req.member_id).strip()
        if not member_id:
            anomalies.append(
                IsolatedClimberAnomaly(
                    member_id=f"ROW-{row_index}",
                    field_name="member_id",
                    raw_value=repr(req.member_id),
                    reason_code="EMPTY_MEMBER_ID",
                    severity="QUARANTINE",
                    detail="Missing or sentinel member_id cannot be routed to climber profile.",
                )
            )
            return None, anomalies, True

        # Timestamp normalization
        if _is_sentinel(req.query_time_utc):
            query_time_utc = self.default_query_time_utc
            warnings.append("FALLBACK_DEFAULT_QUERY_TIME")
        else:
            parsed_ts = _normalize_utc_iso(req.query_time_utc)
            if parsed_ts is None:
                anomalies.append(
                    IsolatedClimberAnomaly(
                        member_id=member_id,
                        field_name="query_time_utc",
                        raw_value=str(req.query_time_utc),
                        reason_code="MALFORMED_TIMESTAMP",
                        severity="QUARANTINE",
                        detail="Unparseable ISO-8601 query timestamp.",
                    )
                )
                return None, anomalies, True
            query_time_utc = parsed_ts

        # Wingspan validation & safe fallback
        wingspan_val = _parse_float(req.wingspan_cm)
        if wingspan_val is None:
            wingspan_cm = DEFAULT_WINGSPAN_CM
            warnings.append("WINGSPAN_SENTINEL_FALLBACK")
            anomalies.append(
                IsolatedClimberAnomaly(
                    member_id=member_id,
                    field_name="wingspan_cm",
                    raw_value=str(req.wingspan_cm),
                    reason_code="MISSING_WINGSPAN_FALLBACK",
                    severity="WARN",
                    detail=f"Replaced sentinel wingspan with default {DEFAULT_WINGSPAN_CM} cm.",
                )
            )
        elif wingspan_val < MIN_WINGSPAN_CM or wingspan_val > MAX_WINGSPAN_CM:
            anomalies.append(
                IsolatedClimberAnomaly(
                    member_id=member_id,
                    field_name="wingspan_cm",
                    raw_value=str(req.wingspan_cm),
                    reason_code="INVALID_WINGSPAN",
                    severity="QUARANTINE" if self.strict_wingspan_quarantine else "WARN",
                    detail=f"Wingspan {wingspan_val} outside [{MIN_WINGSPAN_CM}, {MAX_WINGSPAN_CM}] cm.",
                )
            )
            if self.strict_wingspan_quarantine:
                return None, anomalies, True
            wingspan_cm = max(MIN_WINGSPAN_CM, min(MAX_WINGSPAN_CM, wingspan_val))
            warnings.append("WINGSPAN_CLAMPED")
        else:
            wingspan_cm = wingspan_val

        ape_val = _parse_float(req.ape_index_cm)
        if ape_val is None:
            ape_index_cm = 0.0
            warnings.append("APE_INDEX_FALLBACK")
        else:
            ape_index_cm = max(-25.0, min(25.0, ape_val))

        # V-grade validation
        max_v, max_err = _parse_v_grade(req.max_v_grade)
        if max_v is None or max_v < MIN_V_GRADE or max_v > MAX_V_GRADE:
            anomalies.append(
                IsolatedClimberAnomaly(
                    member_id=member_id,
                    field_name="max_v_grade",
                    raw_value=str(req.max_v_grade),
                    reason_code=max_err or "OUT_OF_RANGE_V_GRADE",
                    severity="QUARANTINE",
                    detail=f"max_v_grade={req.max_v_grade!r} outside V{MIN_V_GRADE}..V{MAX_V_GRADE}.",
                )
            )
            return None, anomalies, True

        flash_v, flash_err = _parse_v_grade(req.flash_v_grade)
        if flash_v is None:
            flash_v = max(MIN_V_GRADE, max_v - 1)
            warnings.append("FLASH_GRADE_DERIVED")
            if flash_err:
                anomalies.append(
                    IsolatedClimberAnomaly(
                        member_id=member_id,
                        field_name="flash_v_grade",
                        raw_value=str(req.flash_v_grade),
                        reason_code=flash_err,
                        severity="WARN",
                        detail="Derived flash grade from max_v_grade - 1.",
                    )
                )
        elif flash_v < MIN_V_GRADE or flash_v > max_v:
            flash_v = max(MIN_V_GRADE, min(max_v, flash_v))
            warnings.append("FLASH_GRADE_CLAMPED")

        fatigue_val = _parse_float(req.session_fatigue_ratio)
        if fatigue_val is None:
            fatigue_ratio = 0.0
        elif fatigue_val < 0.0 or fatigue_val > 1.0:
            anomalies.append(
                IsolatedClimberAnomaly(
                    member_id=member_id,
                    field_name="session_fatigue_ratio",
                    raw_value=str(req.session_fatigue_ratio),
                    reason_code="OUT_OF_RANGE_FATIGUE",
                    severity="WARN",
                    detail="Clamped session_fatigue_ratio into [0.0, 1.0].",
                )
            )
            fatigue_ratio = max(0.0, min(1.0, fatigue_val))
            warnings.append("FATIGUE_CLAMPED")
        else:
            fatigue_ratio = fatigue_val

        # Preferred angles deduplicated preserving normalized order
        clean_angles: list[str] = []
        for ang in req.preferred_angles or ():
            if _is_sentinel(ang):
                continue
            token = str(ang).strip().lower()
            if token in VALID_WALL_ANGLES:
                if token not in clean_angles:
                    clean_angles.append(token)
            else:
                anomalies.append(
                    IsolatedClimberAnomaly(
                        member_id=member_id,
                        field_name="preferred_angles",
                        raw_value=str(ang),
                        reason_code="UNKNOWN_WALL_ANGLE",
                        severity="WARN",
                        detail=f"Ignored unsupported wall angle preference {token!r}.",
                    )
                )

        recent_sends, bad_hist = self._clean_id_collection(req.recent_sends)
        if bad_hist:
            anomalies.append(
                IsolatedClimberAnomaly(
                    member_id=member_id,
                    field_name="recent_sends",
                    raw_value=str(bad_hist[:3]),
                    reason_code="CORRUPT_HISTORY_ITEM",
                    severity="WARN",
                    detail=f"Dropped {len(bad_hist)} empty/sentinel recent_sends entries.",
                )
            )
        excluded_ids, _ = self._clean_id_collection(req.excluded_route_ids)

        top_k_val = _parse_float(req.top_k)
        if top_k_val is None or top_k_val < 1:
            top_k = DEFAULT_TOP_K
            warnings.append("TOP_K_FALLBACK")
        else:
            top_k = max(1, min(MAX_TOP_K, int(round(top_k_val))))

        reach_ratio = round((wingspan_cm + 0.35 * ape_index_cm) / DEFAULT_WINGSPAN_CM, 6)
        stamina_factor = round(max(0.25, 1.0 - 0.55 * fatigue_ratio), 6)
        target_min_v = max(MIN_V_GRADE, flash_v - 1)
        target_max_v = min(MAX_V_GRADE, max_v + 2)

        context = SanitizedClimberContext(
            member_id=member_id,
            wingspan_cm=round(wingspan_cm, 3),
            ape_index_cm=round(ape_index_cm, 3),
            reach_ratio=reach_ratio,
            max_v_grade=max_v,
            flash_v_grade=flash_v,
            target_min_v=target_min_v,
            target_max_v=target_max_v,
            stamina_factor=stamina_factor,
            preferred_angles=tuple(clean_angles),
            recent_send_ids=frozenset(recent_sends),
            excluded_route_ids=frozenset(excluded_ids),
            query_time_utc=query_time_utc,
            top_k=top_k,
            warnings=tuple(warnings),
        )
        return context, anomalies, False

    @staticmethod
    def row_member_token(raw_item: ClimberRequest | dict[str, Any], row_index: int) -> str:
        """Return the member id token used for a batch row, matching quarantine ``ROW-n`` ids."""
        if isinstance(raw_item, ClimberRequest):
            raw_member = raw_item.member_id
        elif isinstance(raw_item, dict):
            raw_member = raw_item.get("member_id")
        else:
            raw_member = None
        if _is_sentinel(raw_member):
            return f"ROW-{row_index}"
        return str(raw_member).strip()

    @staticmethod
    def _clean_id_collection(raw_items: Any) -> tuple[list[str], list[str]]:
        if not raw_items:
            return [], []
        clean: list[str] = []
        bad: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            if _is_sentinel(item):
                bad.append(repr(item))
                continue
            token = str(item).strip()
            if token not in seen:
                seen.add(token)
                clean.append(token)
        return clean, bad

    @staticmethod
    def _coerce_request(raw_item: ClimberRequest | dict[str, Any]) -> ClimberRequest:
        if isinstance(raw_item, ClimberRequest):
            return raw_item
        if not isinstance(raw_item, dict):
            raise TypeError(f"Expected ClimberRequest or dict, got {type(raw_item).__name__}")
        return ClimberRequest(
            member_id=raw_item.get("member_id"),
            wingspan_cm=raw_item.get("wingspan_cm", DEFAULT_WINGSPAN_CM),
            ape_index_cm=raw_item.get("ape_index_cm", 0.0),
            max_v_grade=raw_item.get("max_v_grade", 3),
            flash_v_grade=raw_item.get("flash_v_grade", 2),
            session_fatigue_ratio=raw_item.get("session_fatigue_ratio", 0.0),
            preferred_angles=tuple(raw_item.get("preferred_angles") or ()),
            recent_sends=tuple(raw_item.get("recent_sends") or ()),
            excluded_route_ids=tuple(raw_item.get("excluded_route_ids") or ()),
            query_time_utc=raw_item.get("query_time_utc", ""),
            top_k=raw_item.get("top_k", DEFAULT_TOP_K),
        )
