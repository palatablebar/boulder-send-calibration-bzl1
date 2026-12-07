"""Recommendation batch lifecycle, append-only anomaly retention, and single retry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

BATCH_STATUS_RECORDED = "RECORDED"
BATCH_STATUS_COMPLETED = "COMPLETED"
BATCH_STATUS_PARTIAL = "PARTIAL"
BATCH_STATUS_FAILED = "FAILED"

MEMBER_STATUS_ACCEPTED = "ACCEPTED"
MEMBER_STATUS_QUARANTINED = "QUARANTINED"
MEMBER_STATUS_ERROR = "ERROR"
MEMBER_STATUS_RETRIED_ACCEPTED = "RETRIED_ACCEPTED"
MEMBER_STATUS_RETRY_DEDUPLICATED = "RETRY_DEDUPLICATED"
MEMBER_STATUS_RETRY_QUARANTINED = "RETRY_QUARANTINED"

RETRY_OUTCOME_ACCEPTED = "ACCEPTED"
RETRY_OUTCOME_QUARANTINED = "QUARANTINED"
RETRY_OUTCOME_ERROR = "ERROR"


@dataclass(frozen=True)
class RecommendationBatchRecord:
    """Header row for one logical recommendation request (batch or batch+retries)."""

    recommendation_id: str
    status: str
    payloads_hash: str
    processed_count: int
    accepted_count: int
    quarantined_count: int
    created_at_utc: str
    updated_at_utc: str


@dataclass(frozen=True)
class BatchMemberOutcome:
    """Per-member slot inside a recommendation batch."""

    recommendation_id: str
    row_index: int
    member_id: str
    status: str
    reason_code: str = ""
    audit_id: str = ""
    retry_count: int = 0
    created_at_utc: str = ""
    updated_at_utc: str = ""


@dataclass(frozen=True)
class BatchAnomalyRecord:
    """Append-only original batch anomaly; survives later successful retries."""

    recommendation_id: str
    member_id: str
    reason_code: str
    field_name: str = ""
    raw_value: str = ""
    severity: str = ""
    detail: str = ""
    row_index: int = -1
    recorded_at_utc: str = ""


@dataclass(frozen=True)
class RetryEventRecord:
    """One batch-to-single-person retry attempt and its ledger effect."""

    recommendation_id: str
    member_id: str
    retry_attempt: int
    outcome: str
    audit_id: str = ""
    ledger_deduplicated: bool = False
    reason_code: str = ""
    request_hash: str = ""
    recorded_at_utc: str = ""


@dataclass(frozen=True)
class RecommendationBatchView:
    """Full queryable view of a recommendation: header, members, original anomalies, retries."""

    batch: RecommendationBatchRecord
    members: tuple[BatchMemberOutcome, ...] = ()
    anomalies: tuple[BatchAnomalyRecord, ...] = ()
    retry_events: tuple[RetryEventRecord, ...] = ()
    audit_entries: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the view for JSON APIs and engine responses."""
        return {
            "recommendation_id": self.batch.recommendation_id,
            "status": self.batch.status,
            "payloads_hash": self.batch.payloads_hash,
            "processed_count": self.batch.processed_count,
            "accepted_count": self.batch.accepted_count,
            "quarantined_count": self.batch.quarantined_count,
            "created_at_utc": self.batch.created_at_utc,
            "updated_at_utc": self.batch.updated_at_utc,
            "members": [
                {
                    "row_index": m.row_index,
                    "member_id": m.member_id,
                    "status": m.status,
                    "reason_code": m.reason_code,
                    "audit_id": m.audit_id,
                    "retry_count": m.retry_count,
                    "updated_at_utc": m.updated_at_utc,
                }
                for m in self.members
            ],
            "original_anomalies": [
                {
                    "member_id": a.member_id,
                    "row_index": a.row_index,
                    "field_name": a.field_name,
                    "raw_value": a.raw_value,
                    "reason_code": a.reason_code,
                    "severity": a.severity,
                    "detail": a.detail,
                    "recorded_at_utc": a.recorded_at_utc,
                }
                for a in self.anomalies
            ],
            "retry_events": [
                {
                    "member_id": e.member_id,
                    "retry_attempt": e.retry_attempt,
                    "outcome": e.outcome,
                    "audit_id": e.audit_id,
                    "ledger_deduplicated": e.ledger_deduplicated,
                    "reason_code": e.reason_code,
                    "request_hash": e.request_hash,
                    "recorded_at_utc": e.recorded_at_utc,
                }
                for e in self.retry_events
            ],
            "audit_entries": list(self.audit_entries),
        }
