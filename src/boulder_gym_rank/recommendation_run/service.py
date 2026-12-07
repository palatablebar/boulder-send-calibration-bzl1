"""Recommendation batch lifecycle service: idempotent batch headers, member slots,
append-only original anomalies, and retry event recording."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from boulder_gym_rank.recommendation_run.contracts import (
    BATCH_STATUS_COMPLETED,
    BATCH_STATUS_PARTIAL,
    BATCH_STATUS_RECORDED,
    BatchAnomalyRecord,
    BatchMemberOutcome,
    RecommendationBatchRecord,
    RecommendationBatchView,
    RetryEventRecord,
)
from boulder_gym_rank.sqlite_vault import SqliteWalVault, utc_now_iso


def hash_request_payload(payload: Any) -> str:
    """Stable short hash of a request payload list/object for retry correlation."""
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class RecommendationRunService:
    """Coordinate recommendation batch persistence and batch-to-single retry traceability."""

    def __init__(self, vault: SqliteWalVault) -> None:
        self._vault = vault

    # ------------------------------------------------------------------
    # Batch headers
    # ------------------------------------------------------------------

    def start_batch(
        self,
        recommendation_id: str,
        payloads: Sequence[dict[str, Any]] | Any,
        processed_count: int,
    ) -> tuple[RecommendationBatchRecord, bool]:
        """Create the batch header. Returns ``(record, created)``; replay is idempotent."""
        payloads_hash = hash_request_payload(payloads)
        existing = self._vault.get_recommendation_batch_row(str(recommendation_id))
        if existing is not None:
            return self._to_batch_record(existing), False
        row = self._vault.insert_recommendation_batch(
            recommendation_id=str(recommendation_id),
            payloads_hash=payloads_hash,
            processed_count=int(processed_count),
            status=BATCH_STATUS_RECORDED,
        )
        return self._to_batch_record(row), True

    def complete_batch(
        self,
        recommendation_id: str,
        accepted_count: int,
        quarantined_count: int,
        error_count: int = 0,
    ) -> RecommendationBatchRecord:
        """Finalize counters and choose COMPLETED vs PARTIAL status."""
        if quarantined_count > 0 or error_count > 0:
            status = BATCH_STATUS_PARTIAL
        else:
            status = BATCH_STATUS_COMPLETED
        self._vault.update_recommendation_batch_counts(
            recommendation_id,
            accepted_count=accepted_count,
            quarantined_count=quarantined_count,
            status=status,
        )
        row = self._vault.get_recommendation_batch_row(recommendation_id)
        if row is None:  # pragma: no cover - defensive
            raise LookupError(f"Recommendation batch {recommendation_id!r} missing after completion.")
        return self._to_batch_record(row)

    def get_batch(self, recommendation_id: str) -> RecommendationBatchView | None:
        """Load the full queryable batch view with anomalies and retry history."""
        row = self._vault.get_recommendation_batch_row(recommendation_id)
        if row is None:
            return None
        members = tuple(
            BatchMemberOutcome(
                recommendation_id=str(m["recommendation_id"]),
                row_index=int(m["row_index"]),
                member_id=str(m["member_id"]),
                status=str(m["status"]),
                reason_code=str(m.get("reason_code", "")),
                audit_id=str(m.get("audit_id", "")),
                retry_count=int(m.get("retry_count", 0)),
                created_at_utc=str(m.get("created_at_utc", "")),
                updated_at_utc=str(m.get("updated_at_utc", "")),
            )
            for m in self._vault.fetch_batch_members(recommendation_id)
        )
        anomalies = tuple(
            BatchAnomalyRecord(
                recommendation_id=str(a["recommendation_id"]),
                member_id=str(a.get("member_id", "")),
                reason_code=str(a["reason_code"]),
                field_name=str(a.get("field_name", "")),
                raw_value=str(a.get("raw_value", "")),
                severity=str(a.get("severity", "")),
                detail=str(a.get("detail", "")),
                row_index=int(a.get("row_index", -1)),
                recorded_at_utc=str(a.get("recorded_at_utc", "")),
            )
            for a in self._vault.fetch_batch_anomalies(recommendation_id)
        )
        retry_events = tuple(
            RetryEventRecord(
                recommendation_id=str(e["recommendation_id"]),
                member_id=str(e["member_id"]),
                retry_attempt=int(e["retry_attempt"]),
                outcome=str(e["outcome"]),
                audit_id=str(e.get("audit_id", "")),
                ledger_deduplicated=bool(e.get("ledger_deduplicated")),
                reason_code=str(e.get("reason_code", "")),
                request_hash=str(e.get("request_hash", "")),
                recorded_at_utc=str(e.get("recorded_at_utc", "")),
            )
            for e in self._vault.fetch_retry_events(recommendation_id)
        )
        audit_entries = tuple(
            self._normalize_audit_summary(a)
            for a in self._vault.fetch_audit_entries_by_recommendation(recommendation_id)
        )
        return RecommendationBatchView(
            batch=self._to_batch_record(row),
            members=members,
            anomalies=anomalies,
            retry_events=retry_events,
            audit_entries=audit_entries,
        )

    def list_batches(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent batch headers as plain dictionaries."""
        return [self._to_batch_record(row).__dict__ for row in self._vault.list_recommendation_batch_rows(limit=limit)]

    # ------------------------------------------------------------------
    # Member slots & anomalies
    # ------------------------------------------------------------------

    def record_member(
        self,
        recommendation_id: str,
        row_index: int,
        member_id: str,
        status: str,
        reason_code: str = "",
        audit_id: str = "",
    ) -> None:
        """Upsert one batch member outcome slot."""
        self._vault.upsert_batch_member(
            {
                "recommendation_id": recommendation_id,
                "row_index": int(row_index),
                "member_id": str(member_id),
                "status": status,
                "reason_code": reason_code,
                "audit_id": audit_id,
            }
        )

    def append_anomalies(
        self,
        recommendation_id: str,
        anomalies: Sequence[Any],
        row_index_by_member: dict[str, int] | None = None,
    ) -> int:
        """Append structured anomalies (dataclasses or dicts) to the original batch log."""
        records: list[dict[str, Any]] = []
        for anomaly in anomalies:
            data = anomaly if isinstance(anomaly, dict) else getattr(anomaly, "__dict__", {})
            member_id = str(data.get("member_id", ""))
            row_index = int(data.get("row_index", -1))
            if row_index < 0 and row_index_by_member:
                row_index = int(row_index_by_member.get(member_id, -1))
            records.append(
                {
                    "member_id": member_id,
                    "row_index": row_index,
                    "field_name": str(data.get("field_name", "")),
                    "raw_value": str(data.get("raw_value", "")),
                    "reason_code": str(data["reason_code"]),
                    "severity": str(data.get("severity", "")),
                    "detail": str(data.get("detail", "")),
                }
            )
        self._vault.insert_batch_anomalies(recommendation_id, records)
        return len(records)

    def find_member_slot(self, recommendation_id: str, member_id: str) -> dict[str, Any] | None:
        """Look up the original batch slot for a member targeted by a retry."""
        return self._vault.find_batch_member(recommendation_id, str(member_id))

    # ------------------------------------------------------------------
    # Retries
    # ------------------------------------------------------------------

    def record_retry(
        self,
        recommendation_id: str,
        member_id: str,
        *,
        outcome: str,
        audit_id: str = "",
        ledger_deduplicated: bool = False,
        reason_code: str = "",
        request_payload: Any = None,
        member_status: str | None = None,
    ) -> int:
        """Persist a retry event and advance the member slot retry counter.

        Returns the new retry attempt number.
        """
        request_hash = hash_request_payload(request_payload) if request_payload is not None else ""
        if member_status is not None:
            attempt = self._vault.record_batch_retry_result(
                recommendation_id,
                member_id,
                status=member_status,
                audit_id=audit_id,
            )
        else:
            slot = self._vault.find_batch_member(recommendation_id, member_id)
            attempt = int(slot["retry_count"]) + 1 if slot is not None else 1
        self._vault.insert_retry_event(
            {
                "recommendation_id": recommendation_id,
                "member_id": member_id,
                "retry_attempt": attempt,
                "outcome": outcome,
                "audit_id": audit_id,
                "ledger_deduplicated": bool(ledger_deduplicated),
                "reason_code": reason_code,
                "request_hash": request_hash,
                "recorded_at_utc": utc_now_iso(),
            }
        )
        return attempt

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_batch_record(row: dict[str, Any]) -> RecommendationBatchRecord:
        return RecommendationBatchRecord(
            recommendation_id=str(row["recommendation_id"]),
            status=str(row["status"]),
            payloads_hash=str(row.get("payloads_hash", "")),
            processed_count=int(row["processed_count"]),
            accepted_count=int(row["accepted_count"]),
            quarantined_count=int(row["quarantined_count"]),
            created_at_utc=str(row["created_at_utc"]),
            updated_at_utc=str(row["updated_at_utc"]),
        )

    @staticmethod
    def _normalize_audit_summary(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "audit_id": row.get("audit_id"),
            "member_id": row.get("member_id"),
            "run_kind": row.get("run_kind"),
            "idempotency_key": row.get("idempotency_key"),
            "created_at_utc": row.get("created_at_utc"),
            "final_route_ids": row.get("final_route_ids"),
        }
