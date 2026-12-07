from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from boulder_gym_rank.boulder_rank_log.contracts import (
    AtomicExportReceipt,
    AuditLedgerSummary,
    RankAuditEntry,
    StripInterceptRecord,
)
from boulder_gym_rank.sqlite_vault import SqliteWalVault, utc_now_iso


class BoulderRankLogService:
    """Persist ranking runs and strip interceptions with config-hashed cache and atomic export."""

    def __init__(self, vault: SqliteWalVault, active_config_hash: str = "default-cfg") -> None:
        self._vault = vault
        self._active_config_hash = active_config_hash
        self._summary_cache: dict[str, AuditLedgerSummary] = {}
        self._invalidation_events: list[str] = []

    @property
    def active_config_hash(self) -> str:
        """Return currently tracked upstream policy config_hash."""
        return self._active_config_hash

    @property
    def cache_size(self) -> int:
        """Return count of cached ledger summaries."""
        return len(self._summary_cache)

    @property
    def invalidation_history(self) -> tuple[str, ...]:
        """Return ordered history of config_hash invalidation events."""
        return tuple(self._invalidation_events)

    def invalidate_for_config_hash(self, new_config_hash: str) -> int:
        """Clear cached ledger summaries when upstream policy config_hash changes."""
        evicted = len(self._summary_cache)
        self._summary_cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_events.append(new_config_hash)
        return evicted

    def record_ranking_run(
        self,
        member_id: str,
        policy_version: int,
        config_hash: str,
        candidate_count: int,
        active_count: int,
        final_route_ids: Iterable[str],
        angle_counts: dict[str, int],
        intercepts: Iterable[StripInterceptRecord] = (),
        isolated_climber_count: int = 0,
        audit_id: str | None = None,
        recommendation_id: str | None = None,
        run_kind: str = "SINGLE",
        idempotency_key: str | None = None,
    ) -> RankAuditEntry:
        """Write a ranking audit entry and its strip interceptions atomically into SQLite WAL.

        When ``idempotency_key`` already has a ledger row (e.g. a batch member retried
        one-to-one), the original accounting row is returned unchanged and no second row or
        intercept set is written, so a batch-to-single retry never double-counts.
        """
        intercept_list = list(intercepts)
        route_tuple = tuple(str(r) for r in final_route_ids)
        clean_angles = {str(k): int(v) for k, v in angle_counts.items()}

        if idempotency_key:
            existing_row = self._vault.fetch_audit_by_idempotency_key(str(idempotency_key))
            if existing_row is not None:
                parsed_row = SqliteWalVault._parse_audit_row(existing_row)
                self._summary_cache.clear()
                return self._entry_from_row(parsed_row, deduplicated=True)

        entry_id = audit_id or f"AUD-{uuid.uuid4().hex[:12].upper()}"
        created_at = utc_now_iso()

        payload = {
            "audit_id": entry_id,
            "member_id": member_id,
            "policy_version": int(policy_version),
            "config_hash": config_hash,
            "candidate_count": int(candidate_count),
            "active_count": int(active_count),
            "filtered_strip_count": len(intercept_list),
            "isolated_climber_count": int(isolated_climber_count),
            "final_route_ids": list(route_tuple),
            "angle_counts": clean_angles,
            "created_at_utc": created_at,
            "recommendation_id": recommendation_id,
            "run_kind": str(run_kind or "SINGLE"),
            "idempotency_key": idempotency_key,
        }
        intercept_dicts = [
            {
                "route_id": rec.route_id,
                "reason_code": rec.reason_code,
                "set_at_utc": rec.set_at_utc,
                "strip_at_utc": rec.strip_at_utc,
                "query_time_utc": rec.query_time_utc,
            }
            for rec in intercept_list
        ]
        self._vault.insert_audit_entry(payload, intercept_dicts)
        # Invalidate local summary cache after new write.
        self._summary_cache.clear()

        return RankAuditEntry(
            audit_id=entry_id,
            member_id=member_id,
            policy_version=int(policy_version),
            config_hash=config_hash,
            candidate_count=int(candidate_count),
            active_count=int(active_count),
            filtered_strip_count=len(intercept_list),
            isolated_climber_count=int(isolated_climber_count),
            final_route_ids=route_tuple,
            angle_counts=clean_angles,
            created_at_utc=created_at,
            recommendation_id=recommendation_id,
            run_kind=str(run_kind or "SINGLE"),
            idempotency_key=idempotency_key,
            deduplicated=False,
        )

    @staticmethod
    def _entry_from_row(row: dict[str, Any], deduplicated: bool = False) -> RankAuditEntry:
        return RankAuditEntry(
            audit_id=str(row["audit_id"]),
            member_id=str(row["member_id"]),
            policy_version=int(row["policy_version"]),
            config_hash=str(row["config_hash"]),
            candidate_count=int(row["candidate_count"]),
            active_count=int(row["active_count"]),
            filtered_strip_count=int(row["filtered_strip_count"]),
            isolated_climber_count=int(row["isolated_climber_count"]),
            final_route_ids=tuple(row["final_route_ids"]),
            angle_counts=dict(row["angle_counts"]),
            created_at_utc=str(row["created_at_utc"]),
            recommendation_id=row.get("recommendation_id"),
            run_kind=str(row.get("run_kind") or "SINGLE"),
            idempotency_key=row.get("idempotency_key"),
            deduplicated=deduplicated,
        )

    def list_entries(self, limit: int = 100) -> list[RankAuditEntry]:
        """Load recent persisted ranking audit entries."""
        rows = self._vault.fetch_audit_entries(limit=limit)
        return [self._entry_from_row(row) for row in rows]

    def list_entries_by_recommendation(
        self, recommendation_id: str, limit: int = 200
    ) -> list[RankAuditEntry]:
        """Load ledger entries belonging to one recommendation batch/retry."""
        rows = self._vault.fetch_audit_entries_by_recommendation(
            recommendation_id, limit=limit
        )
        return [self._entry_from_row(row) for row in rows]

    def list_intercepts(self, limit: int = 200) -> list[StripInterceptRecord]:
        """Load recent persisted route strip/window interception records."""
        rows = self._vault.fetch_intercept_entries(limit=limit)
        return [
            StripInterceptRecord(
                route_id=str(row["route_id"]),
                reason_code=str(row["reason_code"]),
                set_at_utc=str(row["set_at_utc"]),
                strip_at_utc=str(row["strip_at_utc"]),
                query_time_utc=str(row["query_time_utc"]),
            )
            for row in rows
        ]

    def summarize(self, use_cache: bool = True) -> AuditLedgerSummary:
        """Compute or retrieve a config-hash-scoped summary of persisted audit records."""
        if use_cache and self._active_config_hash in self._summary_cache:
            cached = self._summary_cache[self._active_config_hash]
            return AuditLedgerSummary(
                config_hash=cached.config_hash,
                total_runs=cached.total_runs,
                total_intercepts=cached.total_intercepts,
                intercept_reason_counts=dict(cached.intercept_reason_counts),
                angle_totals=dict(cached.angle_totals),
                cache_hit=True,
            )

        entries = self.list_entries(limit=1000)
        intercepts = self.list_intercepts(limit=2000)
        angle_totals: Counter[str] = Counter()
        for entry in entries:
            for ang, cnt in entry.angle_counts.items():
                angle_totals[ang] += int(cnt)
        reason_counts = Counter(rec.reason_code for rec in intercepts)

        summary = AuditLedgerSummary(
            config_hash=self._active_config_hash,
            total_runs=len(entries),
            total_intercepts=len(intercepts),
            intercept_reason_counts=dict(reason_counts),
            angle_totals=dict(angle_totals),
            cache_hit=False,
        )
        if use_cache:
            self._summary_cache[self._active_config_hash] = summary
        return summary

    def export_atomic_json(
        self,
        output_path: str | Path,
        limit: int = 500,
    ) -> AtomicExportReceipt:
        """Serialize the ranking ledger and atomically publish it via same-dir os.replace."""
        target = Path(output_path)
        entries = self._vault.fetch_audit_entries(limit=limit)
        intercepts = self._vault.fetch_intercept_entries(limit=limit * 2)
        summary = self.summarize(use_cache=True)

        export_doc: dict[str, Any] = {
            "active_config_hash": self._active_config_hash,
            "exported_at_utc": utc_now_iso(),
            "summary": {
                "total_runs": summary.total_runs,
                "total_intercepts": summary.total_intercepts,
                "intercept_reason_counts": summary.intercept_reason_counts,
                "angle_totals": summary.angle_totals,
            },
            "audit_entries": entries,
            "strip_intercepts": intercepts,
        }
        raw_bytes = (json.dumps(export_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        digest = hashlib.sha256(raw_bytes).hexdigest()

        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(target.parent),
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise

        return AtomicExportReceipt(
            export_path=str(target),
            entry_count=len(entries),
            intercept_count=len(intercepts),
            bytes_written=len(raw_bytes),
            payload_sha256=digest,
            config_hash=self._active_config_hash,
            cache_invalidated=len(self._invalidation_events) > 0,
        )
