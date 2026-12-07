from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class StripInterceptRecord:
    """Interception record for a route dropped due to reset window or status rules."""

    route_id: str
    reason_code: str
    set_at_utc: str
    strip_at_utc: str
    query_time_utc: str


@dataclass(frozen=True)
class RankAuditEntry:
    """Immutable audit log row capturing a completed climber recommendation run."""

    audit_id: str
    member_id: str
    policy_version: int
    config_hash: str
    candidate_count: int
    active_count: int
    filtered_strip_count: int
    isolated_climber_count: int
    final_route_ids: tuple[str, ...]
    angle_counts: dict[str, int]
    created_at_utc: str
    recommendation_id: str | None = None
    run_kind: str = "SINGLE"
    idempotency_key: str | None = None
    deduplicated: bool = False


@dataclass(frozen=True)
class AuditLedgerSummary:
    """Cached summary of persisted ranking runs and strip interceptions."""

    config_hash: str
    total_runs: int
    total_intercepts: int
    intercept_reason_counts: dict[str, int] = field(default_factory=dict)
    angle_totals: dict[str, int] = field(default_factory=dict)
    cache_hit: bool = False


@dataclass(frozen=True)
class AtomicExportReceipt:
    """Receipt verifying atomic os.replace JSON export of audit ledger records."""

    export_path: str
    entry_count: int
    intercept_count: int
    bytes_written: int
    payload_sha256: str
    config_hash: str
    cache_invalidated: bool
