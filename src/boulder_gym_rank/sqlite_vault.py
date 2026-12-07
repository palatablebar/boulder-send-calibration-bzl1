from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class OptimisticLockConflictError(RuntimeError):
    """Raised when a policy revision commit fails optimistic version validation."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict: expected version {expected_version}, "
            f"but active version is {actual_version}."
        )


# Route feature fields whose change must invalidate downstream score caches.
CATALOG_FEATURE_FIELDS: tuple[str, ...] = (
    "route_id",
    "wall_angle_type",
    "wall_tilt_deg",
    "v_grade",
    "hold_spacing_cm",
    "hold_incut_score",
    "crux_move_count",
    "base_quality_score",
    "status",
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted with trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def catalog_feature_fingerprint(routes: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 fingerprint over the scoring-relevant route features."""
    canonical_rows = [
        {field: route.get(field) for field in CATALOG_FEATURE_FIELDS}
        for route in sorted(routes, key=lambda r: str(r.get("route_id", "")))
    ]
    raw = json.dumps(canonical_rows, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class SqliteWalVault:
    """Thread-safe SQLite WAL storage layer for policy revisions, routes, and audit ledgers."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._ensure_parent_dir()
        self._init_schema()

    def _ensure_parent_dir(self) -> None:
        parent = self.db_path.parent
        if str(parent) and str(parent) != ".":
            parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire a serialized SQLite BEGIN IMMEDIATE transaction."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Open a read connection guarded by the instance lock."""
        with self._lock:
            conn = self._connect()
            try:
                yield conn
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS policy_revisions (
                        version INTEGER PRIMARY KEY,
                        config_hash TEXT NOT NULL,
                        policy_json TEXT NOT NULL,
                        is_active INTEGER NOT NULL DEFAULT 0,
                        published_by TEXT NOT NULL,
                        note TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_policy_active
                        ON policy_revisions (is_active, version);

                    CREATE TABLE IF NOT EXISTS gym_route_catalog (
                        route_id TEXT PRIMARY KEY,
                        sector TEXT NOT NULL,
                        wall_angle_type TEXT NOT NULL,
                        wall_tilt_deg REAL NOT NULL,
                        v_grade INTEGER NOT NULL,
                        hold_spacing_cm REAL NOT NULL,
                        hold_incut_score REAL NOT NULL,
                        crux_move_count INTEGER NOT NULL,
                        base_quality_score REAL NOT NULL,
                        hold_style TEXT NOT NULL,
                        setter_id TEXT NOT NULL,
                        set_at TEXT NOT NULL,
                        strip_at TEXT NOT NULL,
                        status TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS rank_audit_log (
                        audit_id TEXT PRIMARY KEY,
                        member_id TEXT NOT NULL,
                        policy_version INTEGER NOT NULL,
                        config_hash TEXT NOT NULL,
                        candidate_count INTEGER NOT NULL,
                        active_count INTEGER NOT NULL,
                        filtered_strip_count INTEGER NOT NULL,
                        isolated_climber_count INTEGER NOT NULL,
                        final_route_ids_json TEXT NOT NULL,
                        angle_counts_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        recommendation_id TEXT,
                        run_kind TEXT NOT NULL DEFAULT 'SINGLE',
                        idempotency_key TEXT
                    );

                    CREATE INDEX IF NOT EXISTS idx_rank_audit_created
                        ON rank_audit_log (created_at DESC);

                    CREATE INDEX IF NOT EXISTS idx_rank_audit_recommendation
                        ON rank_audit_log (recommendation_id);

                    CREATE UNIQUE INDEX IF NOT EXISTS idx_rank_audit_idempotency
                        ON rank_audit_log (idempotency_key)
                        WHERE idempotency_key IS NOT NULL;

                    CREATE TABLE IF NOT EXISTS strip_intercept_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        audit_id TEXT NOT NULL,
                        route_id TEXT NOT NULL,
                        reason_code TEXT NOT NULL,
                        set_at_utc TEXT NOT NULL,
                        strip_at_utc TEXT NOT NULL,
                        query_time_utc TEXT NOT NULL,
                        recorded_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS catalog_meta (
                        meta_key TEXT PRIMARY KEY,
                        meta_value TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS member_baseline_assignments (
                        member_id TEXT PRIMARY KEY,
                        max_v_grade INTEGER NOT NULL,
                        sample_count INTEGER NOT NULL,
                        grade_band TEXT NOT NULL,
                        baseline_kind TEXT NOT NULL,
                        baseline_id TEXT NOT NULL,
                        cohort_key TEXT NOT NULL,
                        reason_code TEXT NOT NULL,
                        stats_hash TEXT NOT NULL DEFAULT '',
                        updated_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_baseline_cohort
                        ON member_baseline_assignments (cohort_key);

                    CREATE TABLE IF NOT EXISTS recommendation_batches (
                        recommendation_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        payloads_hash TEXT NOT NULL DEFAULT '',
                        processed_count INTEGER NOT NULL DEFAULT 0,
                        accepted_count INTEGER NOT NULL DEFAULT 0,
                        quarantined_count INTEGER NOT NULL DEFAULT 0,
                        created_at_utc TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS recommendation_batch_members (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        recommendation_id TEXT NOT NULL,
                        row_index INTEGER NOT NULL,
                        member_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        reason_code TEXT NOT NULL DEFAULT '',
                        audit_id TEXT NOT NULL DEFAULT '',
                        retry_count INTEGER NOT NULL DEFAULT 0,
                        created_at_utc TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL,
                        UNIQUE(recommendation_id, row_index)
                    );

                    CREATE INDEX IF NOT EXISTS idx_rec_batch_member
                        ON recommendation_batch_members (recommendation_id, member_id);

                    CREATE TABLE IF NOT EXISTS recommendation_batch_anomalies (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        recommendation_id TEXT NOT NULL,
                        member_id TEXT NOT NULL DEFAULT '',
                        row_index INTEGER NOT NULL DEFAULT -1,
                        field_name TEXT NOT NULL DEFAULT '',
                        raw_value TEXT NOT NULL DEFAULT '',
                        reason_code TEXT NOT NULL,
                        severity TEXT NOT NULL DEFAULT '',
                        detail TEXT NOT NULL DEFAULT '',
                        recorded_at_utc TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_rec_batch_anomaly
                        ON recommendation_batch_anomalies (recommendation_id, id);

                    CREATE TABLE IF NOT EXISTS recommendation_retry_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        recommendation_id TEXT NOT NULL,
                        member_id TEXT NOT NULL,
                        retry_attempt INTEGER NOT NULL,
                        outcome TEXT NOT NULL,
                        audit_id TEXT NOT NULL DEFAULT '',
                        ledger_deduplicated INTEGER NOT NULL DEFAULT 0,
                        reason_code TEXT NOT NULL DEFAULT '',
                        request_hash TEXT NOT NULL DEFAULT '',
                        recorded_at_utc TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_rec_retry_event
                        ON recommendation_retry_events (recommendation_id, id);
                    """
                )
                self._migrate_rank_audit_columns(conn)
            finally:
                conn.close()

    def _migrate_rank_audit_columns(self, conn: sqlite3.Connection) -> None:
        """Add recommendation workflow columns to databases created by older snapshots."""
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(rank_audit_log)").fetchall()}
        additions = {
            "recommendation_id": "TEXT",
            "run_kind": "TEXT NOT NULL DEFAULT 'SINGLE'",
            "idempotency_key": "TEXT",
        }
        for column, ddl in additions.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE rank_audit_log ADD COLUMN {column} {ddl}")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_rank_audit_idempotency "
            "ON rank_audit_log (idempotency_key) WHERE idempotency_key IS NOT NULL"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_rank_audit_recommendation "
            "ON rank_audit_log (recommendation_id)"
        )

    # ------------------------------------------------------------------
    # Catalog feature versioning
    # ------------------------------------------------------------------

    def get_catalog_meta(self, meta_key: str) -> str | None:
        """Read a single catalog metadata value."""
        with self.read_connection() as conn:
            row = conn.execute(
                "SELECT meta_value FROM catalog_meta WHERE meta_key = ?", (meta_key,)
            ).fetchone()
            return str(row["meta_value"]) if row is not None else None

    def get_catalog_feature_state(self) -> dict[str, Any]:
        """Return the persisted catalog feature fingerprint and monotonic version."""
        with self.read_connection() as conn:
            rows = conn.execute("SELECT meta_key, meta_value FROM catalog_meta").fetchall()
        meta = {str(r["meta_key"]): str(r["meta_value"]) for r in rows}
        try:
            version = int(meta.get("catalog_feature_version", "0"))
        except ValueError:
            version = 0
        return {
            "feature_version": version,
            "features_hash": meta.get("catalog_features_hash", "unversioned"),
            "updated_at_utc": meta.get("catalog_feature_updated_at", ""),
        }

    def _refresh_catalog_feature_state(self, conn: sqlite3.Connection) -> dict[str, Any]:
        """Recompute the full-catalog fingerprint inside the caller's transaction."""
        rows = conn.execute("SELECT * FROM gym_route_catalog ORDER BY route_id ASC").fetchall()
        routes = [dict(r) for r in rows]
        new_hash = catalog_feature_fingerprint(routes)
        now_iso = utc_now_iso()
        old_hash_row = conn.execute(
            "SELECT meta_value FROM catalog_meta WHERE meta_key = 'catalog_features_hash'"
        ).fetchone()
        old_hash = str(old_hash_row["meta_value"]) if old_hash_row is not None else None
        version_row = conn.execute(
            "SELECT meta_value FROM catalog_meta WHERE meta_key = 'catalog_feature_version'"
        ).fetchone()
        old_version = int(version_row["meta_value"]) if version_row is not None else 0

        if old_hash != new_hash:
            new_version = old_version + 1
            conn.execute(
                """
                INSERT INTO catalog_meta (meta_key, meta_value, updated_at)
                VALUES ('catalog_features_hash', ?, ?)
                ON CONFLICT(meta_key) DO UPDATE SET
                    meta_value = excluded.meta_value,
                    updated_at = excluded.updated_at
                """,
                (new_hash, now_iso),
            )
            conn.execute(
                """
                INSERT INTO catalog_meta (meta_key, meta_value, updated_at)
                VALUES ('catalog_feature_version', ?, ?)
                ON CONFLICT(meta_key) DO UPDATE SET
                    meta_value = excluded.meta_value,
                    updated_at = excluded.updated_at
                """,
                (str(new_version), now_iso),
            )
            conn.execute(
                """
                INSERT INTO catalog_meta (meta_key, meta_value, updated_at)
                VALUES ('catalog_feature_updated_at', ?, ?)
                ON CONFLICT(meta_key) DO UPDATE SET
                    meta_value = excluded.meta_value,
                    updated_at = excluded.updated_at
                """,
                (now_iso, now_iso),
            )
            return {
                "feature_version": new_version,
                "features_hash": new_hash,
                "updated_at_utc": now_iso,
                "changed": True,
            }
        return {
            "feature_version": old_version,
            "features_hash": new_hash,
            "updated_at_utc": now_iso,
            "changed": False,
        }

    def get_active_policy_row(self) -> dict[str, Any] | None:
        """Return the currently active policy revision row, if any."""
        with self.read_connection() as conn:
            row = conn.execute(
                """
                SELECT version, config_hash, policy_json, is_active, published_by, note, created_at
                FROM policy_revisions
                WHERE is_active = 1
                ORDER BY version DESC
                LIMIT 1
                """
            ).fetchone()
            return dict(row) if row is not None else None

    def get_policy_row_by_version(self, version: int) -> dict[str, Any] | None:
        """Fetch a specific policy revision by version number."""
        with self.read_connection() as conn:
            row = conn.execute(
                """
                SELECT version, config_hash, policy_json, is_active, published_by, note, created_at
                FROM policy_revisions
                WHERE version = ?
                """,
                (version,),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_policy_rows(self) -> list[dict[str, Any]]:
        """List all persisted policy revisions ordered by ascending version."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT version, config_hash, policy_json, is_active, published_by, note, created_at
                FROM policy_revisions
                ORDER BY version ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def commit_new_policy(
        self,
        expected_version: int,
        config_hash: str,
        policy_json: str,
        published_by: str,
        note: str,
    ) -> dict[str, Any]:
        """Atomically append and activate a new policy revision with optimistic locking."""
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            active = conn.execute(
                "SELECT version FROM policy_revisions WHERE is_active = 1 ORDER BY version DESC LIMIT 1"
            ).fetchone()
            current_version = int(active["version"]) if active is not None else 0
            if expected_version != current_version:
                raise OptimisticLockConflictError(expected_version, current_version)
            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_ver FROM policy_revisions").fetchone()
            next_version = int(max_row["max_ver"]) + 1
            conn.execute("UPDATE policy_revisions SET is_active = 0 WHERE is_active = 1")
            conn.execute(
                """
                INSERT INTO policy_revisions
                    (version, config_hash, policy_json, is_active, published_by, note, created_at)
                VALUES (?, ?, ?, 1, ?, ?, ?)
                """,
                (next_version, config_hash, policy_json, published_by, note, now_iso),
            )
            row = conn.execute(
                """
                SELECT version, config_hash, policy_json, is_active, published_by, note, created_at
                FROM policy_revisions
                WHERE version = ?
                """,
                (next_version,),
            ).fetchone()
            return dict(row)

    def rollback_active_policy(self, target_version: int, expected_version: int) -> dict[str, Any]:
        """Atomically reactivate an earlier policy revision after verifying expected_version."""
        with self.immediate_transaction() as conn:
            active = conn.execute(
                "SELECT version FROM policy_revisions WHERE is_active = 1 ORDER BY version DESC LIMIT 1"
            ).fetchone()
            current_version = int(active["version"]) if active is not None else 0
            if expected_version != current_version:
                raise OptimisticLockConflictError(expected_version, current_version)
            target = conn.execute(
                """
                SELECT version, config_hash, policy_json, is_active, published_by, note, created_at
                FROM policy_revisions
                WHERE version = ?
                """,
                (target_version,),
            ).fetchone()
            if target is None:
                raise KeyError(f"Policy version {target_version} does not exist.")
            conn.execute("UPDATE policy_revisions SET is_active = 0 WHERE is_active = 1")
            conn.execute("UPDATE policy_revisions SET is_active = 1 WHERE version = ?", (target_version,))
            updated = conn.execute(
                """
                SELECT version, config_hash, policy_json, is_active, published_by, note, created_at
                FROM policy_revisions
                WHERE version = ?
                """,
                (target_version,),
            ).fetchone()
            return dict(updated)

    def upsert_routes(self, routes: list[dict[str, Any]]) -> int:
        """Persist or refresh gym route metadata rows inside a WAL transaction."""
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            for item in routes:
                conn.execute(
                    """
                    INSERT INTO gym_route_catalog (
                        route_id, sector, wall_angle_type, wall_tilt_deg, v_grade,
                        hold_spacing_cm, hold_incut_score, crux_move_count,
                        base_quality_score, hold_style, setter_id, set_at, strip_at,
                        status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(route_id) DO UPDATE SET
                        sector = excluded.sector,
                        wall_angle_type = excluded.wall_angle_type,
                        wall_tilt_deg = excluded.wall_tilt_deg,
                        v_grade = excluded.v_grade,
                        hold_spacing_cm = excluded.hold_spacing_cm,
                        hold_incut_score = excluded.hold_incut_score,
                        crux_move_count = excluded.crux_move_count,
                        base_quality_score = excluded.base_quality_score,
                        hold_style = excluded.hold_style,
                        setter_id = excluded.setter_id,
                        set_at = excluded.set_at,
                        strip_at = excluded.strip_at,
                        status = excluded.status,
                        updated_at = excluded.updated_at
                    """,
                    (
                        str(item["route_id"]),
                        str(item.get("sector", "Main Hall")),
                        str(item["wall_angle_type"]),
                        float(item["wall_tilt_deg"]),
                        int(item["v_grade"]),
                        float(item["hold_spacing_cm"]),
                        float(item["hold_incut_score"]),
                        int(item.get("crux_move_count", 6)),
                        float(item["base_quality_score"]),
                        str(item.get("hold_style", "crimp")),
                        str(item.get("setter_id", "setter_default")),
                        str(item["set_at"]),
                        str(item["strip_at"]),
                        str(item.get("status", "active")),
                        now_iso,
                    ),
                )
            self._refresh_catalog_feature_state(conn)
        return len(routes)

    def load_routes(self) -> list[dict[str, Any]]:
        """Load all routes currently persisted in the catalog table."""
        with self.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM gym_route_catalog ORDER BY route_id ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_audit_entry(
        self,
        entry: dict[str, Any],
        intercepts: list[dict[str, Any]],
    ) -> None:
        """Persist a ranking audit record and any route strip interceptions."""
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO rank_audit_log (
                    audit_id, member_id, policy_version, config_hash,
                    candidate_count, active_count, filtered_strip_count,
                    isolated_climber_count, final_route_ids_json,
                    angle_counts_json, created_at,
                    recommendation_id, run_kind, idempotency_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(entry["audit_id"]),
                    str(entry["member_id"]),
                    int(entry["policy_version"]),
                    str(entry["config_hash"]),
                    int(entry["candidate_count"]),
                    int(entry["active_count"]),
                    int(entry["filtered_strip_count"]),
                    int(entry["isolated_climber_count"]),
                    json.dumps(entry["final_route_ids"], ensure_ascii=False),
                    json.dumps(entry["angle_counts"], ensure_ascii=False, sort_keys=True),
                    str(entry.get("created_at_utc", now_iso)),
                    entry.get("recommendation_id"),
                    str(entry.get("run_kind", "SINGLE")),
                    entry.get("idempotency_key"),
                ),
            )
            for rec in intercepts:
                conn.execute(
                    """
                    INSERT INTO strip_intercept_log (
                        audit_id, route_id, reason_code, set_at_utc,
                        strip_at_utc, query_time_utc, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(entry["audit_id"]),
                        str(rec["route_id"]),
                        str(rec["reason_code"]),
                        str(rec["set_at_utc"]),
                        str(rec["strip_at_utc"]),
                        str(rec["query_time_utc"]),
                        now_iso,
                    ),
                )

    def fetch_audit_by_idempotency_key(self, idempotency_key: str) -> dict[str, Any] | None:
        """Return the audit row already accounting for an idempotency key, if any."""
        with self.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM rank_audit_log WHERE idempotency_key = ? LIMIT 1",
                (str(idempotency_key),),
            ).fetchone()
            return dict(row) if row is not None else None

    def fetch_audit_entries_by_recommendation(
        self, recommendation_id: str, limit: int = 200
    ) -> list[dict[str, Any]]:
        """Load audit entries produced under one recommendation batch."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT audit_id, member_id, policy_version, config_hash,
                       candidate_count, active_count, filtered_strip_count,
                       isolated_climber_count, final_route_ids_json,
                       angle_counts_json, created_at,
                       recommendation_id, run_kind, idempotency_key
                FROM rank_audit_log
                WHERE recommendation_id = ?
                ORDER BY rowid ASC
                LIMIT ?
                """,
                (str(recommendation_id), max(1, int(limit))),
            ).fetchall()
            return [self._parse_audit_row(row) for row in rows]

    @staticmethod
    def _parse_audit_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "audit_id": row["audit_id"],
            "member_id": row["member_id"],
            "policy_version": row["policy_version"],
            "config_hash": row["config_hash"],
            "candidate_count": row["candidate_count"],
            "active_count": row["active_count"],
            "filtered_strip_count": row["filtered_strip_count"],
            "isolated_climber_count": row["isolated_climber_count"],
            "final_route_ids": json.loads(row["final_route_ids_json"]),
            "angle_counts": json.loads(row["angle_counts_json"]),
            "created_at_utc": row["created_at"],
            "recommendation_id": row["recommendation_id"],
            "run_kind": row["run_kind"],
            "idempotency_key": row["idempotency_key"],
        }

    def fetch_audit_entries(self, limit: int = 100) -> list[dict[str, Any]]:
        """Read recent ranking audit entries ordered newest-first."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT audit_id, member_id, policy_version, config_hash,
                       candidate_count, active_count, filtered_strip_count,
                       isolated_climber_count, final_route_ids_json,
                       angle_counts_json, created_at,
                       recommendation_id, run_kind, idempotency_key
                FROM rank_audit_log
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [self._parse_audit_row(row) for row in rows]

    def fetch_intercept_entries(self, limit: int = 200) -> list[dict[str, Any]]:
        """Read recent strip/expiry route interception records."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT audit_id, route_id, reason_code, set_at_utc,
                       strip_at_utc, query_time_utc, recorded_at
                FROM strip_intercept_log
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Member baseline cohort registry
    # ------------------------------------------------------------------

    def upsert_baseline_assignment(self, assignment: dict[str, Any]) -> None:
        """Persist the latest baseline-sharing decision for one member."""
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO member_baseline_assignments (
                    member_id, max_v_grade, sample_count, grade_band,
                    baseline_kind, baseline_id, cohort_key, reason_code,
                    stats_hash, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(member_id) DO UPDATE SET
                    max_v_grade = excluded.max_v_grade,
                    sample_count = excluded.sample_count,
                    grade_band = excluded.grade_band,
                    baseline_kind = excluded.baseline_kind,
                    baseline_id = excluded.baseline_id,
                    cohort_key = excluded.cohort_key,
                    reason_code = excluded.reason_code,
                    stats_hash = excluded.stats_hash,
                    updated_at = excluded.updated_at
                """,
                (
                    str(assignment["member_id"]),
                    int(assignment["max_v_grade"]),
                    int(assignment["sample_count"]),
                    str(assignment["grade_band"]),
                    str(assignment["baseline_kind"]),
                    str(assignment["baseline_id"]),
                    str(assignment["cohort_key"]),
                    str(assignment["reason_code"]),
                    str(assignment.get("stats_hash", "")),
                    now_iso,
                ),
            )

    def list_baseline_assignments(self) -> list[dict[str, Any]]:
        """Load all persisted member baseline assignments ordered by cohort."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT member_id, max_v_grade, sample_count, grade_band,
                       baseline_kind, baseline_id, cohort_key, reason_code,
                       stats_hash, updated_at
                FROM member_baseline_assignments
                ORDER BY cohort_key ASC, member_id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Recommendation batch / retry workflow
    # ------------------------------------------------------------------

    def insert_recommendation_batch(
        self,
        recommendation_id: str,
        payloads_hash: str,
        processed_count: int,
        status: str = "RECORDED",
    ) -> dict[str, Any]:
        """Create a recommendation batch row; return the existing row on replay."""
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO recommendation_batches (
                    recommendation_id, status, payloads_hash, processed_count,
                    accepted_count, quarantined_count,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, 0, 0, ?, ?)
                ON CONFLICT(recommendation_id) DO NOTHING
                """,
                (str(recommendation_id), str(status), str(payloads_hash),
                 int(processed_count), now_iso, now_iso),
            )
            row = conn.execute(
                "SELECT * FROM recommendation_batches WHERE recommendation_id = ?",
                (str(recommendation_id),),
            ).fetchone()
            return dict(row)

    def update_recommendation_batch_counts(
        self,
        recommendation_id: str,
        accepted_count: int,
        quarantined_count: int,
        status: str,
    ) -> None:
        """Update batch completion counters and status."""
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            conn.execute(
                """
                UPDATE recommendation_batches
                SET accepted_count = ?, quarantined_count = ?, status = ?, updated_at_utc = ?
                WHERE recommendation_id = ?
                """,
                (int(accepted_count), int(quarantined_count), str(status),
                 now_iso, str(recommendation_id)),
            )

    def get_recommendation_batch_row(self, recommendation_id: str) -> dict[str, Any] | None:
        """Fetch one recommendation batch header."""
        with self.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM recommendation_batches WHERE recommendation_id = ?",
                (str(recommendation_id),),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_recommendation_batch_rows(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent recommendation batches newest-first."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM recommendation_batches
                ORDER BY created_at_utc DESC, rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_batch_member(self, member: dict[str, Any]) -> None:
        """Insert or update the per-member outcome slot of a recommendation batch."""
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO recommendation_batch_members (
                    recommendation_id, row_index, member_id, status,
                    reason_code, audit_id, retry_count,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(recommendation_id, row_index) DO UPDATE SET
                    member_id = excluded.member_id,
                    status = excluded.status,
                    reason_code = excluded.reason_code,
                    audit_id = CASE
                        WHEN excluded.audit_id <> '' THEN excluded.audit_id
                        ELSE recommendation_batch_members.audit_id
                    END,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    str(member["recommendation_id"]),
                    int(member["row_index"]),
                    str(member["member_id"]),
                    str(member["status"]),
                    str(member.get("reason_code", "")),
                    str(member.get("audit_id", "")),
                    now_iso,
                    now_iso,
                ),
            )

    def fetch_batch_members(self, recommendation_id: str) -> list[dict[str, Any]]:
        """Load member outcome slots for a recommendation batch ordered by row."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, recommendation_id, row_index, member_id, status,
                       reason_code, audit_id, retry_count,
                       created_at_utc, updated_at_utc
                FROM recommendation_batch_members
                WHERE recommendation_id = ?
                ORDER BY row_index ASC, id ASC
                """,
                (str(recommendation_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def find_batch_member(
        self, recommendation_id: str, member_id: str
    ) -> dict[str, Any] | None:
        """Find the most recent batch member slot for a member id."""
        with self.read_connection() as conn:
            row = conn.execute(
                """
                SELECT id, recommendation_id, row_index, member_id, status,
                       reason_code, audit_id, retry_count,
                       created_at_utc, updated_at_utc
                FROM recommendation_batch_members
                WHERE recommendation_id = ? AND member_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (str(recommendation_id), str(member_id)),
            ).fetchone()
            return dict(row) if row is not None else None

    def record_batch_retry_result(
        self,
        recommendation_id: str,
        member_id: str,
        status: str,
        audit_id: str,
    ) -> int:
        """Increment retry count and refresh a member slot after a single-person retry."""
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            row = conn.execute(
                """
                SELECT id, retry_count FROM recommendation_batch_members
                WHERE recommendation_id = ? AND member_id = ?
                ORDER BY id DESC LIMIT 1
                """,
                (str(recommendation_id), str(member_id)),
            ).fetchone()
            if row is None:
                return 0
            next_attempt = int(row["retry_count"]) + 1
            conn.execute(
                """
                UPDATE recommendation_batch_members
                SET status = ?,
                    audit_id = CASE WHEN ? <> '' THEN ? ELSE audit_id END,
                    retry_count = ?,
                    updated_at_utc = ?
                WHERE id = ?
                """,
                (str(status), str(audit_id), str(audit_id), next_attempt,
                 now_iso, int(row["id"])),
            )
            return next_attempt

    def insert_batch_anomalies(
        self,
        recommendation_id: str,
        anomalies: list[dict[str, Any]],
    ) -> None:
        """Append original batch anomalies; records are never mutated or deleted."""
        if not anomalies:
            return
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            for rec in anomalies:
                conn.execute(
                    """
                    INSERT INTO recommendation_batch_anomalies (
                        recommendation_id, member_id, row_index, field_name,
                        raw_value, reason_code, severity, detail, recorded_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(recommendation_id),
                        str(rec.get("member_id", "")),
                        int(rec.get("row_index", -1)),
                        str(rec.get("field_name", "")),
                        str(rec.get("raw_value", "")),
                        str(rec["reason_code"]),
                        str(rec.get("severity", "")),
                        str(rec.get("detail", "")),
                        str(rec.get("recorded_at_utc", now_iso)),
                    ),
                )

    def fetch_batch_anomalies(self, recommendation_id: str) -> list[dict[str, Any]]:
        """Load the append-only original batch anomalies."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, recommendation_id, member_id, row_index, field_name,
                       raw_value, reason_code, severity, detail, recorded_at_utc
                FROM recommendation_batch_anomalies
                WHERE recommendation_id = ?
                ORDER BY id ASC
                """,
                (str(recommendation_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_retry_event(self, event: dict[str, Any]) -> None:
        """Persist one batch-to-single retry attempt for audit traceability."""
        now_iso = utc_now_iso()
        with self.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO recommendation_retry_events (
                    recommendation_id, member_id, retry_attempt, outcome,
                    audit_id, ledger_deduplicated, reason_code,
                    request_hash, recorded_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(event["recommendation_id"]),
                    str(event["member_id"]),
                    int(event["retry_attempt"]),
                    str(event["outcome"]),
                    str(event.get("audit_id", "")),
                    1 if event.get("ledger_deduplicated") else 0,
                    str(event.get("reason_code", "")),
                    str(event.get("request_hash", "")),
                    str(event.get("recorded_at_utc", now_iso)),
                ),
            )

    def fetch_retry_events(self, recommendation_id: str) -> list[dict[str, Any]]:
        """Load all single-person retry events for one recommendation batch."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, recommendation_id, member_id, retry_attempt, outcome,
                       audit_id, ledger_deduplicated, reason_code,
                       request_hash, recorded_at_utc
                FROM recommendation_retry_events
                WHERE recommendation_id = ?
                ORDER BY id ASC
                """,
                (str(recommendation_id),),
            ).fetchall()
            parsed: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["ledger_deduplicated"] = bool(item["ledger_deduplicated"])
                parsed.append(item)
            return parsed
