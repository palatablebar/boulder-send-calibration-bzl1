from __future__ import annotations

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


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted with trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_rank_audit_created
                        ON rank_audit_log (created_at DESC);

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
                    """
                )
            finally:
                conn.close()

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
                    angle_counts_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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

    def fetch_audit_entries(self, limit: int = 100) -> list[dict[str, Any]]:
        """Read recent ranking audit entries ordered newest-first."""
        with self.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT audit_id, member_id, policy_version, config_hash,
                       candidate_count, active_count, filtered_strip_count,
                       isolated_climber_count, final_route_ids_json,
                       angle_counts_json, created_at
                FROM rank_audit_log
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            parsed: list[dict[str, Any]] = []
            for row in rows:
                parsed.append(
                    {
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
                    }
                )
            return parsed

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
