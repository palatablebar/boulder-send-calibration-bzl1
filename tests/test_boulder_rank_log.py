from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from boulder_gym_rank.boulder_rank_log import BoulderRankLogService, StripInterceptRecord
from boulder_gym_rank.sqlite_vault import SqliteWalVault


class TestBoulderRankLog(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.vault = SqliteWalVault(self.tmp_dir / "audit.sqlite")
        self.logger = BoulderRankLogService(self.vault, active_config_hash="cfg-alpha")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_record_and_query_audit_entries_with_intercepts(self) -> None:
        intercepts = [
            StripInterceptRecord(
                route_id="BLD-OLD-9",
                reason_code="ROUTE_STRIPPED_AT_BOUNDARY",
                set_at_utc="2026-11-01T08:00:00Z",
                strip_at_utc="2026-12-06T08:00:00Z",
                query_time_utc="2026-12-06T08:00:00Z",
            )
        ]
        entry = self.logger.record_ranking_run(
            member_id="MEM-11",
            policy_version=1,
            config_hash="cfg-alpha",
            candidate_count=14,
            active_count=12,
            final_route_ids=("BLD-1", "BLD-2", "BLD-3"),
            angle_counts={"slab": 1, "vertical": 1, "overhang": 1},
            intercepts=intercepts,
            isolated_climber_count=1,
        )
        self.assertTrue(entry.audit_id.startswith("AUD-"))
        rows = self.logger.list_entries(limit=10)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].final_route_ids, ("BLD-1", "BLD-2", "BLD-3"))
        loaded_intercepts = self.logger.list_intercepts(limit=10)
        self.assertEqual(len(loaded_intercepts), 1)
        self.assertEqual(loaded_intercepts[0].reason_code, "ROUTE_STRIPPED_AT_BOUNDARY")

    def test_atomic_os_replace_export_creates_clean_json_without_tmp_leftover(self) -> None:
        self.logger.record_ranking_run(
            member_id="MEM-12",
            policy_version=1,
            config_hash="cfg-alpha",
            candidate_count=10,
            active_count=10,
            final_route_ids=("BLD-1",),
            angle_counts={"slab": 1},
        )
        out_path = self.tmp_dir / "exports" / "ledger.json"
        receipt = self.logger.export_atomic_json(out_path)
        self.assertTrue(out_path.is_file())
        raw_bytes = out_path.read_bytes()
        self.assertEqual(receipt.payload_sha256, hashlib.sha256(raw_bytes).hexdigest())
        self.assertEqual(receipt.entry_count, 1)
        parsed = json.loads(raw_bytes.decode("utf-8"))
        self.assertEqual(parsed["active_config_hash"], "cfg-alpha")
        tmp_leftovers = [p for p in out_path.parent.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(tmp_leftovers, [])

    def test_atomic_export_replaces_existing_file_cleanly(self) -> None:
        out_path = self.tmp_dir / "ledger_overwrite.json"
        out_path.write_text('{"stale": true}', encoding="utf-8")
        self.logger.record_ranking_run(
            member_id="MEM-13",
            policy_version=2,
            config_hash="cfg-alpha",
            candidate_count=5,
            active_count=5,
            final_route_ids=("BLD-5",),
            angle_counts={"roof": 1},
        )
        receipt = self.logger.export_atomic_json(out_path)
        data = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertNotIn("stale", data)
        self.assertEqual(data["summary"]["total_runs"], 1)
        self.assertEqual(receipt.entry_count, 1)

    def test_unwritable_parent_file_raises_os_error_deterministically(self) -> None:
        blocker_file = self.tmp_dir / "regular_file_blocker"
        blocker_file.write_text("not a directory", encoding="utf-8")
        bad_target = blocker_file / "nested_export.json"
        with self.assertRaises(OSError):
            self.logger.export_atomic_json(bad_target)

    def test_summary_cache_and_config_hash_invalidation(self) -> None:
        self.logger.record_ranking_run(
            member_id="MEM-14",
            policy_version=1,
            config_hash="cfg-alpha",
            candidate_count=6,
            active_count=6,
            final_route_ids=("BLD-1", "BLD-2"),
            angle_counts={"slab": 1, "vertical": 1},
        )
        s1 = self.logger.summarize()
        s2 = self.logger.summarize()
        self.assertFalse(s1.cache_hit)
        self.assertTrue(s2.cache_hit)
        self.assertEqual(s1.angle_totals, {"slab": 1, "vertical": 1})

        evicted = self.logger.invalidate_for_config_hash("cfg-beta")
        self.assertEqual(evicted, 1)
        self.assertEqual(self.logger.active_config_hash, "cfg-beta")
        s3 = self.logger.summarize()
        self.assertFalse(s3.cache_hit)
        self.assertEqual(s3.config_hash, "cfg-beta")

    def test_write_invalidates_stale_summary_cache(self) -> None:
        s1 = self.logger.summarize()
        self.assertEqual(s1.total_runs, 0)
        self.assertEqual(self.logger.cache_size, 1)

        self.logger.record_ranking_run(
            member_id="MEM-15",
            policy_version=1,
            config_hash="cfg-alpha",
            candidate_count=4,
            active_count=4,
            final_route_ids=("BLD-9",),
            angle_counts={"overhang": 1},
        )
        self.assertEqual(self.logger.cache_size, 0)
        s2 = self.logger.summarize()
        self.assertEqual(s2.total_runs, 1)

    def test_wal_mode_enabled_on_database(self) -> None:
        with self.vault.read_connection() as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")


if __name__ == "__main__":
    unittest.main()
