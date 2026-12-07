from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from boulder_gym_rank.cli import main as cli_main
from boulder_gym_rank.cli import run_degraded, run_demo
from boulder_gym_rank.rerank_engine import BoulderRerankEngine
from boulder_gym_rank.web_api import create_server


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.project_root = Path(__file__).resolve().parents[1]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_demo_and_atomic_export_pipeline(self) -> None:
        db_path = self.tmp_dir / "demo.sqlite"
        export_path = self.tmp_dir / "demo_export.json"
        out = run_demo(db_path=db_path, export_path=export_path)
        self.assertEqual(out["mode"], "demo")
        self.assertEqual(out["batch_summary"]["processed_count"], 4)
        self.assertEqual(out["batch_summary"]["accepted_count"], 2)
        self.assertEqual(out["batch_summary"]["quarantined_count"], 2)
        self.assertTrue(export_path.is_file())
        recs = out["first_member_recommendations"]
        self.assertEqual(len(recs), 8)
        # Boundary strip_at route and future set_at route must be intercepted.
        intercepted_ids = {r["route_id"] for r in out["first_member_filtered_strips"]}
        self.assertIn("BLD-OVH-OLD-013", intercepted_ids)
        self.assertIn("BLD-SLAB-FUTURE-014", intercepted_ids)

    def test_cli_degraded_diagnostics_all_pass(self) -> None:
        out = run_degraded(db_path=self.tmp_dir / "degraded.sqlite")
        self.assertIn("wall_tilt_deg", out["welford_zero_variance_features"])
        self.assertEqual(out["welford_invalid_count"], 1)
        self.assertAlmostEqual(out["extreme_logit_prob_sum"], 1.0, places=7)
        self.assertEqual(out["boundary_active_ids"], ["BLD-EXACT-SET"])
        self.assertEqual(
            out["boundary_filtered_reasons"]["BLD-EXACT-STRIP"],
            "ROUTE_STRIPPED_AT_BOUNDARY",
        )
        self.assertEqual(
            out["boundary_filtered_reasons"]["BLD-ZERO-WINDOW"],
            "INVALID_RESET_WINDOW",
        )
        self.assertTrue(out["decimal_quota_10_conserved"])
        self.assertTrue(out["stale_optimistic_lock_rejected"])
        self.assertEqual(out["rollback_restored_version"], 1)

    def test_engine_policy_publish_updates_ranking_distribution(self) -> None:
        engine = BoulderRerankEngine(db_path=self.tmp_dir / "engine.sqlite")
        climbers = json.loads(
            (self.project_root / "sample_data" / "climber_sessions_dirty.json").read_text(
                encoding="utf-8"
            )
        )
        first_res = engine.recommend_single(climbers[0])
        self.assertTrue(first_res["accepted"])
        self.assertEqual(first_res["policy_version"], 1)

        mut = engine.publish_policy(
            {
                "angle_ratios": {"slab": "0.10", "vertical": "0.20", "overhang": "0.50", "roof": "0.20"},
                "half_life_days": 7.0,
                "published_by": "setter_lin",
                "note": "Heavy overhang competition cycle",
            },
            expected_version=1,
        )
        self.assertEqual(mut.active_revision.version, 2)
        second_res = engine.recommend_single(climbers[0])
        self.assertEqual(second_res["policy_version"], 2)
        self.assertNotEqual(first_res["config_hash"], second_res["config_hash"])

    def test_http_server_routes_recommend_policy_and_export(self) -> None:
        server = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.tmp_dir / "http.sqlite",
            export_dir=self.tmp_dir / "http_exports",
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(f"{base}/healthz", timeout=3) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["active_policy_version"], 1)

            with urllib.request.urlopen(f"{base}/routes", timeout=3) as resp:
                routes_doc = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(routes_doc["routes"]), 12)

            rec_req = urllib.request.Request(
                f"{base}/api/pipeline/recommend",
                data=json.dumps(
                    {
                        "member_id": "MEM-HTTP-1",
                        "wingspan_cm": 175.0,
                        "max_v_grade": "V4",
                        "flash_v_grade": "V3",
                        "query_time_utc": "2026-12-06T08:00:00Z",
                        "top_k": 8,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(rec_req, timeout=3) as resp:
                rec_out = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(rec_out["accepted"])
                self.assertEqual(len(rec_out["recommendations"]), 8)

            # Test stale optimistic lock returns HTTP 409 Conflict
            stale_req = urllib.request.Request(
                f"{base}/api/policy/publish",
                data=json.dumps(
                    {
                        "expected_version": 99,
                        "policy": {
                            "angle_ratios": {"slab": "0.25", "vertical": "0.25", "overhang": "0.25", "roof": "0.25"}
                        },
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(stale_req, timeout=3)
            self.assertEqual(http_err.exception.code, 409)

            exp_req = urllib.request.Request(
                f"{base}/api/audit/export",
                data=json.dumps({"filename": "api_audit.json"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(exp_req, timeout=3) as resp:
                exp_out = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(exp_out["entry_count"], 1)
                self.assertTrue(Path(exp_out["export_path"]).is_file())
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_entrypoint_eval_command(self) -> None:
        eval_input = self.project_root / "sample_data" / "eval_sessions_dirty.json"
        rc = cli_main(
            [
                "--db-path",
                str(self.tmp_dir / "cli_eval.sqlite"),
                "eval",
                "--input",
                str(eval_input),
            ]
        )
        self.assertEqual(rc, 0)

    def test_e2e_deterministic_replay_identical_recommendations(self) -> None:
        climber = {
            "member_id": "MEM-REPLAY",
            "wingspan_cm": 170.0,
            "max_v_grade": "V4",
            "flash_v_grade": "V3",
            "query_time_utc": "2026-12-06T08:00:00Z",
            "top_k": 8,
        }
        e1 = BoulderRerankEngine(db_path=self.tmp_dir / "r1.sqlite")
        e2 = BoulderRerankEngine(db_path=self.tmp_dir / "r2.sqlite")
        out1 = e1.recommend_single(climber)
        out2 = e2.recommend_single(climber)
        ids1 = [r["route_id"] for r in out1["recommendations"]]
        ids2 = [r["route_id"] for r in out2["recommendations"]]
        self.assertEqual(ids1, ids2)
        self.assertEqual(out1["config_hash"], out2["config_hash"])

    def test_e2e_offline_eval_dirty_dataset(self) -> None:
        engine = BoulderRerankEngine(db_path=self.tmp_dir / "eval_e2e.sqlite")
        sessions = json.loads(
            (self.project_root / "sample_data" / "eval_sessions_dirty.json").read_text(
                encoding="utf-8"
            )
        )
        summary = engine.evaluate_offline_sessions(sessions)
        self.assertEqual(summary.total_sessions, 4)
        self.assertEqual(summary.evaluable_sessions, 1)
        self.assertEqual(summary.empty_relevant_count, 1)
        self.assertEqual(summary.empty_candidates_count, 1)
        self.assertEqual(summary.all_zero_gain_count, 1)


if __name__ == "__main__":
    unittest.main()
