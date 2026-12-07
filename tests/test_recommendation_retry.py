from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from boulder_gym_rank.rerank_engine import BoulderRerankEngine
from boulder_gym_rank.web_api import create_server


SAMPLE_CLIMBERS = json.loads(
    (Path(__file__).resolve().parents[1] / "sample_data" / "climber_sessions_dirty.json").read_text(
        encoding="utf-8"
    )
)


def corrected_bad_member() -> dict:
    fixed = dict(SAMPLE_CLIMBERS[2])  # MEM-BAD-9001: bad timestamp + V22 + extreme wingspan
    fixed.update(
        {
            "wingspan_cm": 175.0,
            "max_v_grade": "V4",
            "flash_v_grade": "V3",
            "query_time_utc": "2026-12-06T08:00:00Z",
            "top_k": 8,
        }
    )
    return fixed


class TestRecommendationBatchRetryLedger(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.engine = BoulderRerankEngine(db_path=self.tmp_dir / "retry.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_batch_then_single_retry_accounts_once_and_keeps_original_anomalies(self) -> None:
        rec_id = "REC-RETRY-CORE"
        batch = self.engine.recommend_batch(SAMPLE_CLIMBERS, recommendation_id=rec_id)

        self.assertEqual(batch["recommendation_id"], rec_id)
        self.assertEqual(batch["batch_status"], "PARTIAL")
        self.assertEqual(batch["processed_count"], 4)
        self.assertEqual(batch["accepted_count"], 2)
        self.assertEqual(batch["quarantined_count"], 2)

        # Only the two accepted members were booked into the ledger during the batch.
        all_entries = self.engine.rank_logger.list_entries(limit=1000)
        self.assertEqual(len(all_entries), 2)
        rec_entries = self.engine.rank_logger.list_entries_by_recommendation(rec_id)
        self.assertEqual(
            {e.member_id for e in rec_entries}, {"MEM-1042", "MEM-2088"}
        )
        self.assertTrue(all(e.run_kind == "BATCH" for e in rec_entries))

        # Original batch anomalies (including the quarantined rows) are persisted verbatim.
        view = self.engine.get_recommendation_batch(rec_id)
        bad_anomalies = [a for a in view["original_anomalies"] if a["member_id"] == "MEM-BAD-9001"]
        self.assertTrue(any(a["reason_code"] == "MALFORMED_TIMESTAMP" for a in bad_anomalies))
        row3_anomalies = [a for a in view["original_anomalies"] if a["member_id"] == "ROW-3"]
        self.assertTrue(any(a["reason_code"] == "EMPTY_MEMBER_ID" for a in row3_anomalies))
        anomaly_count = len(view["original_anomalies"])
        self.assertEqual(anomaly_count, 4)
        member_status = {m["member_id"]: m["status"] for m in view["members"]}
        self.assertEqual(member_status["MEM-BAD-9001"], "QUARANTINED")
        self.assertEqual(member_status["ROW-3"], "QUARANTINED")

        # Single-person retry of the corrected previously-quarantined member.
        retry = self.engine.recommend_retry(rec_id, corrected_bad_member())
        self.assertTrue(retry["accepted"], retry)
        self.assertEqual(retry["member_id"], "MEM-BAD-9001")
        self.assertEqual(retry["run_kind"], "RETRY")
        self.assertFalse(retry["ledger_deduplicated"])
        self.assertEqual(retry["retry"]["retry_attempt"], 1)
        self.assertFalse(retry["retry"]["ledger_deduplicated"])
        self.assertEqual(retry["retry"]["accounting_key"], f"{rec_id}:MEM-BAD-9001")

        # Exactly one new ledger row is booked for the first successful retry.
        self.assertEqual(len(self.engine.rank_logger.list_entries(limit=1000)), 3)
        rec_entries = self.engine.rank_logger.list_entries_by_recommendation(rec_id)
        self.assertIn(
            ("MEM-BAD-9001", "RETRY"),
            {(e.member_id, e.run_kind) for e in rec_entries},
        )

        # The original batch anomalies are still there, untouched.
        view_after = self.engine.get_recommendation_batch(rec_id)
        self.assertEqual(len(view_after["original_anomalies"]), anomaly_count)
        self.assertTrue(
            any(a["reason_code"] == "MALFORMED_TIMESTAMP" for a in view_after["original_anomalies"])
        )

        # Repeating the same single retry hits the idempotency key: no second accounting.
        retry_again = self.engine.recommend_retry(rec_id, corrected_bad_member())
        self.assertTrue(retry_again["retry"]["ledger_deduplicated"])
        self.assertEqual(retry_again["audit_id"], retry["audit_id"])
        self.assertEqual(retry_again["retry"]["retry_attempt"], 2)
        self.assertEqual(len(self.engine.rank_logger.list_entries(limit=1000)), 3)

        # Retrying a member that was already accepted in the batch also deduplicates to
        # the original BATCH audit row instead of booking a duplicate.
        first_accepted = batch["results"][0]
        self.assertEqual(first_accepted["member_id"], "MEM-1042")
        retry_accepted = self.engine.recommend_retry(rec_id, SAMPLE_CLIMBERS[0])
        self.assertTrue(retry_accepted["retry"]["ledger_deduplicated"])
        self.assertEqual(retry_accepted["audit_id"], first_accepted["audit_id"])
        self.assertEqual(len(self.engine.rank_logger.list_entries(limit=1000)), 3)

        # A still-invalid retry is recorded as a quarantine event without ledger growth.
        bad_retry = self.engine.recommend_retry(rec_id, SAMPLE_CLIMBERS[2])
        self.assertFalse(bad_retry["accepted"])
        self.assertEqual(bad_retry["retry"]["outcome"], "QUARANTINED")
        self.assertEqual(len(self.engine.rank_logger.list_entries(limit=1000)), 3)

        final_view = self.engine.get_recommendation_batch(rec_id)
        outcomes = [
            (e["member_id"], e["retry_attempt"], e["outcome"], e["ledger_deduplicated"])
            for e in final_view["retry_events"]
        ]
        self.assertIn(("MEM-BAD-9001", 1, "ACCEPTED", False), outcomes)
        self.assertIn(("MEM-BAD-9001", 2, "ACCEPTED", True), outcomes)
        self.assertIn(("MEM-1042", 1, "ACCEPTED", True), outcomes)
        self.assertTrue(any(e["outcome"] == "QUARANTINED" for e in final_view["retry_events"]))

        # Re-submitting the whole batch under the same id is a replay, not a second run.
        replay = self.engine.recommend_batch(SAMPLE_CLIMBERS, recommendation_id=rec_id)
        self.assertTrue(replay["replayed"])
        self.assertEqual(len(self.engine.rank_logger.list_entries(limit=1000)), 3)

    def test_retry_unknown_recommendation_raises_lookup(self) -> None:
        with self.assertRaises(LookupError):
            self.engine.recommend_retry("REC-DOES-NOT-EXIST", corrected_bad_member())

    def test_plain_single_recommendations_remain_non_idempotent(self) -> None:
        climber = {
            "member_id": "MEM-PLAIN",
            "wingspan_cm": 172.0,
            "max_v_grade": "V3",
            "query_time_utc": "2026-12-06T08:00:00Z",
            "top_k": 5,
        }
        first = self.engine.recommend_single(climber)
        second = self.engine.recommend_single(climber)
        self.assertNotEqual(first["audit_id"], second["audit_id"])
        self.assertEqual(len(self.engine.rank_logger.list_entries(limit=1000)), 2)


class TestRecommendationRetryHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.tmp_dir / "http_retry.sqlite",
            export_dir=self.tmp_dir / "exports",
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self._tmp.cleanup()

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(f"{self.base}{path}", timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_http_batch_view_path_style_retry_and_list(self) -> None:
        valid = {
            "member_id": "MEM-HTTP-OK",
            "wingspan_cm": 176.0,
            "max_v_grade": "V4",
            "query_time_utc": "2026-12-06T08:00:00Z",
            "top_k": 6,
        }
        bad = {
            "member_id": "MEM-HTTP-BAD",
            "max_v_grade": "V99",
            "query_time_utc": "not-a-time",
        }
        batch = self._post(
            "/api/recommendations/batch",
            {"recommendation_id": "REC-HTTP-FLOW", "climbers": [valid, bad]},
        )
        self.assertEqual(batch["recommendation_id"], "REC-HTTP-FLOW")
        self.assertEqual(batch["accepted_count"], 1)
        self.assertEqual(batch["quarantined_count"], 1)

        view = self._get("/api/recommendations/REC-HTTP-FLOW")
        self.assertEqual(
            {m["member_id"]: m["status"] for m in view["members"]},
            {"MEM-HTTP-OK": "ACCEPTED", "MEM-HTTP-BAD": "QUARANTINED"},
        )
        self.assertTrue(
            any(a["reason_code"] in {"MALFORMED_TIMESTAMP", "OUT_OF_RANGE_V_GRADE"}
                for a in view["original_anomalies"]
                if a["member_id"] == "MEM-HTTP-BAD")
        )

        fixed_bad = {
            "member_id": "MEM-HTTP-BAD",
            "wingspan_cm": 170.0,
            "max_v_grade": "V3",
            "query_time_utc": "2026-12-06T08:00:00Z",
            "top_k": 6,
        }
        # Path-style retry endpoint.
        retry = self._post("/api/recommendations/REC-HTTP-FLOW/retry", {"climber": fixed_bad})
        self.assertTrue(retry["accepted"], retry)
        self.assertFalse(retry["retry"]["ledger_deduplicated"])
        self.assertEqual(len(retry["recommendations"]), 6)
        self.assertIn("evidence", retry["recommendations"][0])

        # Body-style retry endpoint with the same idempotency key dedupes.
        retry_dup = self._post(
            "/api/recommendations/retry",
            {"recommendation_id": "REC-HTTP-FLOW", "climber": fixed_bad},
        )
        self.assertTrue(retry_dup["retry"]["ledger_deduplicated"])

        listing = self._get("/api/recommendations?limit=10")
        ids = [b["recommendation_id"] for b in listing["recommendation_batches"]]
        self.assertIn("REC-HTTP-FLOW", ids)

        cohorts = self._get("/api/baseline/cohorts")
        self.assertIn("cohorts", cohorts)
        state = self._get("/api/catalog/feature-state")
        self.assertGreaterEqual(state["feature_version"], 1)

        # Unknown batch id on GET maps to HTTP 404 (LookupError -> NOT_FOUND).
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/api/recommendations/REC-DOES-NOT-EXIST")
        self.assertEqual(ctx.exception.code, 404)

    def test_engine_aliases_resolve_to_retry_and_view(self) -> None:
        engine = BoulderRerankEngine(db_path=self.tmp_dir / "alias.sqlite")
        batch = engine.recommend_batch(
            [
                {
                    "member_id": "MEM-ALIAS",
                    "wingspan_cm": 172.0,
                    "max_v_grade": "V3",
                    "query_time_utc": "2026-12-06T08:00:00Z",
                    "top_k": 5,
                }
            ],
            recommendation_id="REC-ALIAS",
        )
        self.assertEqual(batch["accepted_count"], 1)
        self.assertEqual(engine.get_recommendation("REC-ALIAS")["recommendation_id"], "REC-ALIAS")
        self.assertEqual(
            [b["recommendation_id"] for b in engine.list_recommendations()],
            ["REC-ALIAS"],
        )
        # Retry the already-accepted member through the alias -> idempotent dedup.
        retry = engine.retry_member(
            "REC-ALIAS",
            {
                "member_id": "MEM-ALIAS",
                "wingspan_cm": 172.0,
                "max_v_grade": "V3",
                "query_time_utc": "2026-12-06T08:00:00Z",
                "top_k": 5,
            },
        )
        self.assertTrue(retry["retry"]["ledger_deduplicated"])
        self.assertEqual(len(engine.rank_logger.list_entries(limit=100)), 1)


if __name__ == "__main__":
    unittest.main()
