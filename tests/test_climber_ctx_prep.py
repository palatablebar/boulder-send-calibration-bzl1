from __future__ import annotations

import unittest

from boulder_gym_rank.climber_ctx_prep import ClimberContextPrepService, ClimberRequest


class TestClimberCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ClimberContextPrepService(default_query_time_utc="2026-12-06T08:00:00Z")

    def test_valid_request_normalization_and_derived_band(self) -> None:
        req = ClimberRequest(
            member_id="MEM-101",
            wingspan_cm="178.0cm",
            ape_index_cm=4.0,
            max_v_grade=" v5+ ",
            flash_v_grade="V4",
            session_fatigue_ratio=0.2,
            preferred_angles=("Overhang", "SLAB", "overhang"),
            recent_sends=("BLD-1", "BLD-1", "BLD-2"),
            query_time_utc="2026-12-06T16:00:00+08:00",
            top_k=10,
        )
        res = self.service.prepare_batch([req])
        self.assertEqual(res.accepted_count, 1)
        self.assertEqual(res.quarantined_count, 0)
        ctx = res.contexts[0]
        self.assertEqual(ctx.member_id, "MEM-101")
        self.assertEqual(ctx.max_v_grade, 5)
        self.assertEqual(ctx.flash_v_grade, 4)
        self.assertEqual(ctx.target_min_v, 3)
        self.assertEqual(ctx.target_max_v, 7)
        self.assertEqual(ctx.query_time_utc, "2026-12-06T08:00:00Z")
        self.assertEqual(ctx.preferred_angles, ("overhang", "slab"))
        self.assertEqual(ctx.recent_send_ids, frozenset({"BLD-1", "BLD-2"}))

    def test_sentinel_wingspan_falls_back_with_warning(self) -> None:
        res = self.service.prepare_batch(
            [
                {
                    "member_id": "MEM-102",
                    "wingspan_cm": "N/A",
                    "ape_index_cm": "unknown",
                    "max_v_grade": "V4",
                    "flash_v_grade": "V3",
                }
            ]
        )
        self.assertEqual(res.accepted_count, 1)
        ctx = res.contexts[0]
        self.assertAlmostEqual(ctx.wingspan_cm, 172.0)
        self.assertIn("WINGSPAN_SENTINEL_FALLBACK", ctx.warnings)
        codes = {a.reason_code for a in res.isolated_anomalies}
        self.assertIn("MISSING_WINGSPAN_FALLBACK", codes)

    def test_empty_member_id_quarantined(self) -> None:
        res = self.service.prepare_batch([{"member_id": "   ", "max_v_grade": "V3"}])
        self.assertEqual(res.accepted_count, 0)
        self.assertEqual(res.quarantined_count, 1)
        self.assertEqual(res.isolated_anomalies[0].reason_code, "EMPTY_MEMBER_ID")

    def test_out_of_range_v_grade_quarantined(self) -> None:
        res = self.service.prepare_batch(
            [{"member_id": "MEM-103", "max_v_grade": "V19", "query_time_utc": "2026-12-06T08:00:00Z"}]
        )
        self.assertEqual(res.accepted_count, 0)
        self.assertEqual(res.quarantined_member_ids, ("MEM-103",))
        self.assertEqual(res.isolated_anomalies[0].reason_code, "OUT_OF_RANGE_V_GRADE")

    def test_malformed_timestamp_quarantined(self) -> None:
        res = self.service.prepare_batch(
            [{"member_id": "MEM-104", "max_v_grade": "V3", "query_time_utc": "2026/99/99"}]
        )
        self.assertEqual(res.accepted_count, 0)
        self.assertEqual(res.isolated_anomalies[0].reason_code, "MALFORMED_TIMESTAMP")

    def test_strict_wingspan_quarantine_and_soft_clamp(self) -> None:
        strict_svc = ClimberContextPrepService(strict_wingspan_quarantine=True)
        res_strict = strict_svc.prepare_batch([{"member_id": "MEM-105", "wingspan_cm": 310.0, "max_v_grade": "V3"}])
        self.assertEqual(res_strict.quarantined_count, 1)
        self.assertEqual(res_strict.isolated_anomalies[0].reason_code, "INVALID_WINGSPAN")

        res_soft = self.service.prepare_batch([{"member_id": "MEM-105", "wingspan_cm": 310.0, "max_v_grade": "V3"}])
        self.assertEqual(res_soft.accepted_count, 1)
        self.assertEqual(res_soft.contexts[0].wingspan_cm, 235.0)

    def test_corrupt_history_and_v_range_parsing(self) -> None:
        res = self.service.prepare_batch(
            [
                {
                    "member_id": "MEM-106",
                    "max_v_grade": "V4-V6",
                    "flash_v_grade": "VB",
                    "recent_sends": ["", None, "null", "BLD-7"],
                    "preferred_angles": ["bogus_wall", "roof"],
                }
            ]
        )
        self.assertEqual(res.accepted_count, 1)
        ctx = res.contexts[0]
        self.assertEqual(ctx.max_v_grade, 5)
        self.assertEqual(ctx.flash_v_grade, 0)
        self.assertEqual(ctx.recent_send_ids, frozenset({"BLD-7"}))
        self.assertEqual(ctx.preferred_angles, ("roof",))
        codes = {a.reason_code for a in res.isolated_anomalies}
        self.assertIn("CORRUPT_HISTORY_ITEM", codes)
        self.assertIn("UNKNOWN_WALL_ANGLE", codes)


if __name__ == "__main__":
    unittest.main()
