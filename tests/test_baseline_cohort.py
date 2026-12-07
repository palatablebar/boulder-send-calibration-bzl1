from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from boulder_gym_rank.baseline_cohort import (
    KIND_PERSONAL_SHRUNK,
    KIND_SHARED_GRADE_COHORT,
    KIND_SHARED_MID_ANCHOR,
    REASON_COHORT_FALLBACK_MID,
    REASON_PERSONAL_SUFFICIENT,
    REASON_SHARED_GRADE_COHORT,
    REASON_SHARED_MID_ANCHOR,
    STRATEGY_GRADE_BAND,
    BaselineCohortService,
    grade_band_for,
)
from boulder_gym_rank.hold_welford_norm import HoldWelfordNormService
from boulder_gym_rank.rerank_engine import BoulderRerankEngine


class TestGradeBands(unittest.TestCase):
    def test_grade_bucket_boundaries(self) -> None:
        self.assertEqual(grade_band_for(0).band_key, "beginner")
        self.assertEqual(grade_band_for(2).band_key, "beginner")
        self.assertEqual(grade_band_for(3).band_key, "intermediate")
        self.assertTrue(grade_band_for(4).is_mid_anchor_band)
        self.assertEqual(grade_band_for(5).band_key, "intermediate")
        self.assertEqual(grade_band_for(6).band_key, "advanced")
        self.assertEqual(grade_band_for(9).band_key, "advanced")
        self.assertEqual(grade_band_for(10).band_key, "expert")
        self.assertEqual(grade_band_for(14).band_key, "expert")


class TestMidGradeAnchorFit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.engine = BoulderRerankEngine(db_path=self.tmp_dir / "cohort.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_anchor_stats_fitted_only_on_intermediate_v3_v5_routes(self) -> None:
        routes = self.engine.load_catalog_routes()
        mid_routes = [r for r in routes if 3 <= int(r["v_grade"]) <= 5]
        anchor = self.engine.baseline_cohort.build_anchor_stats(routes)
        self.assertEqual(anchor.count, len(mid_routes))
        # Mean spacing must equal the mid-band-only arithmetic mean (Welford is exact here).
        mid_spacing = [float(r["hold_spacing_cm"]) for r in mid_routes]
        self.assertAlmostEqual(anchor.means[0], sum(mid_spacing) / len(mid_spacing), places=6)
        mid_tilt = [float(r["wall_tilt_deg"]) for r in mid_routes]
        self.assertAlmostEqual(anchor.means[1], sum(mid_tilt) / len(mid_tilt), places=6)

        # The old all-catalog fit would include V2/V6 routes and produce a different hash.
        all_svc = HoldWelfordNormService()
        all_stats = all_svc.fit_freeze(
            [all_svc.build_feature_vector(r, 4, is_valid=True) for r in routes]
        )
        self.assertEqual(all_stats.count, len(routes))
        self.assertNotEqual(anchor.stats_hash, all_stats.stats_hash)

    def test_engine_uses_mid_anchor_hash_for_sparse_members(self) -> None:
        climber = {
            "member_id": "MEM-ANCHOR",
            "wingspan_cm": 174.0,
            "max_v_grade": "V4",
            "query_time_utc": "2026-12-06T08:00:00Z",
            "top_k": 5,
            "send_sample_count": 2,
        }
        out = self.engine.recommend_single(climber)
        self.assertTrue(out["accepted"])
        self.assertEqual(out["baseline"]["baseline_kind"], KIND_SHARED_MID_ANCHOR)
        self.assertTrue(out["baseline"]["baseline_id"].startswith("mid-anchor:V3-V5:"))
        self.assertEqual(out["baseline"]["stats_hash"], out["welford_stats_hash"])
        evidence = out["recommendations"][0]["evidence"]
        self.assertEqual(evidence["feature_fit_population"], "mid_grade_routes_V3-V5")
        self.assertIn("中级 V3-V5", evidence["basis_text"])


class TestCohortDecisionRule(unittest.TestCase):
    def test_sparse_members_any_grade_share_mid_anchor(self) -> None:
        svc = BaselineCohortService(HoldWelfordNormService())
        low_mid = svc.resolve_assignment(member_id="M1", max_v_grade=4, sample_count=2, persist=False)
        low_high = svc.resolve_assignment(member_id="M2", max_v_grade=8, sample_count=0, persist=False)
        self.assertEqual(low_mid.baseline_kind, KIND_SHARED_MID_ANCHOR)
        self.assertEqual(low_high.baseline_kind, KIND_SHARED_MID_ANCHOR)
        self.assertEqual(low_mid.cohort_key, "cohort:mid-grade-anchor")
        self.assertEqual(low_high.cohort_key, "cohort:mid-grade-anchor")
        self.assertEqual(low_mid.baseline_id, low_high.baseline_id)
        self.assertEqual(low_mid.reason_code, REASON_SHARED_MID_ANCHOR)
        self.assertLess(low_mid.sample_count, low_mid.personal_min_samples)

    def test_threshold_boundary_enables_personal_baseline(self) -> None:
        svc = BaselineCohortService(HoldWelfordNormService(), personal_min_samples=20)
        below = svc.resolve_assignment(member_id="M0", max_v_grade=4, sample_count=19, persist=False)
        at = svc.resolve_assignment(member_id="M20", max_v_grade=4, sample_count=20, persist=False)
        self.assertEqual(below.baseline_kind, KIND_SHARED_MID_ANCHOR)
        self.assertEqual(at.baseline_kind, KIND_PERSONAL_SHRUNK)
        self.assertEqual(at.reason_code, REASON_PERSONAL_SUFFICIENT)
        self.assertEqual(at.cohort_key, "personal:M20")

    def test_grade_band_strategy_groups_same_band_sparse_members(self) -> None:
        svc = BaselineCohortService(HoldWelfordNormService(), strategy=STRATEGY_GRADE_BAND)
        a = svc.resolve_assignment(member_id="M7", max_v_grade=7, sample_count=1, persist=False)
        b = svc.resolve_assignment(member_id="M9", max_v_grade=9, sample_count=3, persist=False)
        c = svc.resolve_assignment(member_id="M4", max_v_grade=4, sample_count=1, persist=False)
        self.assertEqual(a.baseline_kind, KIND_SHARED_GRADE_COHORT)
        self.assertEqual(a.cohort_key, "cohort:advanced")
        self.assertEqual(a.cohort_key, b.cohort_key)
        self.assertEqual(a.reason_code, REASON_SHARED_GRADE_COHORT)
        # The standing mid band always uses the mid anchor even under grade-band strategy.
        self.assertEqual(c.baseline_kind, KIND_SHARED_MID_ANCHOR)

    def test_band_cohort_falls_back_to_mid_anchor_when_routes_sparse(self) -> None:
        svc = BaselineCohortService(
            HoldWelfordNormService(), strategy=STRATEGY_GRADE_BAND, min_band_routes=2
        )
        routes = [
            {"route_id": "MID-1", "v_grade": 4, "hold_spacing_cm": 66.0, "wall_tilt_deg": 3.0,
             "hold_incut_score": 0.6, "crux_move_count": 6, "is_valid": True},
            {"route_id": "MID-2", "v_grade": 5, "hold_spacing_cm": 72.0, "wall_tilt_deg": 10.0,
             "hold_incut_score": 0.5, "crux_move_count": 7, "is_valid": True},
            {"route_id": "ADV-1", "v_grade": 8, "hold_spacing_cm": 90.0, "wall_tilt_deg": 40.0,
             "hold_incut_score": 0.5, "crux_move_count": 9, "is_valid": True},
        ]
        anchor = svc.build_anchor_stats(routes)
        assignment = svc.resolve_assignment(member_id="M8", max_v_grade=8, sample_count=2, persist=False)
        finalized, stats = svc.materialize_stats(
            assignment, routes, anchor, persist=False
        )
        self.assertEqual(finalized.reason_code, REASON_COHORT_FALLBACK_MID)
        self.assertEqual(stats.stats_hash, anchor.stats_hash)

    def test_personal_baseline_is_shrunk_toward_anchor_and_deterministic(self) -> None:
        svc = BaselineCohortService(HoldWelfordNormService(), prior_strength=12.0)
        routes = [
            {"route_id": "MID-1", "v_grade": 4, "hold_spacing_cm": 60.0, "wall_tilt_deg": 0.0,
             "hold_incut_score": 0.8, "crux_move_count": 5, "is_valid": True},
            {"route_id": "MID-2", "v_grade": 4, "hold_spacing_cm": 80.0, "wall_tilt_deg": 20.0,
             "hold_incut_score": 0.4, "crux_move_count": 8, "is_valid": True},
            {"route_id": "HIST-1", "v_grade": 6, "hold_spacing_cm": 100.0, "wall_tilt_deg": 55.0,
             "hold_incut_score": 0.3, "crux_move_count": 10, "is_valid": True},
        ]
        anchor = svc.build_anchor_stats(routes)
        assignment = svc.resolve_assignment(member_id="RICH", max_v_grade=6, sample_count=40, persist=False)
        finalized, stats = svc.materialize_stats(
            assignment, routes, anchor, personal_route_ids=["HIST-1"], persist=False
        )
        self.assertEqual(finalized.baseline_kind, KIND_PERSONAL_SHRUNK)
        self.assertNotEqual(stats.stats_hash, anchor.stats_hash)
        # Shrink weight n/(n+k) = 40/52; spacing mean must sit between personal (100) and anchor (~80).
        self.assertGreater(stats.means[0], anchor.means[0])
        self.assertLess(stats.means[0], 100.0)
        # Determinism: repeating yields identical hash.
        _, stats_again = svc.materialize_stats(
            assignment, routes, anchor, personal_route_ids=["HIST-1"], persist=False
        )
        self.assertEqual(stats.stats_hash, stats_again.stats_hash)

    def test_sample_count_extraction_precedence(self) -> None:
        self.assertEqual(
            BaselineCohortService.sample_count_from_payload({"send_sample_count": 7}), 7
        )
        self.assertEqual(
            BaselineCohortService.sample_count_from_payload({"sample_count": "12"}), 12
        )
        # Explicit counter wins over history list and recent sends.
        self.assertEqual(
            BaselineCohortService.sample_count_from_payload(
                {"send_sample_count": 3, "send_history": [1, 2, 3, 4], "recent_sends": ["a"]}
            ),
            3,
        )
        # recent_sends are deduplicated and sentinel tokens ignored.
        self.assertEqual(
            BaselineCohortService.sample_count_from_payload(
                {"recent_sends": ["BLD-1", "BLD-1", "", None, "unknown"]}
            ),
            1,
        )
        class _Ctx:
            recent_send_ids = frozenset({"BLD-1", "BLD-2"})
        self.assertEqual(
            BaselineCohortService.sample_count_from_payload({}, _Ctx()), 2
        )


class TestEngineCohortRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.engine = BoulderRerankEngine(db_path=self.tmp_dir / "registry.sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_batch_sparse_members_share_one_persisted_cohort(self) -> None:
        climbers = [
            {
                "member_id": "MEM-SHARE-1",
                "wingspan_cm": 175.0,
                "max_v_grade": "V4",
                "query_time_utc": "2026-12-06T08:00:00Z",
                "top_k": 5,
                "send_sample_count": 3,
            },
            {
                "member_id": "MEM-SHARE-2",
                "wingspan_cm": 168.0,
                "max_v_grade": "V5",
                "query_time_utc": "2026-12-06T08:00:00Z",
                "top_k": 5,
                "send_sample_count": 8,
            },
        ]
        batch = self.engine.recommend_batch(climbers, recommendation_id="REC-COHORT-SHARE")
        self.assertEqual(batch["accepted_count"], 2)
        b1, b2 = batch["results"]
        self.assertEqual(b1["baseline"]["baseline_id"], b2["baseline"]["baseline_id"])
        self.assertEqual(b1["baseline"]["stats_hash"], b2["baseline"]["stats_hash"])

        view = self.engine.list_baseline_cohorts()
        cohort = next(c for c in view["cohorts"] if c["cohort_key"] == "cohort:mid-grade-anchor")
        self.assertGreaterEqual(cohort["member_count"], 2)
        self.assertIn("MEM-SHARE-1", cohort["member_ids"])
        self.assertIn("MEM-SHARE-2", cohort["member_ids"])
        # The decision policy is exposed for the recommendation desk.
        self.assertEqual(view["policy"]["mid_grade_band"], "V3-V5")
        self.assertEqual(view["policy"]["personal_min_samples"], 20)

    def test_rich_member_gets_personal_baseline_on_slip(self) -> None:
        climber = {
            "member_id": "MEM-RICH-TEST",
            "wingspan_cm": 182.0,
            "max_v_grade": "V5",
            "query_time_utc": "2026-12-06T08:00:00Z",
            "top_k": 5,
            "send_sample_count": 34,
            "send_history": ["BLD-VERT-004", "BLD-VERT-005", "BLD-OVH-008"],
        }
        out = self.engine.recommend_single(climber)
        self.assertTrue(out["accepted"])
        self.assertEqual(out["baseline"]["baseline_kind"], KIND_PERSONAL_SHRUNK)
        self.assertEqual(out["baseline"]["reason_code"], REASON_PERSONAL_SUFFICIENT)
        for rec in out["recommendations"]:
            self.assertEqual(rec["evidence"]["baseline_kind"], KIND_PERSONAL_SHRUNK)
            self.assertEqual(rec["evidence"]["stats_hash"], out["baseline"]["stats_hash"])


if __name__ == "__main__":
    unittest.main()
