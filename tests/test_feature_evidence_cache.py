from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from boulder_gym_rank.rerank_engine import BoulderRerankEngine
from boulder_gym_rank.send_prob_ranker import (
    RankCandidateInput,
    RankerCalibrationConfig,
    SendProbabilityRankerService,
)
from boulder_gym_rank.sqlite_vault import SqliteWalVault


def _candidate(route_id: str, raw_logit: float = 2.0, **z: float) -> RankCandidateInput:
    return RankCandidateInput(
        route_id=route_id,
        wall_angle_type=z.pop("angle", "vertical"),
        raw_logit=raw_logit,
        z_spacing=z.get("z_spacing", 0.0),
        z_tilt=z.get("z_tilt", 0.0),
        z_grade_delta=z.get("z_grade_delta", 0.0),
        z_crux_density=z.get("z_crux_density", 0.0),
        z_incut=z.get("z_incut", 0.0),
    )


class TestSpacingTiltStandardizedScoring(unittest.TestCase):
    def test_spacing_and_tilt_z_terms_change_logit_and_probability(self) -> None:
        svc = SendProbabilityRankerService()
        cfg = RankerCalibrationConfig(
            spacing_weight=0.2, tilt_weight=0.2, config_hash="cfg-z"
        )
        zero = svc.rank_candidates(
            [_candidate("R", z_spacing=0.0, z_tilt=0.0, z_incut=0.5)],
            cfg=cfg,
            use_cache=False,
        ).scored_candidates[0]
        shifted = svc.rank_candidates(
            [_candidate("R", z_spacing=1.0, z_tilt=1.0, z_incut=0.5)],
            cfg=cfg,
            use_cache=False,
        ).scored_candidates[0]
        self.assertGreater(shifted.calibrated_logit, zero.calibrated_logit)
        self.assertGreater(shifted.send_probability, zero.send_probability)
        bd = shifted.factor_contributions
        self.assertAlmostEqual(bd["spacing_z_term"], 0.2, places=10)
        self.assertAlmostEqual(bd["tilt_z_term"], 0.2, places=10)
        # The additive breakdown reconciles with the calibrated logit after temperature.
        reconstructed_raw = sum(
            value
            for key, value in bd.items()
            if key
            in {
                "base_raw_logit",
                "logit_bias",
                "reach_term",
                "spacing_z_term",
                "tilt_z_term",
                "incut_term",
                "crux_density_term",
                "angle_preference_bonus",
                "recent_send_penalty",
                "grade_penalty",
            }
        )
        self.assertAlmostEqual(reconstructed_raw, bd["raw_combined_logit"], places=10)
        self.assertAlmostEqual(
            bd["calibrated_logit"], bd["raw_combined_logit"] / bd["temperature"], places=10
        )
        self.assertEqual(shifted.z_spacing, 1.0)
        self.assertEqual(shifted.z_tilt, 1.0)

    def test_spacing_weight_can_flip_rank_order(self) -> None:
        svc = SendProbabilityRankerService()
        strong_z = [
            _candidate("A", raw_logit=1.0, z_spacing=2.0),
            _candidate("B", raw_logit=1.1, z_spacing=-2.0),
        ]
        neutral_cfg = RankerCalibrationConfig(
            spacing_weight=0.0, tilt_weight=0.0, config_hash="neutral"
        )
        neutral = svc.rank_candidates(strong_z, cfg=neutral_cfg, use_cache=False)
        self.assertEqual([c.route_id for c in neutral.scored_candidates], ["B", "A"])

        weighted_cfg = RankerCalibrationConfig(
            spacing_weight=0.5, tilt_weight=0.0, config_hash="spacing"
        )
        weighted = svc.rank_candidates(strong_z, cfg=weighted_cfg, use_cache=False)
        self.assertEqual([c.route_id for c in weighted.scored_candidates], ["A", "B"])
        self.assertGreater(
            weighted.scored_candidates[0].send_probability,
            weighted.scored_candidates[1].send_probability,
        )

    def test_tilt_weight_moves_order_between_angle_features(self) -> None:
        svc = SendProbabilityRankerService()
        cands = [
            _candidate("T-HIGH", raw_logit=1.0, z_tilt=2.0, angle="overhang"),
            _candidate("T-LOW", raw_logit=1.0, z_tilt=-2.0, angle="slab"),
        ]
        res = svc.rank_candidates(
            cands,
            cfg=RankerCalibrationConfig(spacing_weight=0.0, tilt_weight=0.6, config_hash="tilt"),
            use_cache=False,
        )
        self.assertEqual([c.route_id for c in res.scored_candidates], ["T-HIGH", "T-LOW"])
        terms = {c.route_id: c.factor_contributions["tilt_z_term"] for c in res.scored_candidates}
        self.assertAlmostEqual(terms["T-HIGH"], 1.2, places=9)
        self.assertAlmostEqual(terms["T-LOW"], -1.2, places=9)

    def test_cache_key_distinguishes_normalized_feature_values(self) -> None:
        svc = SendProbabilityRankerService()
        base = _candidate("R1", z_spacing=0.0)
        svc.rank_candidates([base])
        self.assertEqual(svc.cache_size, 1)
        changed = replace(base, z_spacing=0.9)
        second = svc.rank_candidates([changed])
        self.assertFalse(second.cache_hit)
        self.assertEqual(svc.cache_size, 2)
        again = svc.rank_candidates([base])
        self.assertTrue(again.cache_hit)


class TestCatalogFeatureFingerprint(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault = SqliteWalVault(Path(self._tmp.name) / "features.sqlite")
        self.route = {
            "route_id": "R-FP-1",
            "sector": "Hall",
            "wall_angle_type": "vertical",
            "wall_tilt_deg": 4.0,
            "v_grade": 4,
            "hold_spacing_cm": 66.0,
            "hold_incut_score": 0.55,
            "crux_move_count": 6,
            "base_quality_score": 2.0,
            "hold_style": "crimp",
            "setter_id": "setter_lin",
            "set_at": "2026-12-01T00:00:00Z",
            "strip_at": "2027-01-01T00:00:00Z",
            "status": "active",
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_version_bumps_only_when_feature_fingerprint_changes(self) -> None:
        self.vault.upsert_routes([self.route])
        state = self.vault.get_catalog_feature_state()
        self.assertEqual(state["feature_version"], 1)
        first_hash = state["features_hash"]

        # Identical payload: content hash stable, version monotonic unchanged.
        self.vault.upsert_routes([dict(self.route)])
        state = self.vault.get_catalog_feature_state()
        self.assertEqual(state["feature_version"], 1)
        self.assertEqual(state["features_hash"], first_hash)

        # A scoring feature change bumps the version and fingerprint.
        updated = dict(self.route, hold_spacing_cm=88.0)
        self.vault.upsert_routes([updated])
        state = self.vault.get_catalog_feature_state()
        self.assertEqual(state["feature_version"], 2)
        self.assertNotEqual(state["features_hash"], first_hash)


class TestEngineSlipEvidenceAndFeatureInvalidation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.engine = BoulderRerankEngine(db_path=self.tmp_dir / "evidence.sqlite")
        self.climber = {
            "member_id": "MEM-EVIDENCE",
            "wingspan_cm": 175.0,
            "max_v_grade": "V4",
            "flash_v_grade": "V3",
            "preferred_angles": ["vertical"],
            "query_time_utc": "2026-12-06T08:00:00Z",
            "top_k": 8,
        }

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _evidence_by_route(self, out: dict) -> dict[str, dict]:
        return {rec["route_id"]: rec["evidence"] for rec in out["recommendations"]}

    def test_recommendation_slip_exposes_standardized_basis_for_spacing_and_tilt(self) -> None:
        out = self.engine.recommend_single(self.climber)
        self.assertTrue(out["accepted"])
        self.assertEqual(len(out["recommendations"]), 8)
        for rec in out["recommendations"]:
            evidence = rec["evidence"]
            z = evidence["standardized_features"]
            self.assertIn("z_spacing", z)
            self.assertIn("z_tilt", z)
            self.assertTrue(-6.0 <= z["z_spacing"] <= 6.0)
            self.assertTrue(-6.0 <= z["z_tilt"] <= 6.0)
            self.assertIn("支点间距", evidence["basis_text"])
            self.assertIn("岩壁仰角", evidence["basis_text"])
            weights = evidence["applied_weights"]
            contributions = evidence["score_contributions"]
            self.assertAlmostEqual(
                contributions["spacing_z_term"],
                weights["spacing_weight"] * z["z_spacing"],
                places=9,
            )
            self.assertAlmostEqual(
                contributions["tilt_z_term"],
                weights["tilt_weight"] * z["z_tilt"],
                places=9,
            )
            self.assertEqual(evidence["stats_hash"], out["welford_stats_hash"])
            # The slip row itself keeps the diversified ranking fields.
            self.assertGreaterEqual(rec["final_position"], 1)
            self.assertIn("rerank_score", rec)

    def test_route_feature_update_evicts_score_cache_immediately(self) -> None:
        wide = {**self.climber, "top_k": 40}
        first = self.engine.recommend_single(wide)
        self.assertFalse(first["rank_cache_hit"])
        second = self.engine.recommend_single(wide)
        self.assertTrue(second["rank_cache_hit"])
        self.assertGreaterEqual(self.engine.send_ranker.cache_size, 1)
        self.assertEqual(self.engine.send_ranker.feature_version, 1)

        routes = self.engine.load_catalog_routes()
        target_row = next(r for r in routes if r["route_id"] == "BLD-VERT-004")
        old_spacing = float(target_row["hold_spacing_cm"])
        old_anchor = self.engine._mid_anchor_stats
        old_vec = self.engine.welford_norm.build_feature_vector(target_row, 4, is_valid=True)
        old_z_sp = self.engine.welford_norm.transform_single(old_vec, stats=old_anchor).z_vector[0]

        changed = [dict(r) for r in routes]
        next(r for r in changed if r["route_id"] == "BLD-VERT-004")["hold_spacing_cm"] = 96.0

        count = self.engine.upsert_catalog_routes(changed)
        self.assertEqual(count, len(routes))
        # Old score cache is gone synchronously and the invalidation is recorded.
        self.assertEqual(self.engine.send_ranker.cache_size, 0)
        state = self.engine.catalog_feature_state()
        self.assertEqual(state["feature_version"], 2)
        self.assertEqual(state["ranker_feature_version"], 2)
        events = state["feature_invalidation_events"]
        self.assertTrue(events)
        self.assertEqual(events[-1]["feature_version"], 2)
        self.assertGreaterEqual(events[-1]["evicted"], 1)

        refreshed = self.engine.recommend_single(wide)
        self.assertFalse(refreshed["rank_cache_hit"])
        refreshed_ev = self._evidence_by_route(refreshed)
        self.assertIn("BLD-VERT-004", refreshed_ev)
        evidence = refreshed_ev["BLD-VERT-004"]
        self.assertEqual(evidence["raw_features"]["hold_spacing_cm"], 96.0)
        self.assertNotAlmostEqual(evidence["standardized_features"]["z_spacing"], old_z_sp, places=3)
        # The new namespace warms a fresh cache that is then reusable.
        again = self.engine.recommend_single(wide)
        self.assertTrue(again["rank_cache_hit"])
        self.assertNotEqual(old_spacing, 96.0)

    def test_policy_spacing_weight_propagates_to_evidence_contribution(self) -> None:
        wide = {**self.climber, "top_k": 40}
        before = self.engine.recommend_single(wide)
        before_ev = self._evidence_by_route(before)
        target_route = next(
            rid for rid, ev in before_ev.items() if abs(ev["standardized_features"]["z_spacing"]) > 0.2
        )
        z_before = before_ev[target_route]["standardized_features"]["z_spacing"]
        term_before = before_ev[target_route]["score_contributions"]["spacing_z_term"]
        self.assertAlmostEqual(term_before, 0.18 * z_before, places=9)

        active = self.engine.get_active_policy()
        mut = self.engine.publish_policy(
            {
                "angle_ratios": {
                    "slab": "0.25",
                    "vertical": "0.35",
                    "overhang": "0.25",
                    "roof": "0.15",
                },
                "spacing_weight": 1.0,
                "tilt_weight": 0.0,
                "published_by": "test_setter",
                "note": "Heavy spacing sensitivity probe",
            },
            expected_version=active.version,
        )
        self.assertEqual(mut.active_revision.version, active.version + 1)
        after = self.engine.recommend_single(wide)
        after_ev = self._evidence_by_route(after)
        self.assertIn(target_route, after_ev)
        term_after = after_ev[target_route]["score_contributions"]["spacing_z_term"]
        self.assertAlmostEqual(
            term_after, 1.0 * after_ev[target_route]["standardized_features"]["z_spacing"], places=9
        )
        # Same standardized z (catalog unchanged); contribution scales with the new weight.
        self.assertAlmostEqual(
            after_ev[target_route]["standardized_features"]["z_spacing"], z_before, places=9
        )
        self.assertAlmostEqual(term_after, term_before * (1.0 / 0.18), places=6)


if __name__ == "__main__":
    unittest.main()
