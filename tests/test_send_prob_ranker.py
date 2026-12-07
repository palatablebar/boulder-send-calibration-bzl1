from __future__ import annotations

import math
import unittest
from decimal import Decimal, getcontext

from boulder_gym_rank.send_prob_ranker import (
    RankCandidateInput,
    RankerCalibrationConfig,
    SendProbabilityRankerService,
    shifted_logsumexp,
    shifted_softmax,
    stable_sigmoid,
)


class TestSendProbRanker(unittest.TestCase):
    def test_extreme_logits_shifted_softmax_stability(self) -> None:
        extreme = [500.0, 498.0, -500.0]
        # Verify against high-precision Decimal reference shifted by anchor=500.0.
        getcontext().prec = 50
        anchor = Decimal("500")
        exps = [(Decimal(str(x)) - anchor).exp() for x in extreme]
        denom = sum(exps)
        ref_probs = [float(val / denom) for val in exps]

        probs = shifted_softmax(extreme)
        lse = shifted_logsumexp(extreme)

        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        for p, ref in zip(probs, ref_probs):
            self.assertLess(abs(p - ref), 1e-9)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 500.0 + math.log1p(math.exp(-2.0)), places=9)

    def test_masked_batch_invariance_vs_single(self) -> None:
        svc = SendProbabilityRankerService(
            config=RankerCalibrationConfig(temperature=1.2, config_hash="cfg-v1")
        )
        target = RankCandidateInput(
            route_id="BLD-TARGET",
            wall_angle_type="overhang",
            raw_logit=2.4,
            z_spacing=0.3,
            z_tilt=0.8,
            z_grade_delta=-0.2,
            z_crux_density=0.1,
            z_incut=0.5,
            reach_compatibility=1.05,
            grade_gap=1.0,
            is_preferred_angle=True,
            is_recent_send=False,
            is_valid=True,
        )
        single_res = svc.rank_candidates([target], use_cache=False)

        padded_batch = [
            target,
            RankCandidateInput("PAD-A", "slab", 999.0, 9.0, 9.0, 9.0, 9.0, 9.0, is_valid=False),
            RankCandidateInput("PAD-B", "roof", -999.0, -9.0, 0.0, 0.0, 0.0, 0.0, is_valid=False),
            RankCandidateInput("PAD-NAN", "vertical", float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, is_valid=True),
        ]
        batch_res = svc.rank_candidates(padded_batch, use_cache=False)

        single_item = single_res.scored_candidates[0]
        batch_target = next(c for c in batch_res.scored_candidates if c.route_id == "BLD-TARGET")
        self.assertLess(abs(single_item.calibrated_logit - batch_target.calibrated_logit), 1e-9)
        self.assertLess(abs(single_item.send_probability - batch_target.send_probability), 1e-9)
        self.assertLess(abs(single_item.list_softmax_weight - batch_target.list_softmax_weight), 1e-9)
        for item in batch_res.scored_candidates:
            if item.route_id != "BLD-TARGET":
                self.assertFalse(item.is_valid)
                self.assertEqual(item.list_softmax_weight, 0.0)

    def test_stable_sigmoid_extreme_bounds(self) -> None:
        self.assertEqual(stable_sigmoid(600.0), 1.0)
        self.assertLess(stable_sigmoid(-600.0), 1e-12)
        self.assertGreaterEqual(stable_sigmoid(-600.0), 0.0)
        self.assertAlmostEqual(stable_sigmoid(0.0), 0.5, places=12)

    def test_recent_send_penalty_lowers_rank_score(self) -> None:
        svc = SendProbabilityRankerService()
        fresh = RankCandidateInput("R-FRESH", "vertical", 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, is_recent_send=False)
        repeat = RankCandidateInput("R-REPEAT", "vertical", 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, is_recent_send=True)
        res = svc.rank_candidates([repeat, fresh])
        self.assertEqual(res.scored_candidates[0].route_id, "R-FRESH")
        self.assertGreater(res.scored_candidates[0].send_probability, res.scored_candidates[1].send_probability)

    def test_all_masked_batch_returns_zeros_without_error(self) -> None:
        svc = SendProbabilityRankerService()
        res = svc.rank_candidates(
            [
                RankCandidateInput("P1", "slab", 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, is_valid=False),
                RankCandidateInput("P2", "roof", -10.0, 0.0, 0.0, 0.0, 0.0, 0.0, is_valid=False),
            ]
        )
        self.assertEqual(res.valid_count, 0)
        self.assertEqual(res.masked_count, 2)
        self.assertEqual(res.probability_sum, 0.0)

    def test_cache_hit_and_config_hash_invalidation(self) -> None:
        svc = SendProbabilityRankerService(RankerCalibrationConfig(config_hash="hash-1"))
        cands = [RankCandidateInput("R1", "slab", 1.5, 0.0, 0.0, 0.0, 0.0, 0.0)]
        first = svc.rank_candidates(cands)
        second = svc.rank_candidates(cands)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(svc.cache_size, 1)

        evicted = svc.invalidate_for_config_hash("hash-2")
        self.assertEqual(evicted, 1)
        self.assertEqual(svc.cache_size, 0)
        third = svc.rank_candidates(cands)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "hash-2")

    def test_deterministic_tie_breaking_by_route_id(self) -> None:
        svc = SendProbabilityRankerService()
        a = RankCandidateInput("BLD-A", "slab", 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        b = RankCandidateInput("BLD-B", "slab", 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        res = svc.rank_candidates([b, a])
        self.assertEqual([c.route_id for c in res.scored_candidates], ["BLD-A", "BLD-B"])


if __name__ == "__main__":
    unittest.main()
