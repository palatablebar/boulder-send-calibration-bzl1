from __future__ import annotations

import math
import unittest

from boulder_gym_rank.climb_ndcg_eval import (
    ALL_ZERO_GAINS,
    EMPTY_CANDIDATES,
    EMPTY_RELEVANT,
    EVAL_OK,
    ClimbNdcgEvalService,
    EvalSessionCase,
)


class TestClimbNdcgEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ClimbNdcgEvalService(total_angle_categories=4)

    def test_empty_candidates_and_empty_relevant_safe_return(self) -> None:
        empty_cand = self.svc.evaluate_session(
            EvalSessionCase(
                session_id="S-EMPTY-CAND",
                ranked_route_ids=(),
                ranked_angle_types=(),
                relevant_sends={"BLD-1": 2.0},
                k=5,
            )
        )
        self.assertEqual(empty_cand.status_code, EMPTY_CANDIDATES)
        self.assertEqual(empty_cand.ndcg_at_k, 0.0)
        self.assertEqual(empty_cand.mrr, 0.0)
        self.assertTrue(empty_cand.zero_div_guarded)

        empty_rel = self.svc.evaluate_session(
            EvalSessionCase(
                session_id="S-EMPTY-REL",
                ranked_route_ids=("BLD-1", "BLD-2"),
                ranked_angle_types=("slab", "vertical"),
                relevant_sends={},
                k=5,
            )
        )
        self.assertEqual(empty_rel.status_code, EMPTY_RELEVANT)
        self.assertEqual(empty_rel.ndcg_at_k, 0.0)
        self.assertEqual(empty_rel.mrr, 0.0)
        self.assertTrue(empty_rel.zero_div_guarded)
        self.assertAlmostEqual(empty_rel.angle_coverage_ratio, 0.5, places=6)

    def test_all_zero_gains_safe_return(self) -> None:
        metric = self.svc.evaluate_session(
            {
                "session_id": "S-ZERO-GAIN",
                "ranked_route_ids": ["BLD-1", "BLD-2"],
                "ranked_angle_types": ["slab", "overhang"],
                "relevant_sends": {"BLD-1": 0.0, "BLD-2": 0.0},
                "k": 5,
            }
        )
        self.assertEqual(metric.status_code, ALL_ZERO_GAINS)
        self.assertEqual(metric.ndcg_at_k, 0.0)
        self.assertTrue(metric.zero_div_guarded)

    def test_ideal_ranking_yields_ndcg_and_mrr_one(self) -> None:
        metric = self.svc.evaluate_session(
            EvalSessionCase(
                session_id="S-IDEAL",
                ranked_route_ids=("BLD-A", "BLD-B", "BLD-C", "BLD-D"),
                ranked_angle_types=("slab", "vertical", "overhang", "roof"),
                relevant_sends={"BLD-A": 2.0, "BLD-B": 1.0},
                k=4,
            )
        )
        self.assertEqual(metric.status_code, EVAL_OK)
        self.assertAlmostEqual(metric.ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(metric.mrr, 1.0, places=6)
        self.assertAlmostEqual(metric.angle_coverage_ratio, 1.0, places=6)
        self.assertAlmostEqual(metric.angle_entropy, 2.0, places=6)
        self.assertEqual(metric.max_consecutive_angle, 1)

    def test_duplicate_ranked_ids_do_not_inflate_ndcg(self) -> None:
        metric = self.svc.evaluate_session(
            EvalSessionCase(
                session_id="S-DUP",
                ranked_route_ids=("BLD-A", "BLD-A", "BLD-B"),
                ranked_angle_types=("slab", "slab", "vertical"),
                relevant_sends={"BLD-A": 2.0, "BLD-B": 2.0},
                k=3,
            )
        )
        self.assertLess(metric.ndcg_at_k, 1.0)
        self.assertEqual(metric.max_consecutive_angle, 2)

    def test_batch_summary_counts_degenerate_and_evaluable_buckets(self) -> None:
        summary = self.svc.evaluate_batch(
            [
                {
                    "session_id": "OK-1",
                    "ranked_route_ids": ["R2", "R1"],
                    "ranked_angle_types": ["vertical", "slab"],
                    "relevant_sends": {"R1": 1.0},
                    "k": 2,
                },
                {
                    "session_id": "NO-REL",
                    "ranked_route_ids": ["R3"],
                    "ranked_angle_types": ["roof"],
                    "relevant_sends": {},
                    "k": 2,
                },
                {
                    "session_id": "NO-CAND",
                    "ranked_route_ids": [],
                    "ranked_angle_types": [],
                    "relevant_sends": {"R1": 1.0},
                    "k": 2,
                },
            ]
        )
        self.assertEqual(summary.total_sessions, 3)
        self.assertEqual(summary.evaluable_sessions, 1)
        self.assertEqual(summary.empty_relevant_count, 1)
        self.assertEqual(summary.empty_candidates_count, 1)
        self.assertAlmostEqual(summary.mean_mrr, 0.5, places=6)
        expected_ndcg = (1.0 / math.log2(3.0)) / (1.0 / math.log2(2.0))
        self.assertAlmostEqual(summary.mean_ndcg_at_k, expected_ndcg, places=6)

    def test_empty_batch_returns_zeroed_summary(self) -> None:
        summary = self.svc.evaluate_batch([])
        self.assertEqual(summary.total_sessions, 0)
        self.assertEqual(summary.mean_ndcg_at_k, 0.0)
        self.assertEqual(summary.mean_mrr, 0.0)

    def test_mrr_reflects_first_relevant_position(self) -> None:
        metric = self.svc.evaluate_session(
            EvalSessionCase(
                session_id="S-RANK3",
                ranked_route_ids=("X1", "X2", "BLD-HIT", "X4"),
                ranked_angle_types=("slab", "vertical", "overhang", "roof"),
                relevant_sends={"BLD-HIT": 1.0},
                k=4,
            )
        )
        self.assertAlmostEqual(metric.mrr, 1.0 / 3.0, places=6)


if __name__ == "__main__":
    unittest.main()
