from __future__ import annotations

import unittest
from decimal import Decimal

from boulder_gym_rank.wall_angle_div_mix import (
    AngleQuotaSpec,
    WallAngleDivMixCandidate,
    WallAngleDivMixService,
    allocate_angle_quotas_decimal,
)


class TestWallAngleDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = WallAngleDivMixService()

    def test_decimal_largest_remainder_quota_conservation(self) -> None:
        # Three equal thirds for K=10: naive rounding gives 3+3+3=9 != 10.
        alloc = allocate_angle_quotas_decimal(
            {"slab": Decimal("1"), "vertical": Decimal("1"), "overhang": Decimal("1")},
            target_k=10,
        )
        self.assertTrue(alloc.conserved)
        self.assertEqual(alloc.total_allocated, 10)
        self.assertEqual(sum(alloc.quotas_by_angle.values()), 10)
        self.assertEqual(sorted(alloc.quotas_by_angle.values()), [3, 3, 4])

    def test_sliding_window_prevents_consecutive_same_angle(self) -> None:
        cands = [
            WallAngleDivMixCandidate("O1", "overhang", 0.99),
            WallAngleDivMixCandidate("O2", "overhang", 0.98),
            WallAngleDivMixCandidate("O3", "overhang", 0.97),
            WallAngleDivMixCandidate("V1", "vertical", 0.85),
            WallAngleDivMixCandidate("V2", "vertical", 0.84),
            WallAngleDivMixCandidate("S1", "slab", 0.80),
            WallAngleDivMixCandidate("S2", "slab", 0.79),
            WallAngleDivMixCandidate("R1", "roof", 0.75),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"slab": "0.25", "vertical": "0.25", "overhang": "0.35", "roof": "0.15"},
            target_k=8,
            window_size=2,
            max_consecutive_same_angle=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertEqual(len(res.entries), 8)
        self.assertEqual(res.max_consecutive_observed, 1)
        for idx in range(1, len(res.entries)):
            self.assertNotEqual(res.entries[idx].wall_angle_type, res.entries[idx - 1].wall_angle_type)

    def test_quota_redistribution_when_one_angle_short(self) -> None:
        cands = [
            WallAngleDivMixCandidate("V1", "vertical", 0.95),
            WallAngleDivMixCandidate("V2", "vertical", 0.90),
            WallAngleDivMixCandidate("V3", "vertical", 0.85),
            WallAngleDivMixCandidate("S1", "slab", 0.80),
            WallAngleDivMixCandidate("S2", "slab", 0.75),
            WallAngleDivMixCandidate("R1", "roof", 0.70),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"slab": "0.20", "vertical": "0.20", "overhang": "0.40", "roof": "0.20"},
            target_k=6,
            window_size=2,
            max_consecutive_same_angle=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertTrue(res.allocation.conserved)
        self.assertEqual(res.allocation.total_allocated, 6)
        self.assertEqual(len(res.entries), 6)

    def test_homogeneous_pool_relaxes_window_without_dropping_items(self) -> None:
        cands = [WallAngleDivMixCandidate(f"V{i}", "vertical", 0.9 - i * 0.05) for i in range(4)]
        spec = AngleQuotaSpec(
            angle_ratios={"vertical": "1.0"},
            target_k=4,
            window_size=3,
            max_consecutive_same_angle=1,
        )
        res = self.svc.diversify(cands, spec)
        self.assertEqual(len(res.entries), 4)
        self.assertGreater(res.relaxed_count, 0)

    def test_empty_candidates_returns_empty_conserved_result(self) -> None:
        spec = AngleQuotaSpec(angle_ratios={"slab": "0.5", "vertical": "0.5"}, target_k=5)
        res = self.svc.diversify([], spec)
        self.assertEqual(len(res.entries), 0)
        self.assertTrue(res.allocation.conserved)
        self.assertEqual(res.allocation.total_allocated, 0)

    def test_input_permutation_invariance(self) -> None:
        cands = [
            WallAngleDivMixCandidate("S1", "slab", 0.91),
            WallAngleDivMixCandidate("V1", "vertical", 0.90),
            WallAngleDivMixCandidate("O1", "overhang", 0.89),
            WallAngleDivMixCandidate("R1", "roof", 0.88),
        ]
        spec = AngleQuotaSpec(
            angle_ratios={"slab": "0.25", "vertical": "0.25", "overhang": "0.25", "roof": "0.25"},
            target_k=4,
            window_size=2,
            max_consecutive_same_angle=1,
        )
        r1 = self.svc.diversify(cands, spec)
        r2 = self.svc.diversify(list(reversed(cands)), spec)
        self.assertEqual([e.route_id for e in r1.entries], [e.route_id for e in r2.entries])

    def test_invalid_negative_ratio_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            allocate_angle_quotas_decimal({"slab": "-0.2", "vertical": "1.2"}, target_k=5)


if __name__ == "__main__":
    unittest.main()
