from __future__ import annotations

import math
import unittest

from boulder_gym_rank.hold_welford_norm import (
    HoldWelfordNormService,
    RouteFeatureVector,
    WelfordOnlineAccumulator,
)


class TestHoldWelfordNorm(unittest.TestCase):
    def test_zero_variance_and_large_offset_stability(self) -> None:
        # Counterexample check: naive E[x^2] - E[x]^2 suffers catastrophic cancellation on 1e9 + delta.
        xs = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0]
        naive_mean = sum(xs) / len(xs)
        naive_var = (sum(x * x for x in xs) / len(xs)) - (naive_mean * naive_mean)
        # Naive two-pass uncentered variance can collapse or turn negative at large offsets.
        self.assertNotAlmostEqual(naive_var, 2.0 / 3.0, places=2)

        vectors = [
            RouteFeatureVector("R1", 1e9 + 1.0, 30.0, 0.0, 5.0, 0.5, is_valid=True),
            RouteFeatureVector("R2", 1e9 + 2.0, 30.0, 0.0, 5.0, 0.5, is_valid=True),
            RouteFeatureVector("R3", 1e9 + 3.0, 30.0, 0.0, 5.0, 0.5, is_valid=True),
        ]
        svc = HoldWelfordNormService()
        report = svc.transform_batch(vectors)
        self.assertAlmostEqual(report.stats.variances[0], 2.0 / 3.0, places=6)
        self.assertIn("wall_tilt_deg", report.zero_variance_features)
        for item in report.normalized_items:
            self.assertTrue(all(math.isfinite(z) for z in item.z_vector))
            self.assertEqual(item.z_vector[1], 0.0)

    def test_single_observation_zero_variance_safe(self) -> None:
        svc = HoldWelfordNormService()
        report = svc.transform_batch(
            [RouteFeatureVector("R-ONLY", 70.0, 15.0, 1.0, 6.0, 0.7, is_valid=True)]
        )
        self.assertEqual(report.valid_count, 1)
        self.assertEqual(report.normalized_items[0].z_vector, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_invalid_masked_items_do_not_pollute_stats(self) -> None:
        svc = HoldWelfordNormService()
        clean = [
            RouteFeatureVector("R1", 60.0, 10.0, 0.0, 5.0, 0.4, is_valid=True),
            RouteFeatureVector("R2", 80.0, 20.0, 2.0, 7.0, 0.6, is_valid=True),
        ]
        with_pad = clean + [
            RouteFeatureVector("PAD-1", 999999.0, 89.0, 12.0, 99.0, 0.0, is_valid=False),
        ]
        stats_clean = HoldWelfordNormService().fit_freeze(clean)
        stats_pad = svc.fit_freeze(with_pad)
        self.assertEqual(stats_clean.count, 2)
        self.assertEqual(stats_pad.count, 2)
        self.assertEqual(stats_clean.stats_hash, stats_pad.stats_hash)

    def test_frozen_stats_reject_further_updates(self) -> None:
        acc = WelfordOnlineAccumulator()
        acc.update((60.0, 10.0, 0.0, 5.0, 0.5))
        acc.freeze()
        with self.assertRaises(RuntimeError):
            acc.update((70.0, 20.0, 1.0, 6.0, 0.6))

    def test_outlier_z_score_clipping(self) -> None:
        svc = HoldWelfordNormService(z_clip=3.0)
        base = [
            RouteFeatureVector(f"R{i}", 60.0 + (i % 2), 10.0, 0.0, 5.0, 0.5)
            for i in range(20)
        ]
        stats = svc.fit_freeze(base)
        extreme = RouteFeatureVector("OUTLIER", 500.0, 10.0, 0.0, 5.0, 0.5)
        normed = svc.transform_single(extreme, stats=stats)
        self.assertEqual(normed.z_vector[0], 3.0)
        self.assertTrue(normed.clipped_flags[0])

    def test_invalid_feature_vector_returns_zero_mask(self) -> None:
        svc = HoldWelfordNormService()
        svc.fit_freeze([RouteFeatureVector("R1", 60.0, 10.0, 0.0, 5.0, 0.5)])
        bad = RouteFeatureVector("BAD-NAN", float("nan"), 10.0, 0.0, 5.0, 0.5, is_valid=True)
        out = svc.transform_single(bad)
        self.assertFalse(out.is_valid)
        self.assertEqual(out.z_vector, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_build_feature_vector_from_route_dict(self) -> None:
        vec = HoldWelfordNormService.build_feature_vector(
            {
                "route_id": "BLD-10",
                "v_grade": 6,
                "crux_move_count": 8,
                "hold_spacing_cm": 80.0,
                "wall_tilt_deg": 35.0,
                "hold_incut_score": 0.45,
            },
            climber_max_v_grade=4,
        )
        self.assertEqual(vec.grade_delta, 2.0)
        self.assertAlmostEqual(vec.crux_density, 10.0, places=5)


if __name__ == "__main__":
    unittest.main()
