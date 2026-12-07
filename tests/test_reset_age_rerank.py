from __future__ import annotations

import unittest

from boulder_gym_rank.reset_age_rerank import (
    ResetAgeRerankConfig,
    ResetAgeRerankService,
    RouteScheduleMeta,
)


class TestResetAgeRerank(unittest.TestCase):
    def test_half_open_boundary_excludes_strip_at(self) -> None:
        svc = ResetAgeRerankService(ResetAgeRerankConfig(half_life_days=10.0, freshness_weight=0.5))
        routes = [
            RouteScheduleMeta(
                route_id="BLD-AT-SET",
                base_score=2.0,
                set_at_utc="2026-12-06T08:00:00Z",
                strip_at_utc="2026-12-20T08:00:00Z",
            ),
            RouteScheduleMeta(
                route_id="BLD-AT-STRIP",
                base_score=5.0,
                set_at_utc="2026-11-20T08:00:00Z",
                strip_at_utc="2026-12-06T08:00:00Z",
            ),
        ]
        res = svc.rerank(routes, query_time_utc="2026-12-06T08:00:00Z")
        self.assertEqual([item.route_id for item in res.active_items], ["BLD-AT-SET"])
        self.assertEqual(res.active_items[0].window_status, "FRESH_SET_START")
        self.assertEqual(res.active_items[0].decay_multiplier, 1.0)
        self.assertEqual(len(res.filtered_records), 1)
        self.assertEqual(res.filtered_records[0].route_id, "BLD-AT-STRIP")
        self.assertEqual(res.filtered_records[0].reason_code, "ROUTE_STRIPPED_AT_BOUNDARY")

    def test_adjacent_reset_cycles_do_not_overlap_or_gap(self) -> None:
        svc = ResetAgeRerankService()
        cycle_one = RouteScheduleMeta(
            route_id="BLD-GEN-1",
            base_score=2.0,
            set_at_utc="2026-11-01T08:00:00Z",
            strip_at_utc="2026-12-01T08:00:00Z",
        )
        cycle_two = RouteScheduleMeta(
            route_id="BLD-GEN-2",
            base_score=2.0,
            set_at_utc="2026-12-01T08:00:00Z",
            strip_at_utc="2027-01-01T08:00:00Z",
        )
        res = svc.rerank([cycle_one, cycle_two], query_time_utc="2026-12-01T08:00:00Z")
        self.assertEqual([item.route_id for item in res.active_items], ["BLD-GEN-2"])
        self.assertEqual(len(res.filtered_records), 1)
        self.assertEqual(res.filtered_records[0].route_id, "BLD-GEN-1")

    def test_exact_half_life_decay_factor(self) -> None:
        svc = ResetAgeRerankService(ResetAgeRerankConfig(half_life_days=7.0, freshness_weight=0.4))
        route = RouteScheduleMeta(
            route_id="BLD-7D",
            base_score=10.0,
            set_at_utc="2026-11-29T08:00:00Z",
            strip_at_utc="2026-12-29T08:00:00Z",
        )
        res = svc.rerank([route], query_time_utc="2026-12-06T08:00:00Z")
        item = res.active_items[0]
        self.assertAlmostEqual(item.age_days, 7.0, places=6)
        self.assertAlmostEqual(item.decay_multiplier, 0.5, places=6)
        self.assertAlmostEqual(item.adjusted_score, 10.0 * (1.0 + 0.4 * 0.5), places=6)

    def test_degenerate_zero_length_window_rejected(self) -> None:
        svc = ResetAgeRerankService()
        bad = RouteScheduleMeta(
            route_id="BLD-ZERO-WIN",
            base_score=3.0,
            set_at_utc="2026-12-06T08:00:00Z",
            strip_at_utc="2026-12-06T08:00:00Z",
        )
        res = svc.rerank([bad], query_time_utc="2026-12-06T08:00:00Z")
        self.assertEqual(len(res.active_items), 0)
        self.assertEqual(res.filtered_records[0].reason_code, "INVALID_RESET_WINDOW")

    def test_future_set_at_filtered(self) -> None:
        svc = ResetAgeRerankService()
        future = RouteScheduleMeta(
            route_id="BLD-FUTURE",
            base_score=3.0,
            set_at_utc="2026-12-07T08:00:00Z",
            strip_at_utc="2027-01-07T08:00:00Z",
        )
        res = svc.rerank([future], query_time_utc="2026-12-06T08:00:00Z")
        self.assertEqual(len(res.active_items), 0)
        self.assertEqual(res.filtered_records[0].reason_code, "ROUTE_NOT_SET_YET")

    def test_non_active_status_filtered(self) -> None:
        svc = ResetAgeRerankService()
        maint = RouteScheduleMeta(
            route_id="BLD-MAINT",
            base_score=3.0,
            set_at_utc="2026-12-01T08:00:00Z",
            strip_at_utc="2027-01-01T08:00:00Z",
            status="maintenance",
        )
        res = svc.rerank([maint], query_time_utc="2026-12-06T08:00:00Z")
        self.assertEqual(res.filtered_records[0].reason_code, "NON_ACTIVE_STATUS_MAINTENANCE")

    def test_mixed_timezone_query_and_cache_invalidation(self) -> None:
        svc = ResetAgeRerankService(ResetAgeRerankConfig(half_life_days=14.0, config_hash="h1"))
        meta = RouteScheduleMeta(
            route_id="BLD-TZ",
            base_score=2.0,
            set_at_utc="2026-12-05T08:00:00Z",
            strip_at_utc="2027-01-05T08:00:00Z",
        )
        r1 = svc.rerank([meta], query_time_utc="2026-12-06T16:00:00+08:00")
        r2 = svc.rerank([meta], query_time_utc="2026-12-06T08:00:00Z")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)
        self.assertAlmostEqual(r1.active_items[0].age_days, 1.0, places=6)

        evicted = svc.invalidate_for_config_hash("h2")
        self.assertEqual(evicted, 1)
        r3 = svc.rerank([meta], query_time_utc="2026-12-06T08:00:00Z")
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.config_hash, "h2")


if __name__ == "__main__":
    unittest.main()
