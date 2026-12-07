from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from boulder_gym_rank.boulder_rank_log import BoulderRankLogService
from boulder_gym_rank.reset_age_rerank import ResetAgeRerankService, RouteScheduleMeta
from boulder_gym_rank.route_policy_vault import (
    BoulderPolicySpec,
    RoutePolicyVaultService,
    StalePolicyVersionError,
)
from boulder_gym_rank.send_prob_ranker import RankCandidateInput, SendProbabilityRankerService
from boulder_gym_rank.sqlite_vault import SqliteWalVault


class TestRoutePolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "policy_vault.sqlite"
        self.vault = SqliteWalVault(self.db_path)
        self.ranker = SendProbabilityRankerService()
        self.reset_reranker = ResetAgeRerankService()
        self.logger = BoulderRankLogService(self.vault)
        self.svc = RoutePolicyVaultService(
            vault=self.vault,
            send_ranker=self.ranker,
            reset_reranker=self.reset_reranker,
            rank_logger=self.logger,
        )
        self.base_spec = BoulderPolicySpec(
            angle_ratios={"slab": "0.25", "vertical": "0.35", "overhang": "0.25", "roof": "0.15"},
            half_life_days=14.0,
            temperature=1.25,
            published_by="setter_lin",
            note="v1 baseline",
        )
        self.v1 = self.svc.ensure_initialized(self.base_spec)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_bootstrap_idempotent_on_reinit(self) -> None:
        again = self.svc.ensure_initialized(
            BoulderPolicySpec(angle_ratios={"slab": "0.50", "vertical": "0.50"})
        )
        self.assertEqual(again.version, self.v1.version)
        self.assertEqual(again.config_hash, self.v1.config_hash)

    def test_stale_version_publish_rejected(self) -> None:
        v2_spec = BoulderPolicySpec(
            angle_ratios={"slab": "0.20", "vertical": "0.30", "overhang": "0.30", "roof": "0.20"},
            half_life_days=10.0,
            published_by="setter_wu",
            note="v2 boost overhang",
        )
        mut = self.svc.publish_policy(v2_spec, expected_version=1)
        self.assertEqual(mut.active_revision.version, 2)

        with self.assertRaises(StalePolicyVersionError) as ctx:
            self.svc.publish_policy(v2_spec, expected_version=1)
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.svc.get_active_policy().version, 2)

    def test_config_hash_broadcast_invalidation(self) -> None:
        # Warm caches in all three downstream services under v1 config_hash.
        cands = [RankCandidateInput("R1", "slab", 1.8, 0.0, 0.0, 0.0, 0.0, 0.0)]
        self.ranker.rank_candidates(cands)
        self.assertEqual(self.ranker.cache_size, 1)

        metas = [
            RouteScheduleMeta("R1", 2.0, "2026-12-01T00:00:00Z", "2027-01-01T00:00:00Z")
        ]
        self.reset_reranker.rerank(metas, query_time_utc="2026-12-06T08:00:00Z")
        self.assertEqual(self.reset_reranker.cache_size, 1)

        self.logger.summarize()
        self.assertEqual(self.logger.cache_size, 1)

        # Publish v2 and confirm broadcast invalidates all three downstream caches.
        v2_spec = BoulderPolicySpec(
            angle_ratios={"slab": "0.15", "vertical": "0.35", "overhang": "0.35", "roof": "0.15"},
            half_life_days=7.0,
            temperature=0.9,
            published_by="setter_chen",
            note="v2 winter comp prep",
        )
        mut = self.svc.publish_policy(v2_spec, expected_version=1)
        self.assertEqual(
            set(mut.invalidated_targets),
            {"send_prob_ranker", "reset_age_rerank", "boulder_rank_log"},
        )
        self.assertEqual(mut.evicted_cache_entries["send_prob_ranker"], 1)
        self.assertEqual(mut.evicted_cache_entries["reset_age_rerank"], 1)
        self.assertEqual(mut.evicted_cache_entries["boulder_rank_log"], 1)
        self.assertEqual(self.ranker.cache_size, 0)
        self.assertEqual(self.reset_reranker.cache_size, 0)
        self.assertEqual(self.logger.cache_size, 0)
        self.assertEqual(self.ranker.config.config_hash, mut.active_revision.config_hash)
        self.assertEqual(self.reset_reranker.config.config_hash, mut.active_revision.config_hash)
        self.assertEqual(self.logger.active_config_hash, mut.active_revision.config_hash)

    def test_rollback_restores_version_and_invalidates_downstream(self) -> None:
        v2 = self.svc.publish_policy(
            BoulderPolicySpec(
                angle_ratios={"slab": "0.10", "vertical": "0.40", "overhang": "0.30", "roof": "0.20"},
                half_life_days=5.0,
            ),
            expected_version=1,
        )
        self.ranker.rank_candidates([RankCandidateInput("R1", "slab", 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)])
        self.assertEqual(self.ranker.cache_size, 1)

        rb = self.svc.rollback_policy(target_version=1, expected_version=v2.active_revision.version)
        self.assertEqual(rb.action, "ROLLBACK")
        self.assertEqual(rb.active_revision.version, 1)
        self.assertEqual(rb.active_revision.config_hash, self.v1.config_hash)
        self.assertEqual(self.ranker.cache_size, 0)
        self.assertEqual(self.ranker.config.config_hash, self.v1.config_hash)

    def test_rollback_with_stale_expected_version_rejected(self) -> None:
        self.svc.publish_policy(
            BoulderPolicySpec(angle_ratios={"slab": "0.20", "vertical": "0.80"}),
            expected_version=1,
        )
        with self.assertRaises(StalePolicyVersionError):
            self.svc.rollback_policy(target_version=1, expected_version=1)

    def test_rollback_missing_version_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.svc.rollback_policy(target_version=99, expected_version=1)

    def test_invalid_policy_parameters_rejected_before_commit(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.publish_policy(
                BoulderPolicySpec(angle_ratios={"slab": "0", "vertical": "0"}),
                expected_version=1,
            )
        with self.assertRaises(ValueError):
            self.svc.publish_policy(
                BoulderPolicySpec(angle_ratios={"slab": "1.0"}, half_life_days=-2.0),
                expected_version=1,
            )
        self.assertEqual(len(self.svc.list_revisions()), 1)


if __name__ == "__main__":
    unittest.main()
