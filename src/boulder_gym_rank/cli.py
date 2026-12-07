from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from boulder_gym_rank.hold_welford_norm import RouteFeatureVector
from boulder_gym_rank.rerank_engine import BoulderRerankEngine
from boulder_gym_rank.reset_age_rerank import RouteScheduleMeta
from boulder_gym_rank.route_policy_vault import StalePolicyVersionError
from boulder_gym_rank.send_prob_ranker import RankCandidateInput
from boulder_gym_rank.wall_angle_div_mix import AngleQuotaSpec
from boulder_gym_rank.web_api import create_server


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def run_demo(db_path: Path, export_path: Path) -> dict[str, Any]:
    """Execute end-to-end ranking demo over configs and dirty climber session samples."""
    root = _project_root()
    engine = BoulderRerankEngine(
        db_path=db_path,
        policy_path=root / "configs" / "boulder_policy.json",
        seed_routes_path=root / "configs" / "gym_routes_seed.json",
    )
    climbers_path = root / "sample_data" / "climber_sessions_dirty.json"
    climbers = json.loads(climbers_path.read_text(encoding="utf-8"))
    batch_out = engine.recommend_batch(climbers)
    receipt = engine.export_audit_ledger(export_path)

    eval_path = root / "sample_data" / "eval_sessions_dirty.json"
    eval_sessions = json.loads(eval_path.read_text(encoding="utf-8"))
    eval_summary = engine.evaluate_offline_sessions(eval_sessions)

    return {
        "mode": "demo",
        "active_policy_version": engine.get_active_policy().version,
        "config_hash": engine.get_active_policy().config_hash,
        "batch_summary": {
            "processed_count": batch_out["processed_count"],
            "accepted_count": batch_out["accepted_count"],
            "quarantined_count": batch_out["quarantined_count"],
            "quarantined_member_ids": batch_out["quarantined_member_ids"],
            "anomaly_count": len(batch_out["isolated_anomalies"]),
        },
        "first_member_recommendations": (
            batch_out["results"][0]["recommendations"] if batch_out["results"] else []
        ),
        "first_member_filtered_strips": (
            batch_out["results"][0]["filtered_strip_routes"] if batch_out["results"] else []
        ),
        "export_receipt": asdict(receipt),
        "eval_summary": {
            "total_sessions": eval_summary.total_sessions,
            "evaluable_sessions": eval_summary.evaluable_sessions,
            "empty_relevant_count": eval_summary.empty_relevant_count,
            "empty_candidates_count": eval_summary.empty_candidates_count,
            "all_zero_gain_count": eval_summary.all_zero_gain_count,
            "mean_ndcg_at_k": eval_summary.mean_ndcg_at_k,
            "mean_mrr": eval_summary.mean_mrr,
        },
    }


def run_degraded(db_path: Path) -> dict[str, Any]:
    """Run dirty and edge-case degradation checks across all numerical and state invariants."""
    root = _project_root()
    engine = BoulderRerankEngine(
        db_path=db_path,
        policy_path=root / "configs" / "boulder_policy.json",
        seed_routes_path=root / "configs" / "gym_routes_seed.json",
    )
    dirty_routes = json.loads(
        (root / "sample_data" / "gym_routes_dirty.json").read_text(encoding="utf-8")
    )
    query_time = str(dirty_routes["query_time_utc"])
    const_routes = list(dirty_routes["constant_feature_probe_routes"])
    boundary_routes = list(dirty_routes["boundary_and_corrupt_routes"])

    # 1. Zero-variance & large-offset Welford stability + padding mask isolation
    vecs = [
        engine.welford_norm.build_feature_vector(
            route=r,
            climber_max_v_grade=4,
            is_valid=bool(r.get("is_valid", True)),
        )
        for r in const_routes
    ]
    welford_res = engine.welford_norm.transform_batch(vecs)

    # 2. Shifted Softmax/LogSumExp on extreme logits (+/-120, 500 masked)
    rank_cands = [
        RankCandidateInput(
            route_id=r["route_id"],
            wall_angle_type=r["wall_angle_type"],
            raw_logit=float(r["base_quality_score"]),
            z_spacing=0.0,
            z_tilt=0.0,
            z_grade_delta=0.0,
            z_crux_density=0.0,
            z_incut=0.0,
            is_valid=bool(r.get("is_valid", True)),
        )
        for r in const_routes
    ]
    rank_res = engine.send_ranker.rank_candidates(rank_cands)

    # 3. Half-open [set_at, strip_at) boundary exclusion
    sched_metas = [
        RouteScheduleMeta(
            route_id=r["route_id"],
            base_score=float(r["base_quality_score"]),
            set_at_utc=r["set_at"],
            strip_at_utc=r["strip_at"],
            status=r["status"],
        )
        for r in boundary_routes
    ]
    reset_res = engine.reset_reranker.rerank(sched_metas, query_time_utc=query_time)

    # 4. Decimal quota conservation on repeating thirds (1/3, 1/3, 1/3) for K=10
    from boulder_gym_rank.wall_angle_div_mix import allocate_angle_quotas_decimal

    quota_alloc = allocate_angle_quotas_decimal(
        {"slab": "1", "vertical": "1", "overhang": "1"},
        target_k=10,
    )

    # 5. Optimistic lock rejection & config_hash broadcast invalidation
    active_before = engine.get_active_policy()
    stale_rejected = False
    try:
        engine.publish_policy(
            {
                "angle_ratios": {"slab": "0.30", "vertical": "0.30", "overhang": "0.25", "roof": "0.15"},
                "published_by": "stale_client",
            },
            expected_version=0,
        )
    except StalePolicyVersionError:
        stale_rejected = True

    updated = engine.publish_policy(
        {
            "angle_ratios": {"slab": "0.30", "vertical": "0.30", "overhang": "0.25", "roof": "0.15"},
            "half_life_days": 7.0,
            "published_by": "head_setter_lin",
            "note": "Degraded probe policy bump",
        },
        expected_version=active_before.version,
    )
    rolled_back = engine.rollback_policy(
        target_version=active_before.version,
        expected_version=updated.active_revision.version,
    )

    # 6. Offline eval zero-division guards
    eval_sessions = json.loads(
        (root / "sample_data" / "eval_sessions_dirty.json").read_text(encoding="utf-8")
    )
    eval_summary = engine.evaluate_offline_sessions(eval_sessions)

    return {
        "mode": "degraded",
        "welford_zero_variance_features": list(welford_res.zero_variance_features),
        "welford_invalid_count": welford_res.invalid_count,
        "extreme_logit_log_sum_exp": round(rank_res.log_sum_exp, 6),
        "extreme_logit_prob_sum": round(rank_res.probability_sum, 8),
        "boundary_active_ids": [i.route_id for i in reset_res.active_items],
        "boundary_filtered_reasons": {
            r.route_id: r.reason_code for r in reset_res.filtered_records
        },
        "decimal_quota_10_conserved": quota_alloc.conserved,
        "decimal_quota_10": quota_alloc.quotas_by_angle,
        "stale_optimistic_lock_rejected": stale_rejected,
        "invalidated_targets_on_publish": list(updated.invalidated_targets),
        "rollback_restored_version": rolled_back.active_revision.version,
        "eval_guarded_counts": {
            "empty_relevant": eval_summary.empty_relevant_count,
            "empty_candidates": eval_summary.empty_candidates_count,
            "all_zero_gain": eval_summary.all_zero_gain_count,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="boulder-gym-rank",
        description="Indoor bouldering route ranking, wall-angle mixing, and reset-age reranking CLI",
    )
    parser.add_argument(
        "--db-path",
        default="/tmp/boulder_gym_rank.sqlite",
        help="Path to SQLite WAL database file",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end sample pipeline and atomic audit export")
    demo_p.add_argument("--export-path", default="", help="Optional output path for atomic JSON export")

    sub.add_parser("degraded", help="Run dirty-data and boundary degradation diagnostics")

    rec_p = sub.add_parser("recommend", help="Recommend routes from a climber JSON file")
    rec_p.add_argument("--input", required=True, help="Path to climber request JSON")
    rec_p.add_argument(
        "--recommendation-id",
        default="",
        help="Stable recommendation id for idempotent batch/retry accounting",
    )

    retry_p = sub.add_parser(
        "retry",
        help="Retry one member of an existing recommendation batch as a single request",
    )
    retry_p.add_argument("--recommendation-id", required=True, help="Original batch recommendation id")
    retry_p.add_argument("--input", required=True, help="Path to corrected climber request JSON")

    eval_p = sub.add_parser("eval", help="Evaluate offline ranking sessions JSON")
    eval_p.add_argument("--input", required=True, help="Path to evaluation sessions JSON")

    pub_p = sub.add_parser("policy-publish", help="Publish a new policy JSON with optimistic lock")
    pub_p.add_argument("--policy", required=True, help="Path to policy JSON file")
    pub_p.add_argument("--expected-version", type=int, required=True)

    rb_p = sub.add_parser("policy-rollback", help="Roll back active policy to target version")
    rb_p.add_argument("--target-version", type=int, required=True)
    rb_p.add_argument("--expected-version", type=int, required=True)

    srv_p = sub.add_parser("serve", help="Start HTTP JSON API server")
    srv_p.add_argument("--host", default="0.0.0.0")
    srv_p.add_argument("--port", type=int, default=8000)
    srv_p.add_argument("--export-dir", default="/tmp/boulder_exports")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(args.db_path)
            if args.db_path == "/tmp/boulder_gym_rank.sqlite":
                db = Path(tmpdir) / "demo_boulder.sqlite"
            export_path = (
                Path(args.export_path)
                if args.export_path
                else Path(tmpdir) / "boulder_audit_export.json"
            )
            result = run_demo(db_path=db, export_path=export_path)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "degraded_boulder.sqlite"
            result = run_degraded(db_path=db)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "recommend":
        engine = BoulderRerankEngine(db_path=args.db_path)
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        recommendation_id = args.recommendation_id or None
        if isinstance(payload, list):
            out = engine.recommend_batch(payload, recommendation_id=recommendation_id)
        else:
            out = engine.recommend_single(payload, recommendation_id=recommendation_id)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "retry":
        engine = BoulderRerankEngine(db_path=args.db_path)
        climber_payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        out = engine.recommend_retry(args.recommendation_id, climber_payload)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "eval":
        engine = BoulderRerankEngine(db_path=args.db_path)
        sessions = json.loads(Path(args.input).read_text(encoding="utf-8"))
        summary = engine.evaluate_offline_sessions(sessions)
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
        return 0

    if args.command == "policy-publish":
        engine = BoulderRerankEngine(db_path=args.db_path)
        policy_data = json.loads(Path(args.policy).read_text(encoding="utf-8"))
        mut = engine.publish_policy(policy_data, expected_version=args.expected_version)
        print(json.dumps(asdict(mut), ensure_ascii=False, indent=2))
        return 0

    if args.command == "policy-rollback":
        engine = BoulderRerankEngine(db_path=args.db_path)
        mut = engine.rollback_policy(
            target_version=args.target_version,
            expected_version=args.expected_version,
        )
        print(json.dumps(asdict(mut), ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        server = create_server(
            host=args.host,
            port=args.port,
            db_path=args.db_path,
            export_dir=args.export_dir,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
