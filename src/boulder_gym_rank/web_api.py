from __future__ import annotations

import json
import os
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from boulder_gym_rank.hold_welford_norm import RouteFeatureVector
from boulder_gym_rank.rerank_engine import BoulderRerankEngine
from boulder_gym_rank.reset_age_rerank import RouteScheduleMeta
from boulder_gym_rank.route_policy_vault import StalePolicyVersionError
from boulder_gym_rank.send_prob_ranker import RankCandidateInput
from boulder_gym_rank.wall_angle_div_mix import AngleQuotaSpec, WallAngleDivMixCandidate

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service readiness and active policy version"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP JSON endpoints"},
    {"method": "POST", "path": "/api/climbers/prepare", "summary": "Sanitize climber requests and isolate anomalies"},
    {"method": "POST", "path": "/api/features/welford", "summary": "Single-pass Welford standardization over hold features"},
    {"method": "POST", "path": "/api/rank/send-prob", "summary": "Shifted Softmax/LogSumExp masked send-probability ranking"},
    {"method": "POST", "path": "/api/mix/wall-angle", "summary": "Decimal quota allocation and sliding-window angle mixing"},
    {"method": "POST", "path": "/api/rerank/reset-age", "summary": "Half-open [set_at, strip_at) reset window decay rerank"},
    {"method": "GET", "path": "/api/policy/active", "summary": "Inspect active policy revision and config_hash"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Publish policy revision with optimistic version lock"},
    {"method": "POST", "path": "/api/policy/rollback", "summary": "Roll back active policy revision and invalidate caches"},
    {"method": "GET", "path": "/api/audit/logs", "summary": "Query persisted ranking audit logs and strip intercepts"},
    {"method": "POST", "path": "/api/audit/export", "summary": "Atomically export audit ledger JSON via os.replace"},
    {"method": "POST", "path": "/api/eval/offline", "summary": "Compute offline NDCG@K, MRR, and angle diversity metrics"},
    {"method": "POST", "path": "/api/pipeline/recommend", "summary": "Run full end-to-end climber recommendation pipeline"},
    {"method": "GET", "path": "/api/baseline/cohorts", "summary": "Inspect mid-grade anchor policy and shared-baseline cohort membership"},
    {"method": "POST", "path": "/api/baseline/resolve", "summary": "Resolve the baseline-sharing decision for one climber"},
    {"method": "GET", "path": "/api/catalog/feature-state", "summary": "Catalog feature version/hash and score-cache invalidation diagnostics"},
    {"method": "POST", "path": "/api/catalog/routes", "summary": "Upsert route features and immediately invalidate stale score caches"},
    {"method": "POST", "path": "/api/recommendations/batch", "summary": "Run an idempotent recommendation batch with a stable recommendation_id"},
    {"method": "GET", "path": "/api/recommendations", "summary": "List recent recommendation batches"},
    {"method": "GET", "path": "/api/recommendations/{id}", "summary": "Query batch members, original anomalies, retries, and ledger entries"},
    {"method": "POST", "path": "/api/recommendations/{id}/retry", "summary": "Retry one batch member as a single recommendation without double accounting"},
)


class BoulderApiServer(ThreadingHTTPServer):
    """Threaded standard-library HTTP server holding a shared BoulderRerankEngine."""

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: BoulderRerankEngine,
        export_dir: str | Path = "/tmp/boulder_exports",
    ) -> None:
        self.engine = engine
        self.export_dir = Path(export_dir)
        super().__init__(server_address, BoulderRequestHandler)


class BoulderRequestHandler(BaseHTTPRequestHandler):
    """JSON request dispatcher for all 8 indoor bouldering ranking modules."""

    server: BoulderApiServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body must be valid UTF-8 JSON.") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object.")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        try:
            if path == "/healthz":
                active = self.server.engine.get_active_policy()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "boulder_gym_rank",
                        "active_policy_version": active.version,
                        "config_hash": active.config_hash,
                        "catalog_routes": len(self.server.engine.load_catalog_routes()),
                    },
                )
                return

            if path == "/routes":
                self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_MANIFEST)})
                return

            if path == "/api/policy/active":
                active = self.server.engine.get_active_policy()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "version": active.version,
                        "config_hash": active.config_hash,
                        "spec": active.spec.to_canonical_dict(),
                        "published_by": active.published_by,
                        "note": active.note,
                        "created_at_utc": active.created_at_utc,
                    },
                )
                return

            if path == "/api/audit/logs":
                limit = int((query.get("limit") or ["50"])[0])
                entries = [asdict(e) for e in self.server.engine.rank_logger.list_entries(limit=limit)]
                intercepts = [
                    asdict(r) for r in self.server.engine.rank_logger.list_intercepts(limit=limit)
                ]
                summary = asdict(self.server.engine.rank_logger.summarize())
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "summary": summary,
                        "audit_entries": entries,
                        "strip_intercepts": intercepts,
                    },
                )
                return

            if path == "/api/baseline/cohorts":
                self._send_json(HTTPStatus.OK, self.server.engine.list_baseline_cohorts())
                return

            if path == "/api/catalog/feature-state":
                self._send_json(HTTPStatus.OK, self.server.engine.catalog_feature_state())
                return

            if path == "/api/recommendations":
                limit = int((query.get("limit") or ["50"])[0])
                self._send_json(
                    HTTPStatus.OK,
                    {"recommendation_batches": self.server.engine.list_recommendation_batches(limit=limit)},
                )
                return

            if path.startswith("/api/recommendations/"):
                rec_id = path[len("/api/recommendations/"):].strip("/")
                if not rec_id or "/" in rec_id:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path}
                    )
                    return
                view = self.server.engine.get_recommendation_batch(rec_id)
                self._send_json(HTTPStatus.OK, view)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
        except LookupError as exc:
            self._send_json(
                HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "message": str(exc)}
            )
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json_body()
            engine = self.server.engine

            if path == "/api/climbers/prepare":
                items = payload.get("requests")
                if items is None:
                    items = [payload]
                res = engine.climber_prep.prepare_batch(items)
                self._send_json(HTTPStatus.OK, _serialize_prep(res))
                return

            if path == "/api/features/welford":
                vectors = [
                    RouteFeatureVector(
                        route_id=str(item["route_id"]),
                        hold_spacing_cm=float(item["hold_spacing_cm"]),
                        wall_tilt_deg=float(item["wall_tilt_deg"]),
                        grade_delta=float(item.get("grade_delta", 0.0)),
                        crux_density=float(item.get("crux_density", 8.0)),
                        hold_incut_score=float(item.get("hold_incut_score", 0.5)),
                        is_valid=bool(item.get("is_valid", True)),
                    )
                    for item in payload.get("items", [])
                ]
                report = engine.welford_norm.transform_batch(vectors)
                self._send_json(HTTPStatus.OK, asdict(report))
                return

            if path == "/api/rank/send-prob":
                cands = [
                    RankCandidateInput(
                        route_id=str(c["route_id"]),
                        wall_angle_type=str(c.get("wall_angle_type", "vertical")),
                        raw_logit=float(c["raw_logit"]),
                        z_spacing=float(c.get("z_spacing", 0.0)),
                        z_tilt=float(c.get("z_tilt", 0.0)),
                        z_grade_delta=float(c.get("z_grade_delta", 0.0)),
                        z_crux_density=float(c.get("z_crux_density", 0.0)),
                        z_incut=float(c.get("z_incut", 0.0)),
                        reach_compatibility=float(c.get("reach_compatibility", 1.0)),
                        grade_gap=float(c.get("grade_gap", 0.0)),
                        is_preferred_angle=bool(c.get("is_preferred_angle", False)),
                        is_recent_send=bool(c.get("is_recent_send", False)),
                        is_valid=bool(c.get("is_valid", True)),
                    )
                    for c in payload.get("candidates", [])
                ]
                res = engine.send_ranker.rank_candidates(cands)
                self._send_json(HTTPStatus.OK, asdict(res))
                return

            if path == "/api/mix/wall-angle":
                cands = [
                    WallAngleDivMixCandidate(
                        route_id=str(c["route_id"]),
                        wall_angle_type=str(c["wall_angle_type"]),
                        rerank_score=float(c["rerank_score"]),
                        send_probability=float(c.get("send_probability", 0.5)),
                        v_grade=int(c.get("v_grade", 3)),
                    )
                    for c in payload.get("candidates", [])
                ]
                active_spec = engine.get_active_policy().spec
                spec = AngleQuotaSpec(
                    angle_ratios=payload.get("angle_ratios") or active_spec.angle_ratios,
                    target_k=int(payload.get("target_k", 8)),
                    window_size=int(payload.get("window_size", active_spec.window_size)),
                    max_consecutive_same_angle=int(
                        payload.get("max_consecutive_same_angle", active_spec.max_consecutive_same_angle)
                    ),
                )
                res = engine.angle_mixer.diversify(cands, spec)
                self._send_json(HTTPStatus.OK, asdict(res))
                return

            if path == "/api/rerank/reset-age":
                metas = [
                    RouteScheduleMeta(
                        route_id=str(r["route_id"]),
                        base_score=float(r.get("base_score", r.get("base_quality_score", 1.0))),
                        set_at_utc=str(r["set_at_utc"]),
                        strip_at_utc=str(r["strip_at_utc"]),
                        status=str(r.get("status", "active")),
                    )
                    for r in payload.get("routes", [])
                ]
                res = engine.reset_reranker.rerank(
                    metas,
                    query_time_utc=str(payload["query_time_utc"]),
                )
                self._send_json(HTTPStatus.OK, asdict(res))
                return

            if path == "/api/policy/publish":
                expected = int(payload["expected_version"])
                policy_body = payload.get("policy") or payload
                mut = engine.publish_policy(policy_body, expected_version=expected)
                self._send_json(HTTPStatus.OK, asdict(mut))
                return

            if path == "/api/policy/rollback":
                target_ver = int(payload["target_version"])
                expected = int(payload["expected_version"])
                mut = engine.rollback_policy(target_version=target_ver, expected_version=expected)
                self._send_json(HTTPStatus.OK, asdict(mut))
                return

            if path == "/api/audit/export":
                filename = Path(str(payload.get("filename", "boulder_audit_ledger.json"))).name
                export_path = self.server.export_dir / filename
                receipt = engine.export_audit_ledger(export_path)
                self._send_json(HTTPStatus.OK, asdict(receipt))
                return

            if path == "/api/eval/offline":
                summary = engine.evaluate_offline_sessions(list(payload.get("sessions", [])))
                self._send_json(HTTPStatus.OK, asdict(summary))
                return

            if path == "/api/pipeline/recommend":
                recommendation_id = payload.get("recommendation_id")
                if "climbers" in payload:
                    res = engine.recommend_batch(
                        list(payload["climbers"]),
                        routes_override=payload.get("routes"),
                        recommendation_id=recommendation_id,
                    )
                else:
                    res = engine.recommend_single(
                        payload.get("climber") or payload,
                        routes_override=payload.get("routes"),
                        recommendation_id=recommendation_id,
                    )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/baseline/resolve":
                climber = payload.get("climber") or payload
                self._send_json(HTTPStatus.OK, engine.resolve_baseline(climber))
                return

            if path == "/api/catalog/routes":
                routes = payload.get("routes") or []
                if not isinstance(routes, list) or not routes:
                    raise ValueError("Request body must contain a non-empty 'routes' list.")
                count = engine.upsert_catalog_routes(routes)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "upserted": count,
                        "feature_state": engine.catalog_feature_state(),
                    },
                )
                return

            if path == "/api/recommendations/batch":
                climbers = payload.get("climbers") or payload.get("requests") or []
                if not isinstance(climbers, list) or not climbers:
                    raise ValueError("Request body must contain a non-empty 'climbers' list.")
                res = engine.recommend_batch(
                    list(climbers),
                    routes_override=payload.get("routes"),
                    recommendation_id=payload.get("recommendation_id"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/recommendations/retry":
                rec_id = str(payload.get("recommendation_id") or "")
                if not rec_id:
                    raise ValueError("'recommendation_id' is required for a single-person retry.")
                climber = payload.get("climber") or payload.get("member") or payload
                res = engine.recommend_retry(
                    rec_id,
                    climber,
                    routes_override=payload.get("routes"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path.startswith("/api/recommendations/") and path.endswith("/retry"):
                rec_id = path[len("/api/recommendations/"): -len("/retry")].strip("/")
                if not rec_id or "/" in rec_id:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path}
                    )
                    return
                climber = payload.get("climber") or payload.get("member") or payload
                res = engine.recommend_retry(
                    rec_id,
                    climber,
                    routes_override=payload.get("routes"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
        except StalePolicyVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": "STALE_POLICY_VERSION",
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                    "message": str(exc),
                },
            )
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "message": str(exc)})
        except LookupError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "message": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "INTERNAL_ERROR", "message": str(exc)})


def _serialize_prep(res: Any) -> dict[str, Any]:
    data = asdict(res)
    for ctx in data.get("contexts", []):
        ctx["recent_send_ids"] = sorted(ctx["recent_send_ids"])
        ctx["excluded_route_ids"] = sorted(ctx["excluded_route_ids"])
    return data


def create_server(
    host: str | None = None,
    port: int | None = None,
    db_path: str | Path | None = None,
    export_dir: str | Path | None = None,
) -> BoulderApiServer:
    """Create a configured BoulderApiServer bound to host:port."""
    resolved_host = host or os.environ.get("BOULDER_HOST", "0.0.0.0")
    resolved_port = int(port if port is not None else os.environ.get("BOULDER_PORT", "8000"))
    resolved_db = Path(db_path or os.environ.get("BOULDER_DB_PATH", "/tmp/boulder_gym_rank.sqlite"))
    resolved_export = Path(
        export_dir or os.environ.get("BOULDER_EXPORT_DIR", "/tmp/boulder_exports")
    )
    engine = BoulderRerankEngine(db_path=resolved_db)
    return BoulderApiServer((resolved_host, resolved_port), engine=engine, export_dir=resolved_export)
