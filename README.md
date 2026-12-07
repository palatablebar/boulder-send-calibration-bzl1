> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# boulder_gym_rank

Indoor bouldering route ranking, wall-angle diversification, and reset-age reranking engine built on the Python 3.11 standard library.

## Overview

`boulder_gym_rank` processes climbing gym member session contexts and active route catalogs to produce balanced, fresh boulder route recommendations:

- **Climber Context Preparation (`climber_ctx_prep`)**: Normalizes member wingspan, V-grade band, mixed-timezone timestamps, and deduplicates send histories while isolating malformed requests with explicit reason codes.
- **Mid-Grade Baseline Cohort Sharing (`baseline_cohort`)**: Always fits the Welford feature reference on the intermediate V3–V5 route band; members below the sample threshold share one frozen cohort anchor (same `baseline_id`/`stats_hash`, reusable caches), while sufficiently sampled members receive a personal baseline shrunk toward the mid anchor. The decision rule and cohort membership are persisted and queryable.
- **Welford Feature Standardization (`hold_welford_norm`)**: Computes single-pass Welford mean and variance over hold spacing, wall tilt, grade gap, crux density, and incut scores with frozen inference snapshots and zero-variance protection.
- **Send Probability Ranking (`send_prob_ranker`)**: Performs shifted LogSumExp and Softmax calibration with temperature scaling and masked element-wise batch invariance; the standardized `z_spacing`/`z_tilt` values are additive logit factors (policy weights `spacing_weight`/`tilt_weight`) and every slip row carries a traceable factor breakdown and Chinese basis text.
- **Wall-Angle Diversification (`wall_angle_div_mix`)**: Allocates conserved `Decimal` slot quotas across `slab`, `vertical`, `overhang`, and `roof` walls via the Largest Remainder Method and enforces sliding-window non-consecutive mixing.
- **Reset-Age Reranking (`reset_age_rerank`)**: Filters routes against half-open `[set_at, strip_at)` reset intervals and applies exponential half-life freshness weighting.
- **Policy Versioning Vault (`route_policy_vault`)**: Manages versioned angle quota and decay policies in SQLite WAL using `BEGIN IMMEDIATE` optimistic locks and broadcasts `config_hash` invalidations to downstream caches.
- **Catalog Feature Versioning & Cache Invalidation**: Every route upsert recomputes a deterministic feature fingerprint and monotonic `catalog_feature_version`; changed route features synchronously evict the ranker score cache (the cache key also namespaces on feature version/hash and all z-values), so old estimates can never be reused.
- **Recommendation Batch/Retry Ledger (`recommendation_run` + `boulder_rank_log`)**: Each recommendation owns a stable `recommendation_id`; batch members are accounted under idempotency keys `<recommendation_id>:<member_id>`. A later batch→single-person retry reuses the key (no duplicate ledger rows), records retry events, and keeps the original append-only batch anomalies queryable.
- **Audit Ledger & Export (`boulder_rank_log`)**: Persists ranking decisions and strip-window interceptions in SQLite WAL and publishes atomic JSON snapshots via `os.replace`.
- **Offline Evaluation (`climb_ndcg_eval`)**: Reports NDCG@K, MRR, wall-angle coverage ratio, and Shannon entropy with guarded handling for empty candidate lists, empty relevant sets, and all-zero gains.

## Quick Start

### Run Unit & End-to-End Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### Run CLI Workflows

```bash
# End-to-end sample ranking and atomic audit export
PYTHONPATH=src python3 -m boulder_gym_rank.cli demo

# Dirty-data and numerical boundary diagnostics
PYTHONPATH=src python3 -m boulder_gym_rank.cli degraded

# Start HTTP JSON API server on port 8000 (mapped to 19414 in Compose)
PYTHONPATH=src python3 -m boulder_gym_rank.cli serve --host 0.0.0.0 --port 8000
```

### Baseline Sharing, Slip Evidence, Feature Invalidation, and Retry

```bash
# Batch with a stable recommendation id (idempotent accounting key per member)
curl -s -X POST http://127.0.0.1:8000/api/recommendations/batch \
  -H 'Content-Type: application/json' \
  -d '{"recommendation_id":"REC-20261207-001","climbers":[
        {"member_id":"MEM-1042","max_v_grade":"V4","send_sample_count":3,
         "query_time_utc":"2026-12-06T08:00:00Z","top_k":8}]}'

# Query the batch: member slots, original anomalies (retained after retries), retry events
curl -s http://127.0.0.1:8000/api/recommendations/REC-20261207-001
curl -s http://127.0.0.1:8000/api/baseline/cohorts

# Switch one quarantined member to a single-person retry with the SAME recommendation id
curl -s -X POST http://127.0.0.1:8000/api/recommendations/REC-20261207-001/retry \
  -H 'Content-Type: application/json' \
  -d '{"climber":{"member_id":"MEM-BAD-9001","max_v_grade":"V4",
                  "query_time_utc":"2026-12-06T08:00:00Z","top_k":8}}'

# Update route features -> old score caches are evicted immediately (version/hash bump)
curl -s -X POST http://127.0.0.1:8000/api/catalog/routes \
  -H 'Content-Type: application/json' \
  -d '{"routes":[{"route_id":"BLD-VERT-004","hold_spacing_cm":77.0,...}]}'
curl -s http://127.0.0.1:8000/api/catalog/feature-state

# CLI equivalent of the batch -> single retry flow
PYTHONPATH=src python3 -m boulder_gym_rank.cli --db-path /tmp/gym.sqlite \
  recommend --input climbers.json --recommendation-id REC-20261207-001
PYTHONPATH=src python3 -m boulder_gym_rank.cli --db-path /tmp/gym.sqlite \
  retry --recommendation-id REC-20261207-001 --input corrected_member.json
```

Every recommendation row now carries an `evidence` block with the raw spacing/tilt values,
their frozen-baseline z-scores, the policy weights, each additive logit contribution, the
`baseline_id`/`stats_hash`, and a Chinese `basis_text` explaining why the route was scored
and ranked where it was.

### Docker Compose

```bash
docker compose up --build -d
curl -s http://127.0.0.1:19414/healthz
curl -s http://127.0.0.1:19414/routes
docker compose down --remove-orphans
```

## Documentation

- [System Design](docs/DESIGN.md)
- [Mathematical & Data Contracts Specification](docs/SPEC.md)
