> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# boulder_gym_rank

Indoor bouldering route ranking, wall-angle diversification, and reset-age reranking engine built on the Python 3.11 standard library.

## Overview

`boulder_gym_rank` processes climbing gym member session contexts and active route catalogs to produce balanced, fresh boulder route recommendations:

- **Climber Context Preparation (`climber_ctx_prep`)**: Normalizes member wingspan, V-grade band, mixed-timezone timestamps, and deduplicates send histories while isolating malformed requests with explicit reason codes.
- **Welford Feature Standardization (`hold_welford_norm`)**: Computes single-pass Welford mean and variance over hold spacing, wall tilt, grade gap, crux density, and incut scores with frozen inference snapshots and zero-variance protection.
- **Send Probability Ranking (`send_prob_ranker`)**: Performs shifted LogSumExp and Softmax calibration with temperature scaling and masked element-wise batch invariance.
- **Wall-Angle Diversification (`wall_angle_div_mix`)**: Allocates conserved `Decimal` slot quotas across `slab`, `vertical`, `overhang`, and `roof` walls via the Largest Remainder Method and enforces sliding-window non-consecutive mixing.
- **Reset-Age Reranking (`reset_age_rerank`)**: Filters routes against half-open `[set_at, strip_at)` reset intervals and applies exponential half-life freshness weighting.
- **Policy Versioning Vault (`route_policy_vault`)**: Manages versioned angle quota and decay policies in SQLite WAL using `BEGIN IMMEDIATE` optimistic locks and broadcasts `config_hash` invalidations to downstream caches.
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
