# boulder_gym_rank Specification

## 1. Data & Feature Contracts

### 1.1 Climber Context (`climber_ctx_prep`)
- `wingspan_cm`: finite float clamped or validated within `[115.0, 235.0]`; sentinels (`""`, `"N/A"`, `"unknown"`, `NaN`, `Inf`) fall back to `172.0` with a structured warning anomaly.
- `max_v_grade`, `flash_v_grade`: integers in `[0, 14]`. Strings such as `" v4 "`, `"V5+"`, `"VB"`, and ranges `"V3-V4"` are normalized; values outside `[0, 14]` quarantine the request with `OUT_OF_RANGE_V_GRADE`.
- `query_time_utc`: ISO-8601 timestamps with `Z` or explicit offsets (e.g. `+08:00`) converted to UTC `YYYY-MM-DDTHH:MM:SSZ`.
- `recent_sends`: deduplicated preserving first occurrence while filtering null/sentinel tokens (`CORRUPT_HISTORY_ITEM`).

### 1.2 Route Feature Vector (`hold_welford_norm`)
Ordered 5-dimensional vector:
1. `hold_spacing_cm` (cm)
2. `wall_tilt_deg` (degrees; negative = slab, 0 = vertical, positive = overhang/roof)
3. `grade_delta` (`route.v_grade - climber.max_v_grade`)
4. `crux_density` (`crux_move_count / max(20.0, hold_spacing_cm) * 100.0`)
5. `hold_incut_score` (dimensionless `[0.0, 1.0]`)

### 1.3 Mid-Grade Anchor & Baseline Cohort Sharing (`baseline_cohort`)
- The standing feature reference is always fitted on the **intermediate band** `MID_GRADE_MIN=3 .. MID_GRADE_MAX=5` (V3–V5), with the fitting climber grade fixed at the band midpoint `4`; routes outside the band never contribute to the anchor moments. If the band is empty (custom catalog), the fitter falls back to the full catalog.
- Grade bands: `beginner` V0–V2, `intermediate` V3–V5 (anchor band), `advanced` V6–V9, `expert` V10–V14.
- Member sample count `n` is resolved by precedence: explicit `send_sample_count`/`sample_count`/`total_sends`/… → length of `send_history`/`send_routes` → count of deduplicated sanitized `recent_sends` (or `len(ctx.recent_send_ids)`).
- Decision rule (`BaselineCohortService.resolve_assignment`), deterministic and persisted to `member_baseline_assignments`:
  - `n >= personal_min_samples` (default **20**): `PERSONAL_SHRUNK`, cohort key `personal:<member_id>`, reason `BASELINE_PERSONAL_SAMPLE_SUFFICIENT`; personal moments from the member's history routes are shrunk toward the anchor with weight `w = n / (n + prior_strength)` (`prior_strength=12`).
  - `n < 20` under default strategy `mid_anchor`: `SHARED_MID_ANCHOR`, every such member (any grade band) shares cohort key `cohort:mid-grade-anchor` and the identical finalized `baseline_id = mid-anchor:V3-V5:<stats_hash>`.
  - Under optional `grade_band` strategy, sparse members outside V3–V5 share `cohort:<band_key>` fitted on that band's routes; when the band has fewer than `min_band_routes=2` routes the decision falls back to the mid anchor with reason `BASELINE_COHORT_ROUTE_TOO_SPARSE_FALLBACK_MID`.
- The finalized `BaselineAssignment` (including `stats_hash`, `baseline_id`, `cohort_key`, `reason_code`, `shared_member_count`) is returned on every recommendation as the top-level `baseline` object and embedded in each slip row's `evidence`.

### 1.4 Recommendation Batch & Retry Contract (`recommendation_run`)
- A recommendation request carries a stable `recommendation_id` (server-generated `REC-<16 hex>` when omitted). The batch header lives in `recommendation_batches`; per-member slots in `recommendation_batch_members` keyed by `(recommendation_id, row_index)`; original anomalies are append-only in `recommendation_batch_anomalies`; retry attempts in `recommendation_retry_events`.
- Every accepted batch member is booked to `rank_audit_log` with `recommendation_id`, `run_kind='BATCH'`, and idempotency key `idempotency_key = "<recommendation_id>:<member_id>"` (partial unique index). A single-person retry uses `run_kind='RETRY'` and the **same** key.
- `BoulderRankLogService.record_ranking_run` returns the existing `RankAuditEntry(deduplicated=True)` and writes no second audit row or strip intercepts when the key already exists. The first retry of a previously quarantined member has no prior key row, so exactly one ledger row is created.
- Re-submitting a batch with an existing `recommendation_id` returns `{"replayed": true, ...}` from the persisted view instead of re-running.
- Original batch anomalies are never updated or deleted by retries; `GET /api/recommendations/<id>` returns `members`, `original_anomalies`, `retry_events`, and linked `audit_entries`.

### 1.5 Per-Route Score Basis (`send_prob_ranker` evidence)
Each `ScoredRouteCandidate` carries `z_spacing`, `z_tilt`, and `factor_contributions` (additive logit terms). The engine joins these with raw route features and the active `BaselineAssignment` into each recommendation entry's `evidence` block: raw values, all five z-scores, applied weights, every contribution, `baseline_id`/`stats_hash`, `rank_reason`, and a Chinese `basis_text`.

## 2. Core Mathematical Formulas

### 2.1 Single-Pass Welford Moments
For valid samples $x_1, \dots, x_n$:
$$\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \qquad M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)$$
$$\sigma_j^2 = \max\left(0, \frac{M_{2,n,j}}{n}\right), \qquad z_{i,j} = \begin{cases} 0 & \text{if } \sigma_j^2 \le 0 \text{ or } n \le 1 \\ \operatorname{clip}\left(\frac{x_{i,j} - \mu_j}{\sqrt{\sigma_j^2 + \varepsilon}}, -6.0, 6.0\right) & \text{otherwise} \end{cases}$$
with $\varepsilon = 10^{-8}$.

### 2.2 Shifted LogSumExp, Softmax, and Calibrated Send Probability
Given active calibrated logits $\{l_i\}_{i \in V}$ where $V = \{i : \text{is\_valid}_i = \text{True}\}$ and anchor $m = \max_{i \in V} l_i$:
$$\operatorname{LogSumExp}(V) = m + \log \sum_{i \in V} \exp(l_i - m)$$
$$w_i = \begin{cases} \frac{\exp(l_i - m)}{\sum_{j \in V} \exp(l_j - m)} & i \in V \\ 0 & i \notin V \end{cases}$$
Pointwise send probability uses branch-stable logistic evaluation:
$$p_i = \begin{cases} \frac{1}{1 + \exp(-l_i)} & l_i \ge 0 \\ \frac{\exp(l_i)}{1 + \exp(l_i)} & l_i < 0 \end{cases}$$
Numerical tolerance relative to high-precision `Decimal` evaluation: $|p_i - p_i^{\text{ref}}| < 10^{-9}$.

### 2.3 Half-Open Reset Validity & Freshness Decay
A route with schedule `[set_at, strip_at)` is active at query time $t$ if and only if:
$$\text{status} = \text{"active"} \quad \land \quad \text{set\_at} < \text{strip\_at} \quad \land \quad \text{set\_at} \le t < \text{strip\_at}$$
Age in days is $a = \frac{t - \text{set\_at}}{86400}$, and adjusted score is:
$$s_{\text{adj}} = s_{\text{base}} \cdot \left(1 + w_{\text{fresh}} \cdot 2^{-a / T_{1/2}}\right)$$

### 2.4 Decimal Quota Conservation (Largest Remainder Method)
Given normalized `Decimal` shares $r_c$ ($\sum_c r_c = 1$) and effective slot count $K_{\text{eff}} = \min(K, \sum_c \text{avail}_c)$:
- Floor allocation: $q_c^{(0)} = \min(\text{avail}_c, \lfloor r_c \cdot K_{\text{eff}} \rfloor)$
- Remaining slots $R = K_{\text{eff}} - \sum_c q_c^{(0)}$ distributed +1 at a time in descending order of fractional remainder $(r_c \cdot K_{\text{eff}} - q_c^{(0)})$, breaking ties by descending $r_c$ then canonical angle name.
- Conservation invariant: $\sum_c q_c = K_{\text{eff}}$.

### 2.5 Offline Evaluation Metrics & Degenerate Codes
- `DCG@K`: $\sum_{r=1}^{\min(K, |L|)} \frac{2^{g_r} - 1}{\log_2(r + 1)}$ with duplicate route IDs zero-gained after first appearance.
- `NDCG@K`: $\operatorname{DCG@K} / \operatorname{IDCG@K}$ when $\operatorname{IDCG@K} > 0$.
- Degenerate reason codes returning `0.0` safely: `EMPTY_CANDIDATES`, `EMPTY_RELEVANT`, `ALL_ZERO_GAINS`.

### 2.6 Standardized Spacing/Tilt Logit Factors & Evidence
For candidate $i$, with frozen-baseline z-scores $z^{sp}_i$ (hold spacing) and $z^{tl}_i$ (wall tilt) and policy weights $w_{sp}$ (`spacing_weight`, default `0.15`, seed policy `0.18`) and $w_{tl}$ (`tilt_weight`, default `0.10`, seed `0.12`):
$$
l^{\text{raw}}_i = l^{\text{base}}_i + b + w_{reach}(r_i - 1) + w_{sp} z^{sp}_i + w_{tl} z^{tl}_i + w_{incut} z^{incut}_i + b_{pref}\mathbf{1}_{pref} - 0.10\max(0,z^{crux}_i) - w_{grade}|g_i| - p_{repeat}\mathbf{1}_{recent}
$$
$$
l^{\text{cal}}_i = l^{\text{raw}}_i / T, \qquad p_i = \sigma_{\text{stable}}(l^{\text{cal}}_i)
$$
Because the two standardized values are additive per-route factors, changing either z (via a route feature update or baseline change) changes $p_i$, the calibrated-logit ordering used by the ranker sort, and consequently the mixer's `rerank_score = p_i (1 + freshness_bonus)` and the final diversified order. Every term is emitted in `factor_contributions` so the slip's `evidence.score_contributions` reconciles to `raw_combined_logit`.

### 2.7 Catalog Feature Fingerprint and Immediate Cache Invalidation
The catalog fingerprint is `SHA-256` over canonical JSON rows of the scoring-relevant columns (`route_id, wall_angle_type, wall_tilt_deg, v_grade, hold_spacing_cm, hold_incut_score, crux_move_count, base_quality_score, status`) sorted by `route_id`, truncated to 24 hex chars. `SqliteWalVault.upsert_routes` recomputes it inside the write transaction and increments monotonic `catalog_feature_version` only when the hash changes. `BoulderRerankEngine.upsert_catalog_routes` then drops the cached mid-anchor snapshot and calls `SendProbabilityRankerService.invalidate_for_feature_update(version, hash)`, which clears the batch score cache and appends a feature-invalidation event. Independently, the ranker cache key is `SHA-256({config_hash, feature_version, features_hash, weights, per-item route/raw/all-five-z/grade/reach/flags})`, so a changed z-value can never hit a stale entry even outside an explicit broadcast. Policy publishes/rollbacks continue to clear the same cache via `config_hash` broadcast.

### 2.8 Idempotent Batch→Retry Accounting
For recommendation $R$ and member $m$, the accounting key is $k_{R,m}=R{:}m$. The ledger insert is guarded by a partial unique index `WHERE idempotency_key IS NOT NULL` and a read-before-write dedup in `BoulderRankLogService`:
- Batch accepted member: first insert with `run_kind=BATCH`; ledger count increments once.
- Retry of a quarantined member (no prior key row): insert with `run_kind=RETRY`; ledger count increments once; retry event `ledger_deduplicated=false`.
- Retry of any member that already has the key (repeat retry or retry of a batch-accepted member): existing row returned with `deduplicated=true`; no audit/intercept insert; retry event `ledger_deduplicated=true`.
The batch anomaly table is append-only and keyed by `recommendation_id`, so the original `MALFORMED_TIMESTAMP` / `OUT_OF_RANGE_V_GRADE` / `EMPTY_MEMBER_ID` records remain queryable after a successful corrected retry.

## 3. Degenerate Reason Codes
| Code | Module | Trigger Condition |
|---|---|---|
| `EMPTY_MEMBER_ID` | `climber_ctx_prep` | Missing or sentinel `member_id` |
| `MALFORMED_TIMESTAMP` | `climber_ctx_prep` | Unparseable `query_time_utc` |
| `OUT_OF_RANGE_V_GRADE` | `climber_ctx_prep` | `max_v_grade` outside `V0..V14` |
| `INVALID_WINGSPAN` | `climber_ctx_prep` | Wingspan outside `[115, 235]` cm |
| `MASKED_INVALID_CANDIDATE` | `send_prob_ranker` | `is_valid=False` or non-finite `raw_logit` |
| `ROUTE_NOT_SET_YET` | `reset_age_rerank` | `query_time_utc < set_at_utc` |
| `ROUTE_STRIPPED_AT_BOUNDARY` | `reset_age_rerank` | `query_time_utc == strip_at_utc` |
| `ROUTE_PAST_STRIP_WINDOW` | `reset_age_rerank` | `query_time_utc > strip_at_utc` |
| `INVALID_RESET_WINDOW` | `reset_age_rerank` | `strip_at_utc <= set_at_utc` |
| `STALE_POLICY_VERSION` | `route_policy_vault` | `expected_version != active_version` |
| `EMPTY_CANDIDATES` | `climb_ndcg_eval` | Empty ranked route list |
| `EMPTY_RELEVANT` | `climb_ndcg_eval` | Empty relevant send map |
| `ALL_ZERO_GAINS` | `climb_ndcg_eval` | All relevant send gains are `<= 0` |
| `BASELINE_SHARED_MID_GRADE_ANCHOR_LOW_SAMPLES` | `baseline_cohort` | `sample_count < personal_min_samples` and member joins the V3–V5 anchor cohort |
| `BASELINE_SHARED_GRADE_COHORT_LOW_SAMPLES` | `baseline_cohort` | Grade-band strategy: sparse member joins its V-band cohort |
| `BASELINE_COHORT_ROUTE_TOO_SPARSE_FALLBACK_MID` | `baseline_cohort` | Band has fewer than `min_band_routes` routes; decision falls back to the mid anchor |
| `BASELINE_PERSONAL_SAMPLE_SUFFICIENT` | `baseline_cohort` | `sample_count >= personal_min_samples`; personal shrunk baseline selected |
| `BASELINE_PERSONAL_NO_HISTORY_ANCHORED` | `baseline_cohort` | Personal eligibility but no resolvable send-history routes; anchor used |
| `RECOMMENDATION_MEMBER_ERROR` | `rerank_engine` | Per-member pipeline exception isolated inside a batch so the batch and retry trail survive |
| `RETRY_CLIMBER_QUARANTINED` | `recommendation_run` | A single-person retry payload still fails climber sanitization |
