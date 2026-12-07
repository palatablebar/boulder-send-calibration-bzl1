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
