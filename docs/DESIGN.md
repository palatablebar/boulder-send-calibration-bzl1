# 室内抱石攀岩线路精排与岩壁仰角打散及定线时效重排设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：基于 Python 3.11 纯标准库构建室内抱石攀岩线路精排、岩壁仰角滑动打散与定线换线时效重排后端服务，结合 SQLite WAL 事务版本管理与原子文件导出保证线上策略切换一致。
- 目标场景：攀岩馆定线团队与会员推荐系统根据会员臂展、V 级能力与历史完攀记录，从在壁候选线路中过滤已下线线路、按新线衰减加权并均衡输出平板/垂直/仰角/屋檐线路终排单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `climber_ctx_prep` | 岩友臂展、V 级水平与历史完攀请求归一化及异常隔离 | `CLI recommend` / `POST /api/climbers/prepare` | `src/boulder_gym_rank/climber_ctx_prep/service.py` | `tests/test_climber_ctx_prep.py` |
| `baseline_cohort` | 中级 V3–V5 锚点拟合、样本阈值决策、稀疏会员共用基准与个人基准向锚点收缩、队列成员持久化 | `POST /api/baseline/resolve` / `GET /api/baseline/cohorts` | `src/boulder_gym_rank/baseline_cohort/service.py` | `tests/test_baseline_cohort.py` |
| `hold_welford_norm` | 单趟 Welford 岩点间距/倾角稳健标准化与零方差防除零 | `POST /api/features/welford` | `src/boulder_gym_rank/hold_welford_norm/service.py` | `tests/test_hold_welford_norm.py` |
| `send_prob_ranker` | 平移 LogSumExp/Softmax 完攀概率校准、间距/仰角 z 因子入 logit、因子依据与掩码批不变精排 | `POST /api/rank/send-prob` | `src/boulder_gym_rank/send_prob_ranker/service.py` | `tests/test_send_prob_ranker.py` / `tests/test_feature_evidence_cache.py` |
| `wall_angle_div_mix` | Decimal 最大余额法角度配额守恒与滑动窗不连屏打散 | `POST /api/mix/wall-angle` | `src/boulder_gym_rank/wall_angle_div_mix/service.py` | `tests/test_wall_angle_div_mix.py` |
| `reset_age_rerank` | 定线换线 `[set_at, strip_at)` 半开区间过滤与半衰期衰减 | `POST /api/rerank/reset-age` | `src/boulder_gym_rank/reset_age_rerank/service.py` | `tests/test_reset_age_rerank.py` |
| `route_policy_vault` | 仰角配额与衰减政策 WAL 乐观锁发版/回切及配置哈希失效 | `CLI policy-publish` / `POST /api/policy/publish` | `src/boulder_gym_rank/route_policy_vault/service.py` | `tests/test_route_policy_vault.py` |
| `recommendation_run` | 推荐批次头/成员槽/原始异常追加留痕/单人重试事件与幂等键编排 | `POST /api/recommendations/batch` / `POST /api/recommendations/{id}/retry` | `src/boulder_gym_rank/recommendation_run/service.py` | `tests/test_recommendation_retry.py` |
| `boulder_rank_log` | 线路重排与换线拦截台账持久化、幂等记账去重及 `os.replace` 原子导出 | `GET /api/audit/logs` / `POST /api/audit/export` | `src/boulder_gym_rank/boulder_rank_log/service.py` | `tests/test_boulder_rank_log.py` |
| `climb_ndcg_eval` | 离线 NDCG@K、MRR 与仰角覆盖率评测及空集除零保护 | `CLI eval` / `POST /api/eval/offline` | `src/boulder_gym_rank/climb_ndcg_eval/service.py` | `tests/test_climb_ndcg_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 极端大/小完攀 Logits（如 `±500`） | 直接指数运算触发 `OverflowError` 或 `NaN` | 计算平移最大值锚点 `max(valid_logits)` 后再做 `exp` 与分段稳定 Sigmoid | `src/boulder_gym_rank/send_prob_ranker/service.py` | `tests/test_send_prob_ranker.py::TestSendProbRanker::test_extreme_logits_shifted_softmax_stability` |
| 大常数偏置或全相同岩壁特征列 | 双趟平方差出现负方差 `NaN` 或零方差除零崩溃 | 单趟 Welford 在线累积均值与 `M2`，并在 `sqrt(var + eps)` 加稳定项、常数列置零 | `src/boulder_gym_rank/hold_welford_norm/service.py` | `tests/test_hold_welford_norm.py::TestHoldWelfordNorm::test_zero_variance_and_large_offset_stability` |
| 混合无效填充位批推理 | 批内重新统计或未屏蔽填充位导致同一线路得分漂移 | 推理态锁定冻结 Welford 统计量，逐条元素打分且无效掩码严格排除出 Softmax 分母 | `src/boulder_gym_rank/send_prob_ranker/service.py` | `tests/test_send_prob_ranker.py::TestSendProbRanker::test_masked_batch_invariance_vs_single` |
| 换线拆线日临界时刻 `t == strip_at` | 闭区间判断误将当日已拆线路继续推荐给会员 | 强制半开区间 `[set_at, strip_at)` 与 `strip_dt <= set_dt` 退化区间拦截 | `src/boulder_gym_rank/reset_age_rerank/service.py` | `tests/test_reset_age_rerank.py::TestResetAgeRerank::test_half_open_boundary_excludes_strip_at` |
| 仰角目标比例循环小数舍入 | 各仰角独立四舍五入后总配额偏离目标 `top_k` | 全程 `Decimal` 运算配合最大余额法分配余数并校验守恒和 | `src/boulder_gym_rank/wall_angle_div_mix/service.py` | `tests/test_wall_angle_div_mix.py::TestWallAngleDivMix::test_decimal_largest_remainder_quota_conservation` |
| 策略版本并发写入冲突 | 携带旧版本号的提交无条件覆盖当前生效配额规则 | SQLite WAL `BEGIN IMMEDIATE` 事务内校验 `expected_version`，冲突抛出异常并回滚 | `src/boulder_gym_rank/route_policy_vault/service.py` | `tests/test_route_policy_vault.py::TestRoutePolicyVault::test_stale_version_publish_rejected` |
| 策略换版/回切后下游缓存复用 | 精排计划、换线过滤和台账摘要仍命中旧配置哈希结果 | 重算 `config_hash` 并向 `send_prob_ranker`、`reset_age_rerank`、`boulder_rank_log` 广播失效 | `src/boulder_gym_rank/route_policy_vault/service.py` | `tests/test_route_policy_vault.py::TestRoutePolicyVault::test_config_hash_broadcast_invalidation` |
| 会员样本少却逐人拟合基准 | 个人 Welford 矩随少量样本剧烈波动，且每人一个基准导致冻结快照/缓存无法跨会员复用 | 一律以中级 V3–V5 线路拟合锚点；`sample_count < 20` 的会员按年级/默认中锚队列共用同一 `baseline_id` 与 `stats_hash`；达阈值会员才使用向锚点收缩的个人基准，决策落库可查 | `src/boulder_gym_rank/baseline_cohort/service.py` | `tests/test_baseline_cohort.py` |
| 间距/仰角标准化值只进特征向量不影响估分 | 推荐单无法解释排序依据，标准化改造对结果不可观测 | `z_spacing`/`z_tilt` 以 `spacing_weight`/`tilt_weight` 加性进入校准 logit 并改变排序；每条推荐附带 `evidence`（原始值、z 值、权重、逐项贡献、基准哈希、中文依据） | `src/boulder_gym_rank/send_prob_ranker/service.py`、`rerank_engine.py::build_recommendation_evidence` | `tests/test_feature_evidence_cache.py` |
| 线路特征更新后旧估分缓存仍命中 | 改了支点间距/仰角等特征，推荐仍返回旧分数与旧排序 | 路由 upsert 事务内重算目录特征指纹并递增 `catalog_feature_version`，引擎随即清空 ranker 缓存并记录失效事件；缓存键同时包含版本/指纹与全部 z 值 | `src/boulder_gym_rank/sqlite_vault.py`、`rerank_engine.py::upsert_catalog_routes` | `tests/test_feature_evidence_cache.py::TestEngineSlipEvidenceAndFeatureInvalidation` |
| 同一次推荐批量改单人重试导致重复记账 | 重试再写一条台账/拦截记录，批次与单人结果无法对账；原批次异常被覆盖丢失 | 批次与重试共用 `recommendation_id` 与幂等键 `<rec>:<member>`，台账部分唯一索引 + 写前去重返回 `deduplicated=True`；批次异常表只追加，重试事件单独留痕，批次视图可查全部 | `src/boulder_gym_rank/recommendation_run/service.py`、`boulder_rank_log/service.py` | `tests/test_recommendation_retry.py` |
| 离线评测无相关完攀或空候选集 | 直接除以 `IDCG` 或 `len(relevant)` 触发 `ZeroDivisionError` | 显式分桶 `EMPTY_CANDIDATES`、`EMPTY_RELEVANT`、`ALL_ZERO_GAINS` 并安全返回 `0.0` | `src/boulder_gym_rank/climb_ndcg_eval/service.py` | `tests/test_climb_ndcg_eval.py::TestClimbNdcgEval::test_empty_candidates_and_empty_relevant_safe_return` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`policy_revisions` 版本号在 `BEGIN IMMEDIATE` 事务内严格递增，仅允许单一 `is_active = 1` 修订生效；每次发布或回切必刷新 `config_hash` 并同步清空下游三个缓存持有人。
- **批不变性与配置配额守恒**：同一会员与有效候选线路在 `batch=1` 与混合无效填充位批推理中，校准得分与 Softmax 权重差异 `< 1e-9`；任意正权仰角配置下分配的名额总和恒等于 `min(target_k, available_count)`。
- **基准锚点与队列共享不变式**：所有会员的特征标准化参考矩默认来自且仅来自 V3–V5 中级线路拟合快照；`sample_count < 20` 的会员在默认策略下取得完全相同的 `cohort_key=cohort:mid-grade-anchor` 与 `baseline_id`（含同一 `stats_hash`）；个人收缩基准的权重恒为 `n/(n+12)` 且结果确定性可复算；每次决策均 upsert 进 `member_baseline_assignments`。
- **特征变更即失效不变式**：`upsert_catalog_routes` 返回后 `SendProbabilityRankerService.cache_size == 0` 且 `feature_version` 与 `catalog_meta` 一致；特征指纹未变的重复写入不递增版本号，任何指纹变化必使版本 +1；缓存键含全部五个 z 值，陈旧 z 不可能命中旧键。
- **推荐记账幂等不变式**：同一 `(recommendation_id, member_id)` 在批次、重复单人重试或已接受会员重试下，`rank_audit_log` 至多一行（部分唯一索引 + 写前去重），`strip_intercept_log` 不随去重重试重复写入；`recommendation_batch_anomalies` 只追加不更新，成功重试后原批次异常仍可经 `GET /api/recommendations/<id>` 查到。
- **原子持久化与可重放性**：台账导出先写入同目录临时文件并调用 `os.fsync()`，再通过 `os.replace()` 原子替换目标路径；所有核心算法与样例数据在确定性输入下重复执行结果完全一致。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖外网模型权重、GPU 或外部数据库服务。
- 已知非目标范围：不包含攀岩馆传感器硬件串口采集、实时视频动作识别与在线梯度训练调度。
