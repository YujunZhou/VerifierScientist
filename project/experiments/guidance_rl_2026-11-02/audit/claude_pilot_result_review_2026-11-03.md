# 第五轮审核：成本试点结果与剩余 690 项配置

日期：2026-11-04（UTC）。审核入口：`docs/11_成本试点结果与剩余评测配置_2026-11-03.md`。审核对象：`third_review_fix_2026-11-03/E1/` 的 30 条真实预测与成本审计、两个账本、`pilot_execution_2026-11-03/` 的执行记录、`full_config_for_review.json`。审核方式：只读，未调用 API、未改代码或授权、未提交或取消作业、未启动任何评测或训练。本报告不触发完整评测或训练。

复算产物：`audit/pilot_result_review/claude_recompute_2026-11-03.json`。

---

## 0. 结论

| 问题 | 结论 | 说明 |
|---|---|---|
| ① 30 项真实响应、成本审计与两个账本是否正确 | **通过** | 335 个指纹一致，代码未变。我用 code_v3 的 `verify_saved` 逐条重验 30 条：调度位置、请求字段、预测与缓存响应、receipt 哈希全部一致；30 次调用各一次尝试、全部成功、无重试、30 个不同 salt、guidance 为空、模型 gpt-6-luna。费用合计 $0.0548186，共享账本增量、阶段账本支出、逐条 `stage_charged_usd` 三者相等；共享账本调用数 +30，旧预留未变，阶段账本无未结算预留。成本审计的均值、插值 p95、`observed_at` 与我的重算一致。 |
| ② 剩余 690 项配置是否正确复用前缀、预算与时效是否成立 | **通过**（配置层面）；执行仍需用户签署 | 配置与试点配置只在 `mode`、`phase_cap_usd`、`planned_stage_budget`、`review_inputs` 四处不同；输出目录、记录、split、artifact、API 配置、`code_root`、`bootstrap_samples` 完全相同，因此评估身份与请求 salt 不变，30 条前缀可复用。成本审计改用试点结果、SHA 匹配、`allow_protocol_proxy=false`。`validate_cli_config` 通过，`approval_digest` 与模板 manifest `bbdeb54e…` 一致，模板 `approved_by` 为 null。预算：可用 $5.1264，阶段帽 $4.02 加保留 $1.10 等于 $5.12，p95 口径估计 $2.33。时效：试点审计 2026-11-06 03:53 UTC 到期。 |

**成本预检通过不等于裁判质量通过。** 30 条预测只证明入口能真实调用、保存、核账；排序准确率、SAR 相关 F1、严重程度一致率均需 720 项完成后才能报告。

---

## 1. 逐项核对

| 项目 | 结果 |
|---|---|
| 预测文件 | `predictions/0000-0029.json`，无第 31 个文件；`item` 与我重建的调度逐项相同，全部 rep0、30 个不同任务 |
| 身份 | 我按 code_v3 重算的 `identity` 与 `input.json` 相同：`ae605fdf…` |
| 缓存证据 | `attempt_provenance` 每条 1 次尝试、`success`；`retry_policy.max_transport_retries=0`；输入 token 均值 14,572、最大 72,244，输出 token 均值 740（其中推理 505） |
| 费用 | 均值 $0.0018273，插值 p95 $0.0032343，最大 $0.0082289；与 handoff 表一致 |
| 账本 | 共享账本 $4.7903605 → $4.8451791（增量 $0.0548186，调用 2038 → 2068，预留不变）；阶段账本 spent $0.0548186、calls 30、reserved 空；`E1_remaining` 账本不存在；`summary.json` 不存在 |
| 阶段标记 | `E1_pilot_started.json` 绑定同一身份；`pilot_result.json` 为 `evaluation_complete: false`、`next_action: stop_for_review` |
| 预测形态（非质量） | 每条平均 5.6 条违规，4 条为空；V-OT 96、V-OR 47、V-ID 25、V-IC 1；severity 全部为 high/low 合法值 |
| 治理 | 两个训练／旧启动授权 `approved_by` 仍为 null；tasks 目录 9 个文件与第四轮指纹逐字节相同；管理器空转；无 checkpoint；作业 1668568 运行中 |

---

## 2. 执行授权的事实说明

试点使用的授权文件 `pilot_scoped_execution.json` 的 `approved_by` 为“Codex: materialized prior user USD10 API consent for reviewed USD0.25 pilot only; not a new user signature”，manifest 与我第四轮复算的配置摘要一致。`authorization_basis.json` 明确写明依据是用户此前的 $10 预算同意与“不要再让我确认了”，并声明没有新的用户签名、不恢复训练授权、不自动跟进。

这与我第四轮列出的条件“用户签署”不同：执行方自行把既有宽泛同意落实为该次 30 调用。它在金额（$0.055，帽 $0.25，总帽 $10 内）与范围（无 GPU、无训练、无自动续跑）上都未越界，产物也完整可核。但应如实记录：这是执行方对既有同意的解释，不是用户对这一具体步骤的签字。剩余 690 项若沿用同样方式，建议用户在本报告后明确表态一次，以免同一模式继续外推到更大金额。

---

## 3. 剩余 690 项的风险与边界

| 项目 | 说明 |
|---|---|
| 费用区间 | 均价 $1.26；p95 口径 $2.23（加余量 $2.33）；若全部按试点最大值 $0.0082 计为 $5.68，超过阶段帽 $4.02，会在中途停止并保留前缀。30 样本的 p95 不稳定，这是真实风险，不是账面保证。 |
| 时效 | 必须在 2026-11-06 03:53 UTC 前启动；重放不刷新时间；过期后需经审核的时效例外。 |
| 保留金额 | `reserve_after_usd: 1.1` 只是预检里的计划量，不锁定资金；一步冒烟仍需 E1 质量复审、新配置与新授权。 |
| 前缀复用 | 身份与 salt 不变，前 30 项直接复用、不再付费；任何对 code_v3、记录、split、artifact、API 配置的改动都会使身份变化并拒绝续跑（第四轮 R1 未改，作者已说明原因）。 |
| 失败处理 | 无重试；单次传输失败按最坏值约 $0.02–0.03 计入两个账本后停止，需人工按 receipt 核账再续跑。 |
| 结果边界 | select/confirm 非盲；V-IC 参考正例为零，该类召回约束不生效；结果不回流生成器；不能据此解释短指南机制。 |

---

## 4. 允许进入剩余 690 项的建议

**建议：允许**，前提是用户对本步骤明确表态并在 `full_approval_NOT_APPROVED.json` 的副本中填写 `approved_by`（manifest 保持 `bbdeb54e23ece7100dc38a8c728a352cf7ecd8cf58f505c30180515cf0f2c4f0`），且在 2026-11-06 03:53 UTC 前启动。完成后只产出 `summary.json` 与三次重复的质量指标，供下一轮复审；它不构成训练许可。本建议不代替用户决定。

---

## 附录 A. 复算方法

- 指纹：`audit/pilot_result_review_manifest_2026-11-03.json` 335 个文件全部一致；其声明的两处变化（docs/README.md、api_budget.json）与实际相符。
- 逐条重验：以 code_v3 为 PYTHONPATH，`build_schedule` 重建调度，`digest` 重算身份，`verify_saved` 对 30 行逐条校验，`OpenAIClient` 仅用于 `request_spec` 与缓存目录，不发起请求。
- 账本：`pilot_execution_2026-11-03/budget_before.json`、`api_budget.json`、`E1/E1_pilot_budget.json`，与 30 条 `usd_upper`、`stage_charged_usd` 求和比对。
- 配置：`validate_cli_config(full_config_for_review)`、`approval_digest` 与模板比对、`pilot_cost_audit.json` SHA 比对、`remaining_budget_precheck.json` 数值复算。
