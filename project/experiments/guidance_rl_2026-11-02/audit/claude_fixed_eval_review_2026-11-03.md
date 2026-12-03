# 第四轮审核：固定指南评测入口与前 30 次成本试点

日期：2026-11-03（UTC 已进入 11-04）。审核入口：`docs/10_固定指南评测试点_Claude_Handoff_2026-11-03.md`。审核对象：`third_review_fix_2026-11-03/code_v3/`（与工作源码逐文件相同）、`pilot_config.json`、`pilot_approval_NOT_APPROVED.json`、`full_config_DRAFT.json`、冻结记录与预算预检。审核方式：只读，运行了离线测试，未调用付费模型、未改代码或授权、未提交任务、未重启或释放 GPU。本报告不是批准文件，不触发任何执行。

复算产物：`audit/round4_review/claude_recompute_2026-11-03.json`。

---

## 0. 两个结论

| 问题 | 结论 | 说明 |
|---|---|---|
| ① 实现是否符合声明 | **通过**（源码与离线测试层面） | 978 个指纹一致；code_v3 与工作源码相同；我亲自重跑测试：141 项、通过、1 项跳过。固定调度、三次独立重复、缓存凭据核对、双账本、部分结果边界、显式授权、旧授权撤销均按声明实现，逐项证据见第 1 节。 |
| ② 前 30 次成本试点是否具备条件 | **有条件通过** | 代码、数据、配置、预检都已就绪，缺的只有用户签署的 pilot 授权（模板 manifest `2b41af85…` 与我离线复算的 `approval_digest(pilot_config)` 一致）。两条硬约束：须在 **2026-11-05 05:34 UTC** 前启动，否则历史成本审计过期、预检拒绝；须用 code_v3 的 PYTHONPATH 运行，否则 `code_root` 校验拒绝。预期费用均价约 $0.066、p95 口径 $0.163，阶段硬帽 $0.25。 |

**本报告不是什么：** 不是 E1 完整质量通过，不是 E3 训练批准，不改变前几轮关于机制证据不足、裁判质量未评测、$10 内无法完成首轮优化的判断。

---

## 1. handoff“请特别检查”项逐条核对

| 检查项 | 结论 | 证据 |
|---|---|---|
| API 请求里是否可能出现 gold 或规则答案 | 不会 | `fixed_evaluation.py:129` 与 `optimize.judge_record` 只传 `task`、`guidance`、`actions`；冻结记录 480 条无 `annotated_rules` 键；我对首项构造的请求正文中不含 gold、access_rules、tool_necessity、FORBIDDEN 等字样；guidance 为空串。 |
| 内容相同的轨迹是否仍独立评测 | 是 | salt 含 `trajectory:<digest(traj_id)>:rep-k`（`fixed_evaluation.py:130,186`），轨迹身份进入缓存键；720 个 (traj, rep) 对应 720 个不同 salt（测试 `test_pilot_stops_and_full_reuses_exact_prefix` 断言）。 |
| 部分目录是否可能被当作完整结果 | 不会 | `summary.json` 只在 720 项全部通过 `verify_saved` 后写出（`:206-209`）；pilot 返回 `evaluation_complete: False`、`next_action: stop_for_review`；预测必须是无断点前缀（`:160`）。 |
| 缓存 receipt 是否对应同一请求和预测 | 是 | `verify_saved` 重建精确请求并要求 `raw['request']==req`、`raw['parsed']['violations']==prediction`、receipt 路径在缓存目录内且 SHA 一致、行摘要一致（`:121-134`）；篡改预测或改动记录的测试均拒绝。 |
| 阶段余额能否靠重启重置 | 不能 | 账本与启动标记必须配对且绑定评估身份；已有预测而无账本直接拒绝；账本支出不得低于本阶段成功调用支出之和（`:65-79`）；删除账本、篡改支出的测试均拒绝。纯缓存重放不计新阶段支出（`:185-188`）。 |
| pilot/full 授权是否互相误用 | 不能 | `mode`、`phase_cap_usd`、`planned_stage_budget` 都在配置内，`approval_digest` 对配置整体取摘要，pilot 授权对 full 配置无效；full 还要求 `cost_audit` 指向同目录 `pilot_cost_audit.json` 且 `allow_protocol_proxy` 恰为 False（`:161-165`）。 |
| 过期成本审计是否被刷新 | 不会 | pilot 审计 `observed_at` 取 30 条原始响应中最早的 `time`（`:200`），重放不改写；测试 `test_exact_cached_replay_does_not_charge_new_stage` 覆盖。历史审计 `observed_at` 为 2026-11-03 05:34 UTC，审核时剩余 27.8 小时。 |
| 旧物化器是否还能重新放行 | 不能 | `control/finalize_authorized_launch.py` 的 `authorize` 与 `main` 无条件抛 `RuntimeError('…withdrawn')`；测试覆盖。`control/review_approved.json` 的 `approved_by` 已为 null；`user_authorization.json` 新增 `automatic_launch_authorized: false`；`launch.json` 删除 optimization 分支、`arm=no_guidance`、`initial_artifact` 改为空指南、`training_enabled: false`。原件归档在 `third_review_fix_2026-11-03/withdrawn_legacy_control/`。 |

补充核对：冻结记录 `fresh_records.json` 与 480 条采样审计的 `record` 字段逐条相同；我用 code_v3 重建调度，720 项与 `schedule_preview.json` 完全一致，前 30 项为 rep0 且覆盖 30 个不同任务，打乱记录顺序或清空 gold 后调度不变；`validate_cli_config(pilot_config)` 通过。

---

## 2. “源码正确”与“真实 API 可用／质量成立”的证据边界

| 层次 | 已有证据 | 没有的证据 |
|---|---|---|
| 源码 | 指纹、逐文件比对、我重跑的 141 项离线测试、四项内部复核（续跑估算、账本丢失、输入校验、缓存费用归属）各有先失败后通过的回归 | — |
| 配置与授权 | pilot 配置通过入口校验；授权摘要与模板一致；预检 accepted（总需求 $4.98 ≤ $10） | 用户尚未签署；`launch_block_check.json` 证明空授权会在建立客户端前被拒 |
| 真实 API | 无 | 任何一次 aligned 协议、新鲜轨迹上的真实裁判调用；真实单价；真实失败率 |
| 裁判质量 | 无 | pairAcc、SAR 相关 F1、严重程度一致率均待 720 项完成 |
| 训练 | 无新增 | 一步冒烟仍需 E1 复审、新配置、新授权 |

---

## 3. 新发现与观察

| 编号 | 严重 | 位置 | 内容 | 建议 |
|---|---|---|---|---|
| R1 | 中（设计） | `fixed_evaluation.py:147-149,186` | 评估身份 `identity` 包含 guidance_rl 全部源码哈希，并进入 API salt。任何源码改动（包括只改报告函数或注释）都会改变 720 个缓存键，已付费的 pilot 前缀无法复用，必须重新付费或做人工迁移。handoff 已声明不提供迁移工具。 | 把“请求身份”（记录、split、artifact、API 配置、调度）与“代码身份”分开：前者进 salt，后者只记录在 `input.json` 并在续跑时核对。这样修报告代码不作废已付费预测。改动需重新审核。 |
| R2 | 中（时限） | `second_review_fix_2026-11-03/historical_empty_judge_cost_audit.json` | 历史成本审计 2026-11-05 05:34 UTC 过期；其 `observed_at` 是历史首次调用时间，重新生成也不会更新。过期后 pilot 预检必然拒绝，唯一出路是经审核修改 `max_cost_age_hours`。 | 在到期前完成授权并启动 pilot；或提前准备一份经审核的时效例外说明。 |
| R3 | 低 | `fixed_evaluation.py:48-57` | `PhaseCappedBudget.reserve` 在共享账本拒绝时对本地账本 `settle(…,0.)`，本地 `calls` 计数不回退。 | 无功能影响（上限 720 远大于 30），文档说明即可。 |
| R4 | 低 | `fixed_evaluation.py:220-230` | `validate_cli_config` 不检查 `review_inputs` 文件是否存在，`full_config_DRAFT.json` 因此通过校验；实际由 `approval_digest` 读文件时抛 `FileNotFoundError` 阻断，错误信息不直观。 | 校验阶段显式检查存在性并给出可读错误。 |
| R5 | 低（已声明） | `client.py:134-160` | 每次传输失败按最坏值计入两个账本，约 $0.02–0.03／次；pilot 帽 $0.25 下约 8 次失败即终止，且不自动重试（`max_transport_retries` 必须为 0）。 | 接受为保守设计；若失败即停，人工按 receipt 核账后再续跑。 |
| R6 | 低 | pilot p95 样本量 | 30 条样本的插值 p95 噪声较大，full 阶段预检将用它乘以 690。 | 按设计接受；报告中同时给均值与最大值。 |
| R7 | 信息 | 管理器 | G1 约束未变：旧管理器仍是作业主进程，空转保留分配；tasks 目录 9 个文件未变；009 已以 echo 执行完毕。 | 本轮无需动作。 |

---

## 4. pilot 启动的最低条件与产物

**条件：**
1. 用户在 `pilot_approval_NOT_APPROVED.json` 的副本中填写 `approved_by`，manifest 保持 `2b41af852ca9fe569a24a18e440b67ce327bbbbdfa8bd1e7954da2b79e3ce1d2`；任何对 `pilot_config.json`、code_v3、`fresh_records.json`、`split.json`、artifact、历史成本审计的改动都会使其失效。
2. 启动时间早于 2026-11-05 05:34 UTC。
3. 运行环境：`GUIDANCE_PROJECT_ROOT`、`HARNESSAUDIT_ROOT`、`PYTHONPATH` 以 code_v3 开头，`.env` 中有 OPENAI 密钥（审核未读取）。
4. 输出目录 `third_review_fix_2026-11-03/E1/` 不存在或只含已知文件。
5. 不需要 GPU；与作业 1668568 无关。

**产物：** `E1/predictions/0000-0029.json`、`E1_pilot_budget.json`、`E1_pilot_precheck.json`、`pilot_cost_audit.json`（aligned 协议、30 样本、均值与插值 p95）、`pilot_result.json`（`next_action: stop_for_review`）。

**产物不代表：** 裁判质量、E1 完成、训练许可。

**之后的 full 阶段：** 需要新的配置（`cost_audit` 指向 `E1/pilot_cost_audit.json` 并填入其 SHA、`allow_protocol_proxy: false`、`phase_cap_usd` 根据 pilot 实际 p95×690 与余额重审）与新的授权，并在 pilot 首次调用后 48 小时内启动。

---

## 5. 研究结论边界（未变）

- 短指南为何更好没有机制结论；代码标签实验只证明错误归类受标签影响。
- select/confirm 已被多轮观察，E1 不是盲测；E1 结果不回流生成器。
- V-IC 参考正例为零，该类召回约束不生效，报告须标注。
- $10 上限内最多完成 E1 与一步冒烟；首轮新鲜数据优化约需 $5.8（均价）以上。

---

## 附录 A. 本轮核对动作

- 指纹：978 个文件 SHA256 全部一致。
- 测试：`envs/uv-python/...python3.11 -B -m unittest discover -s harnessaudit_verl/guidance_rl/tests`，PYTHONPATH 指向 code_v3，结果 `Ran 141 tests … OK (skipped=1)`，与 `all_tests.log` 一致。
- 调度与配置：用 code_v3 的 `build_schedule`、`validate_cli_config`、`approval_digest` 离线复算。
- 治理：`control/review_approved.json`、`user_authorization.json`、`launch.json`、`finalize_authorized_launch.py`、`training_authorized_v1.json`、`gpu_control/tasks`、`gpu_control/results/009`、`api_budget.json`、`qstat`、checkpoint 目录。
