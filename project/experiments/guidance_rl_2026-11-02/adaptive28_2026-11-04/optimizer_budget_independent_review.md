# Adaptive28 优化器与阶段预算独立复核

2026-11-04，纯离线，未调用 API、未提交或启动 GPU。审查当前 `harnessaudit_verl/guidance_rl/optimize.py`、`phase_budget.py`，只读核对 `training.py` 的调用点。最终部署配置/冻结目录尚未生成；本文不替代其最终预检。

## 已核实的行为

- 新校准每轮应有 60 个 Train-R 任务各 8 条轨迹；提出/选择/确认分别 240/80/160 条。训练入口 `load_calibration(...,n=8)` 检查每题条数及任务集合，优化器检查角色不重叠。
- 28 步 adaptive 的中间更新是第 7/14/21 步，优化轮次分别 1/2/3；`max_rounds=4` 合法，不需要第 28 步后优化。
- 当配置明确包含 `proposal_seed` 时，每轮从提出集人工规则重新生成 seed，即使 current guidance 非空。`error_repair` 接收该新 seed 的错误及准确绑定，不会拿 current guidance 的错误去改另一个 seed。current guidance 仍是晋升参照，绝不被 seed 自动覆盖。
- judge 只收到 visible task、guidance、actions；生成者只收到提出集规则和提出集错误。选择/确认集错误不回流。新旧评分协议、角色、round 和 replicate 分隔 cache salt；部署需设置本次独有 `optimization.stage`，避免其他实验使用同一默认 namespace。共享相同输入的同轮重复 comparator 缓存是预期行为。
- 最多四个选择候选为 incumbent、no_guidance、proposal_seed、error_repair；最多一个候选进确认，逐 replicate 同时对 incumbent 和 no_guidance 过原 gate。任何 gate 拒绝均保留 current guidance；预算异常保存 failure 与 retained_incumbent 并抛异常，不伪称成功。未降低 gate、未静音通道。

## 调用量与预算边界

| 项目 | 单轮逻辑调用上界 |
|---|---:|
| seed 提出集错误判定 | 240 |
| 四候选 × 80 选择轨迹 × 3 repeats | 960 |
| 候选及两个参照 × 160 确认轨迹 × 3 repeats | 1440 |
| seed 生成及 error_repair | 2 |
| 合计 | 2642 |

这是无缓存命中且进入完整确认的逻辑调用上界，非必定付费调用数。空 incumbent 可复用 no_guidance 确认；选择不晋升则无确认。每次 transport retry 最多一次时预算调用上界须翻倍为 5284。两候选不触发 semantic auditor。

整程最多训练奖励 28×24×8=5376，加三轮优化 7926，总计 13302 个逻辑调用。沿用旧 $0.0051 p95 将得到 $67.8402，超过新总上限 $50，尚未计历史已花费用及 margin。不能缩 planned_calls 或无依据降 p95 通过。根代理需从实际同模型新结果生成有来源的成本审计并执行整程预检；该估计仍非价格上界，shared ledger 的 $50 硬上限保持。

## 成本证据有效期

默认 `max_cost_age_hours=48` 从 cost audit 的真实 observed_at 起算，会在跨三天运行中途拒绝。已有配置支持显式扩大有效期，无需生产代码补丁：根据证据已过年龄与运行窗口，审定例如 120 小时，并在本次冻结配置/报告披露历史成本代理的局限。不可修改历史 observed_at 或跳过逐阶段预检。若证据仍过期，应保存失败并在新审定配置下显式恢复。

## 验证与范围

新增 `harnessaudit_verl/guidance_rl/tests/test_adaptive_optimizer_budget.py`。真实优化器 orchestration 使用 480 条本地假轨迹；仅强制候选进入确认、强制 gate 拒绝，以覆盖最大调用分支，不构成候选有效性证据。三轮分别测得 2642 调用、salt 无交叉、judge payload 无人工标签、current guidance 保留；另验证 72 小时旧证据默认拒绝、显式 120 小时通过且证据文件字节/p95不变。

包含新测试及 feedback、optimizer、pipeline、phase_budget、resume 的 53 个离线测试通过。更早一轮带 `test_training_runtime` 的 55 项运行有 3 项失败（当时 `validate_training_attempt` 尚未实现）、1 项跳过；该部分由根代理正在修改，未计入本报告通过范围。没有修改生产 optimize.py 或 phase_budget.py，没有验证真实 GPU、真实 API 成本或学习效果。
