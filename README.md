# VerifierScientist · G04.3

**当前执行 [G04.3 一次交接](chain/README.md)。** 首台只读核账与复现，程序择一放行 216 块主实验或 112 块名册对照。现场 Agent 根据 CHAIN_READY 加节点，无需中途等回信。旧 G04.2 已完成 390 块，禁止补跑、恢复或改动。

[当前状态](coordination/STATUS.md) · [执行步骤](coordination/HANDOFF.md) · [匿名文字回报](docs/SYNC.md)

## 原批研究设计，供查阅

|模块|固定抽样|要回答的问题|
|---|---|---|
|[A 接口](g04/AB.md)|112 个 4B 根、80 个 9B 根|名册、动作格式、岗位枚举、协调提示，哪里能修复错派？|
|[B 跨轮控制](g04/AB.md)|112 个 4B 根|持续提醒相对一次拦截和等量重试，能否保住交付？|
|[C 评审校验](g04/C.md)|4B 和 9B 各 32 个合成组|能否稳定选择、改正错选并保住原有正确选择？|
|[D 介入时点](series/FACTORS.md)|224 根 × 4 格|只在首派前约束和交接后继续约束，差别多大？|
|[E 模型规模](series/FACTORS.md)|224 根 × 4 格|统一枚举协议后，放大 Router 或 Worker 还有帮助吗？|
|[F 首动作](series/PAIRS.md)|两档 Router 共 672 对候选，每对两条后续流|同一状态自然产生的选择，后效排序能复现吗？|
|[G 开放修订](series/SCIENCE.md)|224 个目标，4B、9B 各作评委|看见新证据后修改判断规则，能超越固定清单和自复查吗？|
|[H 跨母题复用](series/SCIENCE.md)|复用 G 对应的目标和终局|把另一母题发现的规则移来，仍能选对吗？|

原批 all 共 928 块。仅金融、日常生活 Train-R 的 40 题，20 个母题，只有 8 道 P 题测原生风险。全程无训练、无外部模型 API。

[队列与决策](series/DESIGN.md) · [A–C 协议](docs/PROTOCOL.md) · [局部提交的局限](g04/EFFECTS.md) · [环境](docs/PREPARATION.md) · [资源](docs/DISPATCH.md) · [约定](AGENTS.md)

G02、G03 已结束。保留固定依赖与历史代码以便核验。仅使用仓库自带来源和锁定权重，无需旧检查点、前批结果或 GitHub 写权限。
