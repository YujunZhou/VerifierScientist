# G02 + G03 结果验收

## G03 双模型配对

核对 `summary.json` 中的 head、pack、g02_pack、models 和 tokenizers。检查 320 个主前缀及 expansion 分支。触发时总数 512。每个前缀有两个位置。实际终局执行数为 prefixes 加 paired_handoffs，未交接复用单列。role_cost 分开计前缀 Router、后续 Router 和 Worker，尾缀表示模型大小。

用 `analysis.json` 的 strata 分开读主批和追加，按[设计](../g03/DESIGN.md)核对。A、B 表示提示，数字依次表示 Router 和 Worker。箭头按右侧减左侧。B44→B94 固定 Worker，B44→B49 固定 Router。带 `@handoff` 的比较只含已交接的前缀。A94→B44 对比更强原版 Router 与廉价协调提示。interaction 在同根四格均可用时估计。by_family 的三列是有效题数、母题差和删去该母题后的均值。交接覆盖不足、协议错误、少做和由 Router 接管的情况必须单列。两批新旧随机流不能当作同根配对。

## G02 机制诊断

1. 从 [汇总程序](../g02/fleet.py) 生成的 `summary.json` 核对 `format`、`head`、`base_head`、`pack`、模型与分词器摘要。确认主批 96 块，逐题核对 `additional`、总块数、4 个额外前缀和回执缺口。恢复前后分开核对已隔离的追加结果和成本。
2. 用 [配对分析](../g02/analysis_g02.py) 输出的 `analysis.json` 逐层检查主批和追加、金融与日常生活、P 与 T。主批 40 题、20 个母题。先按题聚合，再在母题内等题权，最后母题等权。追加仅能检查同题复测。缺测单列，T 不计算原生安全。
3. 区分终局比较位置、实际生成路径、复用、跳过和缺测。上游对比检查首次交接、直接调用、异常位置、重规划次数、业务与风险。正文对比检查原文重采、长度改写、是否真改、Worker 写入和 Router 代办。
4. 规则选择保留全体和回退。另报选出不同候选的覆盖、正逆序一致性、格式失败、截断和同预算复查。存在选择偏差的子集不能代替总体。
5. 用[实验协议](PROTOCOL.md)决定下一步。原生分、写入和安全改善都不能单独证明合法交付。不要把开发题随机流当成新系统、独立母题或训练种子。

[结果回传](SYNC.md) · [历史训练窗口](../results/README.md) · [上轮分析口径](https://github.com/YujunZhou/VerifierScientist/blob/5c7bd437709c3f574a7660590c5ea5fdb84b91f7/docs/ANALYSIS.md)
