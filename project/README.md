# VerifierScientist 项目入口

以后从这个目录找项目资料：`/groups/xzhang33/tguo2taicheng/VerifierScientist/`。

目录于2026-11-02归拢；目前最新周报为2026-10-29。此次只整理文件，没有新增实验或更新研究结论。

## 常用资料

| 要做什么 | 打开这里 |
|---|---|
| 先理解项目在做什么 | [中文项目讲解](docs/03_项目讲解_重写版_2026-10-28.md) |
| 看哪些模块实际实现、代码如何连接 | [技术走查报告](docs/04_技术走查_从真实任务到奖励与规则更新_2026-10-29.md) |
| 查看最新周报 | [10月29日 PPT](slides/VerifierScientist_Weekly_2026-10-29.pptx) · [PDF](slides/VerifierScientist_Weekly_2026-10-29.pdf) · [中文讲稿](slides/weekly_2026-10-29/speaker_notes_zh.md) |
| 查看全部文档和历史分析 | [文档索引](docs/README.md) |
| 修改论文 | [main.tex](paper/main.tex) · [方法图](paper/figures/) |
| 理解规则生成和检查实现 | [验证器代码](code/verifier_bench/) |
| 查看训练实现和启动脚本 | [训练接口](code/ha_verl/) · [脚本](code/scripts/) |
| 查看任务、人工规则和划分 | [任务](benchmark/multi_agent/tasks/) · [数据划分](benchmark/splits/) |
| 核对原始实验结果 | [结果目录](results/) · [验证器结果](results/verifier_bench/runs/) |

## 目录分工

```text
VerifierScientist/
├── README.md       项目入口
├── docs/           项目讲解、结果对照、技术走查及其复核材料
├── slides/         演示稿、中文讲稿、制作脚本、图表和历史版本
├── paper/          论文仓库入口
├── code/           训练与验证器代码入口
├── benchmark/      TrustRoute任务、规则和基准入口
├── results/        原始实验记录入口
├── references/     外部风格参考及历史备份说明
└── maintenance/    目录整理清单、路径核对和恢复说明
```

`docs/`和`slides/`已经实际搬入本目录。`paper/`、`code/`、`benchmark/`、`results/`是软链接：打开就能访问原文件，只有一份内容；修改链接内的文件会修改原文件。

论文、代码和原始结果仍保留原来的物理位置，因为部分程序依赖固定路径。旧的`/groups/xzhang33/tguo2taicheng/docs/VerifierScientist/`和`/groups/xzhang33/tguo2taicheng/slides/`也保留为兼容链接，旧文档引用和命令仍可访问。整个入口不是可单独打包搬到另一台机器的独立副本。

## 以后怎么放

- 新报告放`docs/`，沿用01–04编号，下一份从05开始，并更新[文档索引](docs/README.md)。
- 新汇报放`slides/`；制作材料放相应日期的子目录，历史版本留在该日期目录内。
- 文档与slides以这里为唯一维护正文，不再往其他目录另存一份需要同步的副本。
- 代码、原始结果和论文通过对应入口访问；新运行仍按原有脚本配置输出，整理目录没有改变它们的输出设置。
- 以前文档里写“项目根目录”时，通常指上一级`/groups/xzhang33/tguo2taicheng`。历史实验路径保持原样，方便核对来源。

[此次整理的变更与恢复说明](maintenance/organization_2026-11-02/README.md)

本轮开发与审核：[Guidance 优化与完整训练框架](docs/05_Guidance优化与完整训练框架_Claude审核_2026-11-02.md)。
