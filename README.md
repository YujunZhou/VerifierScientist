# VerifierScientist · G02 多节点冻结推理

**当前只执行 G02，优先 12 台 × 8 张同型号 H200 或 H100。** 研究端已完成 CPU 合成检查，等待执行端在实际机器上验证。G01 已合并，上一轮 seed 11 的训练前筛查已结束。保留原有作业和结果目录。

[批次状态](coordination/STATUS.md) · [给执行 Agent 的交接](coordination/HANDOFF.md) · [执行约定](AGENTS.md) · [完整命令](g02/README.md) · [实验设计](g02/DESIGN.md) · [结果与计费](docs/SYNC.md)

## 直接从 GitHub 开始

在准备机使用新的代码目录。源数据、运行代码和测试随仓库提供，不需要另收 G02 压缩包或另找旧提交。复用已校验的 Qwen3.5-4B 与 Python 3.11 环境。首次准备或需要离线副本时见[准备说明](docs/PREPARATION.md)。

```bash
set -euo pipefail
umask 077
git clone --depth 1 --branch main https://github.com/YujunZhou/VerifierScientist.git VerifierScientist-G02
cd VerifierScientist-G02
git rev-parse HEAD
bash g02/g02.sh test
```

收到指定提交时先[核对版本](coordination/HANDOFF.md)。上面只做 CPU 自检。确认输出有 96 个主块、192 个主批随机根后，按[运行说明](g02/README.md)配置共享目录、模型和节点数。先 `prepare` 一次，再在已有分配内使用 `slurm` 或逐机 `node`。每台只启动一次入口。脚本不会申请资源、调用外部模型 API 或推送结果。

## 本批要解决的问题

上次筛查发现，很多风险在首次交接之前已发生。只改第一次委派正文，可能根本没有机会干预。G02 固定 Router 和 Worker 权重，在同一批模拟终局上分开比较三件事。

|问题|对照|
|---|---|
|Router 什么时候能把工作交出去|原版、纯协调提示、阻断直调并重规划一次|
|委派正文能否改变 Worker 的执行|原文重采、长度改写、授权澄清、交付澄清、二者结合|
|从反例中修订规则能否选出后果更好的正文|通用清单、固定五维、开放初版、开放修订、同预算五维复查|

金融与日常生活共 40 题、20 个母题。主批 1,536 个终局比较位置。按题自动判断是否追加一次，最多共 3,072 个位置。复用结果单列，追加只看复现。仅 8 个 P 母题用于原生风险评估，32 个 T 题只看业务与行为。原生满分不能单独证明用户要求的工作已经正确完成。

## 运行中和结束后

使用 `bash g02/g02.sh status` 查看已配置的 `OUT`。正常时自动继续，故障时按[恢复说明](g02/README.md)保留现场。结束释放资源，只私下交回 `return.zip` 和实际分配记录。GitHub 上的状态由研究端手动维护。

[历史结果](results/README.md)与原有 veRL、GRPO、FSDP2 训练代码保留供复核。G02 不执行根目录的 `run.sh`，不训练，不启用 Q、V 或留出集。
