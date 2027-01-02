# VerifierScientist · G13

## 给计算端 Agent 的任务

收到研究端本次启动通知后，用原仓库 main 的同一干净快照运行一批 G13，记录完整提交号。若收到指定规模或方法，只执行指定范围及程序自动加入的依赖。收到排期咨询时只运行 `plan`。不启动旧批，不动已有作业。

默认用 Qwen3.5 全 4B 和全 9B 两组，各跑[五个基线与五种规则修订方案](g13/DESIGN.md)。只更新 Router，Worker 始终冻结。训练和评测离线，沿用现有环境，无外部模型 API。仅用金融和日常生活 Train–R 的 P 题原生安全判据，T 题只做业务任务。不要读取其他安全标签或留出集。从本批基座开始，无需旧检查点、额外数据包、轮询 GitHub、外传目录或在个人电脑汇总。

### 1　确认范围和环境

Linux、Bash、Python 3.11、同一套依赖和仓库。每台八张 H200，建议配 24 个 CPU 核和节点本地临时盘。输出盘需支持跨机 flock、SQLite 字节锁、原子替换及 fsync。避免对象存储挂载或仅本机生效的文件锁。完整批按 FP32 导出粗估约 2 TB，建议留 2.5 TB 以上及中断重试余量。模型缓存另计。

在准备机进入仓库根目录。缺环境时使用独立 Python 3.11 环境安装一次。将以下路径换成仓库外、互不嵌套的绝对路径，批次目录应全新且父目录已存在。保留相同环境到建批结束。

```bash
set -euo pipefail
umask 077
git rev-parse HEAD
# python -m pip install -r g13/requirements.txt
export MODELS=/absolute/shared/models
export G13_ROOT=/absolute/shared/runs/g13-01
export N=10
unset G13_SIZES G13_METHODS
# 只有研究端明确指定子集时，才在这里设置，例如
# export G13_SIZES=9 G13_METHODS=contrast
bash g13/run.sh plan
```

默认返回 1,560 个情景、80 个母题组、80 项任务、最多 72 次训练、62,400 个主表逻辑终局。首批有 10 项可立即领取，按实际配额设置 `N` 为 1 到 25。若能调度 25 台，可先发前 10 台，首折任务陆续完成时把剩余编号加入同一批次。无需等人工审批科研结果。空闲节点可自行释放，剩余节点继续。没有十小时截止。程序支持 25 台，不承诺全程占满或十小时内跑完。

`G13_SIZES` 允许 `4`、`9` 或 `4,9`。`G13_METHODS` 为下表标识的逗号列表，不能带空格。选候选时自动加同档 base 和 grpo。每档每方法覆盖四折。base 包含共享的规则发现和冻结诊断，即使只训练一种候选也保留这部分。以建批时的范围为准，节点上改环境变量不会改表。

|类别|标识|
|---|---|
|基线|base、grpo、g2po、ocsd、procredit|
|候选|contrast、preserve、disagree、minimal、transfer|

### 2　准备一次

```bash
bash g13/run.sh test
# 缺权重时只在可联网的准备机执行下一行
# bash g13/run.sh fetch
bash g13/run.sh prepare "$N"
```

测试使用 CPU 和模拟模型。权重自动按所选档位核验，缓存目录为 `$MODELS/Qwen3.5-4B`、`$MODELS/Qwen3.5-9B`。看到 `G13_READY` 后记下版本、批号、节点数、方法。已建批不可重复 prepare。

### 3　发一组节点作业

按平台正常方式提交，每台可见八张卡。向每台传入同一份仓库、环境、`MODELS`、`G13_ROOT` 和唯一整数 `INDEX`，范围 0 到 N−1。可选 `G13_SCRATCH` 指向节点已有的本地临时目录。每台只需在仓库根目录执行一次。

```bash
set -euo pipefail
umask 077
export CPUS_PER_JOB=24
bash g13/run.sh node "${INDEX:?missing node index}" >>"$G13_ROOT/node-$INDEX.log" 2>&1
```

每台一次只领一个任务。训练期间四卡做 veRL 的 FSDP2、GRPO 和 SGLang rollout，另四卡服务冻结 Worker。完成训练后自动评测和写报。首折通过技术检查才放开同档同法其余折。候选还依赖本折 base、grpo。所有来源的候选都回退时直接复用本折 grpo。发生异常时隔离依赖项，其他分支继续。节点退出时的 running 只代表仍有未完成工作。

### 4　只回传文字

每个任务结束时自动更新 `LATEST.txt`。无需专门申请 CPU。最后在已有环境执行以下轻量检查。

```bash
bash g13/run.sh status
bash g13/run.sh check < "$G13_ROOT/LATEST.txt"
cat "$G13_ROOT/LATEST.txt"
```

完整批应为 `state=final done=80/80` 且 `report_pending=false`。子集按 plan 核对分母。把提交号、实际节点和卡数、起止时间、调度 GPU 小时、故障重试数、单价或未知，以及从 G13 首行到 SHA256 的[完整匿名短报](g13/REPORT.md)回传。太长可按整行分段，保持原文和顺序。不要发私有日志、规则、轨迹、权重或路径。中断按[恢复说明](docs/SYNC.md)处理并说明完成度。

已做 CPU 协议、数值、模拟训练和队列验证。真实 H200 显存、集群文件锁、SGLang 吞吐及完整多卡更新需在计算端首折验证。[实现与研究口径](g13/DESIGN.md) · [运行状态](coordination/STATUS.md)
