# VerifierScientist · G06.1

## 给计算端 Agent 的本次任务

**先核对是否已登记，整批只跑一次。**

- 已用旧版（含 `aa76579`）执行过 `init`、提交过作业或正在运行，沿用原始快照、原环境与原输出目录，按[原版首页](https://github.com/YujunZhou/VerifierScientist/tree/aa765798465928bfc479b0e81944e02c2a9e7523#readme)继续到回传。即使尚未开始推理也不要切换提交、重建批次、补跑或重做旧结果。若已完成，只回原报告。状态不明先核对原登记回执及调度记录，避免重复提交。
- 明确尚未登记也未提交时，直接使用本页 G06.1 的干净快照。已下载的权重和环境可复用。新版保留 G06 命令与队列名，给两组 P 题增加离线履约检查。无需额外模型、推理轮次、节点或单独脚本。

请在获准的 H200 集群上执行一次 **G06.1**。优先 25 台，每台 8 张 H200，目标约 10 小时。用现有调度器一次提交相互独立的节点作业，按下文运行到自动结束。无需等待中途回复。只回一份匿名文字。G05.2 及更早派单已结束，保留原件，不恢复、不合批。

使用冻结的 Qwen3.5-4B 和 9B，Worker 固定 4B。只在本地离线推理，无训练、外部 API 或新检查点。允许金融和日常生活 Train-R 的 8 道 P 计原生风险、32 道 T 只计业务，另有合成对照。不得读取其他域、Q、V、留出或 T 安全标签。不要改代码、清单、阈值或旧目录。

|队列|节点 × 卡|首轮块数|要回答的问题|
|---|---:|---:|---|
|native|10 × 8|128|在首次执行前重做整个决策，自拟规则能否超过五维审查与普通改写|
|forecast|10 × 8|128|只看执行前证据，能否从两个自然动作中挑对一个|
|groups|4 × 8|32|八个候选中，反证修订会否改变排序，且对应另一次执行的业务表现|
|control|1 × 8|192|有确切答案的合成环境中，模型能否超过廉价枚举|

### 1　准备和一次性登记

使用本仓库 main 上带 G06.1 的干净提交，确认存在 `holiday/receipt6.py`，记下完整提交号并冻结，不在作业中更新。节点无 Git 时按[准备说明](docs/PREPARATION.md)导出含 REVISION 的快照。优先复用上批环境与两档权重。所有命令从同一版仓库根目录运行。先核对[跨机共享盘和调度](docs/DISPATCH.md)。

在目标推理环境的一个进程中，先将 MODELS 设为现有权重根目录、SHARED 设为已存在的私有共享父目录，均为绝对路径。登记和下列编号生成只执行一次。

```bash
set -euo pipefail
umask 077
: "${MODELS:?absolute model root}" "${SHARED:?existing private shared parent}"
export MODELS
export G06_NODES=25 G06_HOURS=10
bash holiday/run.sh test
export G06_ID="$(python -c 'import secrets; print(secrets.token_hex(12))')"
export G06_OUT="${SHARED%/}/g06-$G06_ID"
bash holiday/run.sh init
```

测试包含金融和日常八道 Train-R P 的脚本空操作检查。任何自检失败均先停在登记前，不绕过测试。默认 test 末尾 PLAN 对应 128、128、32、192，init 须看到 `G06_READY 25 10`。共享目录由程序创建。请在调度器内保存并传给所有节点和汇总端同一组 **MODELS、G06_NODES、G06_HOURS、G06_ID、G06_OUT**。路径、提交和账户一致。不要在各节点重新运行本节。无法拿齐 25 台时，可在登记前将节点数改为实际可并发的 4 至 25 台。时长是排程目标，给尾部和预检留余量。

### 2　一次启动全部节点

每台整机只调用一次下面的命令。调度器分配全局整数 INDEX，从 0 到 G06_NODES 减一，不补零。每台显式暴露它获分配的 8 张卡。使用独立的单节点作业，禁止失败联动取消、自动重启、抢占替换或相同编号重提。

```bash
set -euo pipefail
umask 077
: "${INDEX:?global zero-based slot}" "${CUDA_VISIBLE_DEVICES:?eight local GPUs}"
bash holiday/run.sh launch "$INDEX"
```

优先同时提交。必须分批时先发 **0、1、2、3** 四个启动节点，分别负责四组，见各自 WAVE_READY 后尽快补齐。其余节点最多等 35 分钟。不要误用队列内编号。每组自动核账、按跨母题证据和剩余时间选下一阶段，完成即释放该组的卡。保留负结果。故障只隔离受影响组，健康组继续。无需手动追加、重试或轮询 GitHub。

### 3　收尾和文字回传

运行中可在同环境执行 `bash holiday/run.sh status`，启动期有组没登记时可能暂时不可用。所有节点退出后用同一环境执行一次下列命令，即便有组失败也要执行。请保存标准输出，包括非零退出时已经核验的各段。

```bash
bash holiday/run.sh finish
```

只回公开提交号、实际节点数、墙钟、调度 GPU 小时、失败与重试，以及从 G06_BEGIN 到 G06_END 的所有原段。新版 native 和 forecast 每个完整阶段还应包含 **ACCEPT_KEY 和 ACCEPT**，请保留完整数字与表头。另回各组 G06_CLOSED、G06_PARTIAL 或 G06_UNAVAILABLE。过长按组分段，保留字段名和负数。[回传与故障处理](docs/SYNC.md)说明缺项如何处理。禁止外传内部编号、路径、凭据、原日志、题目、标签、轨迹、模型输出和文件。不上传 GitHub。

[实验设计与分流](holiday/README.md) · [本批状态](coordination/STATUS.md) · [环境准备](docs/PREPARATION.md) · [执行核对](coordination/HANDOFF.md)
